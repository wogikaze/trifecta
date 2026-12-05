"""条件別の血統特徴量 pedigree_v1（1 行 = 1 レース × 1 出走馬）。

狙い: 該当条件での過去走が少ない馬（新馬、初芝・初ダート、初距離帯・初道悪、若駒など）では
血統が能力推定の主要な手がかりとなり、市場評価とのズレが生じやすい点に着目している。

すべて **対象レース日より厳密に前の開催日** の結果（着順、確定単勝オッズ）のみから集計する。
父、母父、母（きょうだい）ごとに条件セル × 日付で日次集計し、前日までの累積値（当日分を除外）を用いる。
馬自身の条件別過去出走数は、馬ごとに日付昇順で並べた前走以前のみを数える。

1 走あたりの集計対象指標:
- ``resid``: 勝利フラグ - 確定単勝オッズの比例正規化確率（history_v2 と共通。正値は市場による過小評価を示す）
- ``t3x``: 3 着内フラグ - min(3, 出走頭数) / 出走頭数（頭数差を調整した 3 着内超過率）

条件セル（対象レースの条件で結合）:
- ``sd``: 馬場種別（芝、ダート、障害）× 距離帯（〜1400m、〜1800m、〜2200m、2201m〜）
- ``sg``: 馬場種別 × 馬場状態区分（良、稍重、重・不良）
- ``sa``: 馬場種別 × 馬齢区分（レース開催年 - 生年、2 歳、3 歳、4 歳以上。2001 年の馬齢表記変更の影響を受けない）
- ``sb``: 馬場種別 × 新馬フラグ（初出走かどうか）

縮小推定は Σvalue / (n + K) とし、resid は K=50（history_v2 と共通）、t3x は K=20（features_v1 と共通）を用いる。

既存特徴量との棲み分け:
- 父の総合勝率・3 着内率（features_v1 の sire_*）および父の全体・直近 1 年 resid（history_v2 の sire_mresid*）は既存ブロックに含まれる。
  本モジュールでは父の条件セル別成績に加え、母父ときょうだい成績を追加する。
- 馬自身の通算出走数（h_n_runs）や同馬場出走数（h_same_surface_runs）、距離変化（h_dist_change）は既存のため、
  本モジュールでは距離帯・馬場状態別の過去出走数、初挑戦フラグ、生後経過日数を追加する。
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from trifecta.paths import PROCESSED as DATA_DIR

VERSION = "pedigree_v1"
MIN_YEAR = 1986          # 1985 年以前は出走馬データに欠損があるため除外（features_v1 と共通）
NOT_STARTED = (1, 2, 3)  # 出走取消、発走除外、競走除外
K_RESID = 50.0
K_T3 = 20.0
DIST_EDGES = (1400, 1800, 2200)  # 距離帯の境界上限（m）
MIN_WINS_DIST = 3        # 平均勝利距離を算出するのに必要な前日までの最低勝利数

CELLS = {"sd": ("surface", "dband"), "sg": ("surface", "ggroup"), "sa": ("surface", "agroup"),
         "sb": ("surface", "debut")}
CELL_LAB = {"sd": "同じ馬場 × 距離帯", "sg": "同じ馬場 × 馬場状態の群", "sa": "同じ馬場 × 年齢",
            "sb": "同じ馬場 × 新馬かどうか"}
ENT = {"ps": ("sire_id", "父"), "pd": ("damsire_id", "母の父")}

FEATURES: dict[str, str] = {
    **{f"{e}_{c}_mresid": f"{lab}: {CELL_LAB[c]}の前日までの（勝ち − 市場確率）の累積 / (n + {K_RESID:g})"
       for e, (_, lab) in ENT.items() for c in CELLS},
    **{f"{e}_{c}_t3x": f"{lab}: {CELL_LAB[c]}の前日までの 3 着内の超過の累積 / (n + {K_T3:g})"
       for e, (_, lab) in ENT.items() for c in CELLS},
    **{f"{e}_sd_n_log": f"{lab}: 同じ馬場 × 距離帯の前日までの出走数の log1p" for e, (_, lab) in ENT.items()},
    **{f"{e}_windist": f"{lab}: 前日までの平地の勝ちの距離の平均（勝ち {MIN_WINS_DIST} 以上）"
       for e, (_, lab) in ENT.items()},
    **{f"{e}_windist_lr": f"{lab}: log(距離 / 勝ちの距離の平均)" for e, (_, lab) in ENT.items()},
    "pm_mresid": f"きょうだい（同じ母の他の馬）の前日までの resid の累積 / (n + {K_RESID:g})",
    "pm_t3x": f"きょうだいの前日までの 3 着内の超過の累積 / (n + {K_T3:g})",
    "pm_n_log": "きょうだいの前日までの出走数の log1p",
    "pm_s_t3x": f"きょうだいの同じ馬場での 3 着内の超過の累積 / (n + {K_T3:g})",
    "pg_same_band_runs": "同じ馬場 × 距離帯での過去の出走数",
    "pg_first_band": "過去に出走があり、同じ馬場 × 距離帯は初めて",
    "pg_same_going_runs": "同じ馬場 × 馬場状態の群での過去の出走数",
    "pg_first_going": "過去に出走があり、同じ馬場 × 馬場状態の群は初めて",
    "pg_age_days": "レースの日 − 生年月日（日）",
}


def base(data_dir: Path = DATA_DIR) -> pl.DataFrame:
    races = (pl.read_parquet(data_dir / "races.parquet",
                             columns=["race_key", "date", "is_cancelled", "surface", "distance", "going_code"])
             .filter(~pl.col("is_cancelled") & (pl.col("date").dt.year() >= MIN_YEAR)).drop("is_cancelled"))
    ent = pl.read_parquet(data_dir / "entries.parquet",
                          columns=["race_key", "umaban", "horse_id", "abnormal_code", "finish_pos", "win_odds"])
    horses = pl.read_parquet(data_dir / "horses.parquet",
                             columns=["horse_id", "sire_id", "dam_id", "damsire_id", "birth_date"])
    d = (ent.filter(~pl.col("abnormal_code").is_in(NOT_STARTED) & pl.col("umaban").is_not_null())
         .join(races, on="race_key", how="inner").join(horses, on="horse_id", how="left"))
    dup = d.group_by("horse_id", "date").len().filter(pl.col("len") > 1).height
    if dup:
        raise ValueError(f"同じ日に 2 回以上出走した馬がある（{dup} 件）")
    n = pl.len().over("race_key").cast(pl.Float64)
    inv = pl.when(pl.col("win_odds") > 0).then(1.0 / pl.col("win_odds"))
    g = pl.col("going_code").cast(pl.Int32, strict=False)
    age = (pl.col("date").dt.year() - pl.col("birth_date").dt.year()).cast(pl.Int32)
    dist = pl.col("distance").cast(pl.Int32)
    d = d.with_columns(
        y=(pl.col("finish_pos") == 1).fill_null(False).cast(pl.Float64),
        t3=(pl.col("finish_pos") <= 3).fill_null(False).cast(pl.Float64),
        p_fin=inv / inv.sum().over("race_key"),
        e3=pl.min_horizontal(pl.lit(3.0), n) / n,
        dband=(pl.when(dist <= DIST_EDGES[0]).then(0).when(dist <= DIST_EDGES[1]).then(1)
               .when(dist <= DIST_EDGES[2]).then(2).otherwise(3)).cast(pl.Int8),
        ggroup=(pl.when(g == 1).then(0).when(g == 2).then(1).when(g.is_in([3, 4])).then(2)).cast(pl.Int8),
        agroup=pl.when(age.is_not_null()).then(age.clip(2, 4)).cast(pl.Int8),
    )
    d = d.sort("horse_id", "date").with_columns(
        debut=(pl.int_range(pl.len()).over("horse_id") == 0).cast(pl.Int8))
    return d.with_columns(resid=pl.col("y") - pl.col("p_fin"), t3x=pl.col("t3") - pl.col("e3"),
                          wdist=pl.when((pl.col("y") == 1) & (pl.col("surface") != "jump"))
                          .then(pl.col("distance").cast(pl.Float64)),
                          wcnt=((pl.col("y") == 1) & (pl.col("surface") != "jump")).cast(pl.Float64))


def _prior(d: pl.DataFrame, keys: list[str], vals: list[str]) -> pl.DataFrame:
    """keys × date ごとに前日までの Σvalue（s_<v>）と非欠損件数（c_<v>）を算出する（当日分は除外）。"""
    aggs = {}
    for v in vals:
        aggs[f"s_{v}"] = pl.col(v).fill_null(0).sum()
        aggs[f"c_{v}"] = pl.col(v).is_not_null().sum().cast(pl.Float64)
    daily = d.drop_nulls(keys).group_by([*keys, "date"]).agg(**aggs).sort([*keys, "date"])
    return daily.with_columns([(pl.col(c).cum_sum().over(keys) - pl.col(c)).alias(c) for c in aggs])


def build(d: pl.DataFrame) -> pl.DataFrame:
    out = d.select("race_key", "umaban", "horse_id", "date", "distance", "birth_date", "surface", "dband", "ggroup",
                   "agroup", "debut", "sire_id", "damsire_id", "dam_id")
    new = []
    # 父・母の父 × セル
    for e, (key, _) in ENT.items():
        for c, ck in CELLS.items():
            p = _prior(d, [key, *ck], ["resid", "t3x"])
            cols = {f"{e}_{c}_mresid": pl.col("s_resid") / (pl.col("c_resid") + K_RESID),
                    f"{e}_{c}_t3x": pl.col("s_t3x") / (pl.col("c_t3x") + K_T3)}
            if c == "sd":
                cols[f"{e}_sd_n_log"] = pl.col("c_t3x").log1p()
            out = out.join(p.select(key, *ck, "date", **cols), on=[key, *ck, "date"], how="left")
            new += list(cols)
        # 勝った距離の平均（平地）
        p = _prior(d, [key], ["wdist", "wcnt"])
        wd = pl.when(pl.col("s_wcnt") >= MIN_WINS_DIST).then(pl.col("s_wdist") / pl.col("s_wcnt"))
        out = out.join(p.select(key, "date", wd.alias(f"{e}_windist")), on=[key, "date"], how="left")
        out = out.with_columns((pl.col("distance").cast(pl.Float64) / pl.col(f"{e}_windist")).log()
                               .alias(f"{e}_windist_lr"))
    # きょうだい: 母の前日までの累積 − 自分の前走までの累積
    # d は horse_id・date の順に並んでいる（base）ので、over の累積は前走までの値になる
    dd =d.with_columns(_r=pl.col("resid").fill_null(0), _rc=pl.col("resid").is_not_null().cast(pl.Float64),
                        _t=pl.col("t3x"), _tc=pl.lit(1.0))
    own = dd.select("race_key", "umaban",
                    *[(pl.col(c).cum_sum() - pl.col(c)).over("horse_id").alias(f"o{c}") for c in
                      ("_r", "_rc", "_t", "_tc")],
                    *[(pl.col(c).cum_sum() - pl.col(c)).over(["horse_id", "surface"]).alias(f"os{c}") for c in
                      ("_t", "_tc")])
    pm = _prior(d, ["dam_id"], ["resid", "t3x"])
    pms = _prior(d, ["dam_id", "surface"], ["t3x"]).rename({"s_t3x": "ss_t3x", "c_t3x": "sc_t3x"})
    out = (out.join(own, on=["race_key", "umaban"], how="left")
           .join(pm, on=["dam_id", "date"], how="left").join(pms, on=["dam_id", "surface", "date"], how="left"))
    sib_rc = pl.col("c_resid") - pl.col("o_rc")
    sib_tc = pl.col("c_t3x") - pl.col("o_tc")
    sib_stc = pl.col("sc_t3x") - pl.col("os_tc")
    out = out.with_columns(
        pm_mresid=(pl.col("s_resid") - pl.col("o_r")) / (sib_rc + K_RESID),
        pm_t3x=(pl.col("s_t3x") - pl.col("o_t")) / (sib_tc + K_T3),
        pm_n_log=sib_tc.log1p(),
        pm_s_t3x=(pl.col("ss_t3x") - pl.col("os_t")) / (sib_stc + K_T3),
    )
    new += ["pm_mresid", "pm_t3x", "pm_n_log", "pm_s_t3x"]
    # 馬自身の条件別の過去の出走数（前走以前）
    h = d.select("race_key", "umaban",
                 _n=pl.int_range(pl.len()).over("horse_id").cast(pl.Float64),
                 pg_same_band_runs=pl.int_range(pl.len()).over(["horse_id", "surface", "dband"]).cast(pl.Float64),
                 pg_same_going_runs=pl.when(pl.col("ggroup").is_not_null())
                 .then(pl.int_range(pl.len()).over(["horse_id", "surface", "ggroup"])).cast(pl.Float64))
    h = h.with_columns(pg_first_band=((pl.col("_n") > 0) & (pl.col("pg_same_band_runs") == 0)).cast(pl.Float64),
                       pg_first_going=pl.when(pl.col("pg_same_going_runs").is_not_null())
                       .then((pl.col("_n") > 0) & (pl.col("pg_same_going_runs") == 0)).cast(pl.Float64)).drop("_n")
    out = out.join(h, on=["race_key", "umaban"], how="left").with_columns(
        pg_age_days=(pl.col("date") - pl.col("birth_date")).dt.total_days().cast(pl.Float64))
    return out.select("race_key", "umaban", *FEATURES)


def load_pedigree(data_dir: Path = DATA_DIR, refresh: bool = False) -> pl.DataFrame:
    path = data_dir / "derived" / f"{VERSION}.parquet"
    srcs = [data_dir / f"{t}.parquet" for t in ("races", "entries", "horses")]
    if not refresh and path.exists() and path.stat().st_mtime >= max(p.stat().st_mtime for p in srcs):
        return pl.read_parquet(path)
    df = build(base(data_dir))
    df.write_parquet(path)
    path.with_suffix(".json").write_text(json.dumps({"features": FEATURES}, ensure_ascii=False, indent=1))
    return df
