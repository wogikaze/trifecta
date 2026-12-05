"""血統の特徴量 pedigree_v1。1 行 = 1 レースの 1 出走馬。

ねらい: 自分の関係する過去走が少ない・ない馬（新馬、初めての芝・ダート、初めての距離帯・道悪、若い馬）では、
血統が能力の手がかりの中心になり、市場がそれを読み違えているかもしれない。

すべて **レース日より厳密に前の日** の結果（着順・確定単勝オッズ）だけから作る。父・母の父・母（きょうだい）ごとに、
条件のセル（下）× 日付で集計し、前日までの累積（その日の分を引いた値）を使う。馬自身の過去の条件別の出走数は、
馬ごとに日付順に並べた前走以前だけ（同じ日に 2 回走る馬はいない）。

1 走ごとの値:
- ``resid`` = 勝ち − 確定単勝オッズの比例正規化確率（history_v2 と同じ。正なら市場が過小評価していた）
- ``t3x`` = 3 着内 − min(3, 頭数) / 頭数（頭数の違いを除いた 3 着内の超過）

セル（その行の条件で引く）:
- ``sd``: 馬場（芝・ダ・障）× 距離帯（〜1400、〜1800、〜2200、2201〜）
- ``sg``: 馬場 × 馬場状態の群（良、稍重、重・不良）
- ``sa``: 馬場 × 年齢（レースの年 − 生まれた年、2・3・4 以上。2001 年の馬齢表記の変更の影響を受けない）
- ``sb``: 馬場 × 新馬（その馬の初出走か）

縮小: Σvalue / (n + K)。K は resid で 50（history_v2 と同じ）、t3x で 20（features_v1 の率と同じ）。

既存の特徴量との重なり（作る前に確かめた）:
- 父の勝率・3 着内率（features_v1 の sire_*）、父の resid の全体・直近 1 年（history_v2 の sire_mresid*）はある。
  ここでは父を条件のセルに分けた値と、母の父・きょうだいを足す。
- 過去の出走数（h_n_runs、0 なら新馬）、同じ馬場での過去の出走数（h_same_surface_runs、初めての芝・ダートは
  h_n_runs > 0 かつ 0）、距離の変化（h_dist_change）はある。ここでは距離帯・馬場状態の群ごとの過去の出走数と
  「初めて」の印、生まれてからの日数を足す。
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from trifecta.paths import PROCESSED as DATA_DIR

VERSION = "pedigree_v1"
MIN_YEAR = 1986          # これより前は出走馬が欠けている（features_v1 と同じ）
NOT_STARTED = (1, 2, 3)  # 出走取消・発走除外・競走除外
K_RESID = 50.0
K_T3 = 20.0
DIST_EDGES = (1400, 1800, 2200)  # 距離帯の上端（以下）
MIN_WINS_DIST = 3        # 勝った距離の平均を出すのに要る前日までの勝ち数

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
    """keys × date ごとに、前日までの Σvalue（s_<v>）と非欠損の件数（c_<v>）。その日の分は含めない。"""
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
