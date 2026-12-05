"""レースの展開の特徴量 pace_v1。1 行 = 1 レースの 1 出走馬。

使う情報は、出走馬の **過去のレース**（date < レースの日）の通過順位・脚質（JRA-VAN の脚質判定）・着順と、
その日の出馬表（誰が出るか・馬番）だけ。その日とそれ以降の結果（通過順位・脚質・着順）は使わない
（tests/test_features_pace.py）。出走しなかった馬（取消・除外、features.FeatureConfig.not_started_codes）は
その日の出走馬の構成にも、過去の成績にも入れない（features.py の v1 と同じ扱い）。

ブロックは 4 つ:
1. 馬の脚質（過去 n_hist 走）: 序盤の位置（最初に記録のある角の順位の百分位）、逃げた割合、逃げ・先行の割合、位置の上げ下げ。
2. その日のメンバーの構成と、その中での自分: 逃げ・先行の期待頭数、自分の序盤の位置のレース内の順位・z 値、
   自分を除いた逃げの期待頭数、内側（馬番の小さい側）にいる先行馬の期待頭数など。
3. コースの前残りの傾向（コース = 競馬場・芝ダ・トラックコード・距離）: 前日までの全レースでの「序盤に前にいた馬の着順の百分位
   − それ以外」の平均（芝ダごとの平均へ縮小）と、同じ競馬場・芝ダの直近 bias_days 日（当日を除く）の同じ値。
4. 似た展開での成績: その日の「逃げ・先行の期待割合」が高い（hi）か低いかで分け、過去 n_sim 走のうち同じ側だったレース
   （そのレースの出走前の期待割合で判定）での着順の百分位の平均と、反対側との差。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import polars as pl

from trifecta.paths import PROCESSED as DATA_DIR

VERSION = "pace_v1"


@dataclass(frozen=True)
class PaceConfig:
    min_year: int = 1986           # 過去の成績に使う最初の年（features.py の min_year と同じ）
    from_year: int = 2004          # 行を作る最初の年（探索の母集団）
    not_started_codes: tuple = (1, 2, 3)
    n_hist: int = 5                # 脚質の過去走の数
    n_sim: int = 10                # 似た展開での成績の過去走の数
    front_pct: float = 0.25        # 「序盤に前」= 序盤の位置の百分位がこれ以下（コースの傾向に使う）
    course_prior_races: float = 30.0  # コースの傾向の縮小の強さ（レース数）
    bias_days: int = 21            # 直近の馬場の傾向の窓（日、当日を除く）
    bias_prior_races: float = 20.0
    hi_front_frac: float = 0.35    # その日の逃げ・先行の期待割合がこれ以上なら「先行馬が多い」（2004〜の中央値に近い）
    sim_prior_runs: float = 2.0    # 似た展開での成績の縮小の強さ（走）

    @classmethod
    def from_dict(cls, d: dict | None) -> "PaceConfig":
        d = dict(d or {})
        if "not_started_codes" in d:
            d["not_started_codes"] = tuple(d["not_started_codes"])
        return cls(**d)


FEATURES = {
    # 1. 馬の脚質
    "pc_early_mean": "過去 n_hist 走の序盤の位置（最初に記録のある角の (順位−1)/(頭数−1)）の平均",
    "pc_early_last": "前走の序盤の位置",
    "pc_lead_rate": "過去 n_hist 走で序盤に先頭だった割合",
    "pc_nige_rate": "過去 n_hist 走の脚質判定が逃げの割合",
    "pc_front_rate": "過去 n_hist 走の脚質判定が逃げ・先行の割合",
    "pc_gain_mean": "過去 n_hist 走の (序盤の位置 − 着順の百分位) の平均（後ろから上がる馬ほど大きい）",
    "pc_n_hist": "過去 n_hist 走のうち序盤の位置がわかる走の数",
    # 2. その日のメンバーの構成と自分
    "pc_fld_lead_exp": "出走馬の「序盤に先頭だった割合」の和（過去がない馬はレース内の平均で埋める）",
    "pc_fld_nige_exp": "出走馬の逃げの割合の和",
    "pc_fld_front_exp": "出走馬の逃げ・先行の割合の和",
    "pc_fld_front_frac": "その和 / 出走頭数",
    "pc_fld_early_sd": "出走馬の序盤の位置の平均の、レース内の標準偏差",
    "pc_fld_known_frac": "過去の序盤の位置がわかる馬の割合",
    "pc_early_rank": "自分の序盤の位置の平均のレース内の順位（0 = 最も前、1 = 最も後ろ）",
    "pc_early_z": "自分の序盤の位置の平均のレース内 z 値",
    "pc_lead_others": "自分を除いた序盤に先頭だった割合の和（ハナを争う相手の期待頭数）",
    "pc_nige_others": "自分を除いた逃げの割合の和",
    "pc_lead_share": "自分の先頭の割合 / レースの和",
    "pc_front_inside": "自分より内（馬番が小さい）の馬の逃げ・先行の割合の和",
    "pc_front_outside": "自分より外の馬の逃げ・先行の割合の和",
    "pc_gate_x_early": "(馬番 / 頭数 − 0.5) × (自分の序盤の位置の平均 − 0.5)",
    # 3. コースの傾向
    "pc_course_front_adv": "コースの前残り: 序盤に前の馬の着順の百分位 − それ以外（前日までの全レース、縮小。負ほど前が有利）",
    "pc_course_n_log": "そのコースの前日までのレース数の log1p",
    "pc_bias_front_adv": "同じ競馬場・芝ダの直近 bias_days 日（当日を除く）の同じ値（縮小）",
    "pc_style_fit": "pc_course_front_adv × (0.5 − 自分の序盤の位置の平均)",
    "pc_bias_fit": "pc_bias_front_adv × (0.5 − 自分の序盤の位置の平均)",
    # 4. 似た展開での成績
    "pc_sim_pos": "過去 n_sim 走のうち、その日と同じ側の展開（先行馬が多い・少ない）だったレースの着順の百分位の平均（縮小）",
    "pc_sim_n": "その走の数",
    "pc_sim_minus_other": "同じ側の平均 − 反対側の平均",
}


def _prepare(races: pl.DataFrame, entries: pl.DataFrame, pc: PaceConfig) -> pl.DataFrame:
    """出走した馬の行（全期間）と、そのレースで実際に起きたこと（通過順位・着順。過去の成績にだけ使う）。"""
    r = races.filter(~pl.col("is_cancelled") & (pl.col("date").dt.year() >= pc.min_year)).select(
        "race_key", "date", "venue_code", "surface", "track_code", "distance")
    e = entries.filter(~pl.col("abnormal_code").is_in(list(pc.not_started_codes))).select(
        "race_key", pl.col("umaban").cast(pl.Int16), "horse_id", "abnormal_code", "finish_pos",
        "corner1", "corner2", "corner3", "corner4", "running_style")
    d = e.join(r, on="race_key", how="inner")
    d = d.with_columns(pl.len().over("race_key").alias("_n"))
    early_pos = pl.coalesce([pl.when(pl.col(c) > 0).then(pl.col(c)) for c in ("corner1", "corner2", "corner3", "corner4")])
    den = (pl.col("_n") - 1).clip(lower_bound=1).cast(pl.Float64)
    fin = (pl.when((pl.col("abnormal_code") == 0) & (pl.col("finish_pos") > 0))
           .then((pl.col("finish_pos") - 1) / den).otherwise(1.0)).clip(0.0, 1.0)
    rs = pl.col("running_style")
    d = d.with_columns(
        _early=((early_pos - 1) / den).clip(0.0, 1.0),
        _lead=(early_pos == 1).cast(pl.Float64),
        _nige=pl.when(rs > 0).then((rs == 1).cast(pl.Float64)),
        _front=pl.when(rs > 0).then(rs.is_in([1, 2]).cast(pl.Float64)),
        _fin=fin,
        _course=pl.concat_str([pl.col("venue_code"), pl.col("surface"), pl.col("track_code"),
                               pl.col("distance").cast(pl.Utf8)], separator="_"),
        _vs=pl.concat_str([pl.col("venue_code"), pl.col("surface")], separator="_"),
    )
    d = d.with_columns(_lead=pl.when(pl.col("_early").is_not_null()).then(pl.col("_lead")))
    return d.sort("horse_id", "date", "race_key")


def _lag_mean(col: str, n: int) -> pl.Expr:
    return pl.mean_horizontal([pl.col(col).shift(k).over("horse_id") for k in range(1, n + 1)])


def _horse_style(d: pl.DataFrame, pc: PaceConfig) -> pl.DataFrame:
    """1. 過去 n_hist 走（over horse の shift なので、その日以降の行は入らない。1 頭 1 日 1 レース）。"""
    n = pc.n_hist
    return d.with_columns(
        pc_early_mean=_lag_mean("_early", n),
        pc_early_last=pl.col("_early").shift(1).over("horse_id"),
        pc_lead_rate=_lag_mean("_lead", n),
        pc_nige_rate=_lag_mean("_nige", n),
        pc_front_rate=_lag_mean("_front", n),
        pc_gain_mean=pl.mean_horizontal([(pl.col("_early") - pl.col("_fin")).shift(k).over("horse_id")
                                         for k in range(1, n + 1)]),
        pc_n_hist=pl.sum_horizontal([pl.col("_early").shift(k).over("horse_id").is_not_null().cast(pl.Int32)
                                     for k in range(1, n + 1)]).cast(pl.Float64),
    )


def _field(d: pl.DataFrame) -> pl.DataFrame:
    """2. その日のメンバー（出走した馬）の構成。どれも 1. の列（過去だけ）から作る。"""
    rk = "race_key"
    fill = {c: pl.col(c).fill_null(pl.col(c).mean().over(rk)) for c in
            ("pc_lead_rate", "pc_nige_rate", "pc_front_rate")}
    d = d.sort(rk, "umaban").with_columns(**{f"_{c}_f": e for c, e in fill.items()})
    # レース内で全員が欠けているとき（新馬戦など）は全体の既定値 0 で埋める（和は 0、割合は 0）
    d = d.with_columns(*[pl.col(f"_{c}_f").fill_null(0.0) for c in ("pc_lead_rate", "pc_nige_rate", "pc_front_rate")])
    d = d.with_columns(
        pc_fld_lead_exp=pl.col("_pc_lead_rate_f").sum().over(rk),
        pc_fld_nige_exp=pl.col("_pc_nige_rate_f").sum().over(rk),
        pc_fld_front_exp=pl.col("_pc_front_rate_f").sum().over(rk),
        pc_fld_early_sd=pl.col("pc_early_mean").std().over(rk),
        pc_fld_known_frac=pl.col("pc_early_mean").is_not_null().cast(pl.Float64).mean().over(rk),
        _cnt_known=pl.col("pc_early_mean").is_not_null().sum().over(rk),
        _rank=pl.col("pc_early_mean").rank("average").over(rk),
        _mu=pl.col("pc_early_mean").mean().over(rk),
        _sd=pl.col("pc_early_mean").std().over(rk),
        _front_cum=pl.col("_pc_front_rate_f").cum_sum().over(rk),
    )
    d = d.with_columns(
        pc_fld_front_frac=pl.col("pc_fld_front_exp") / pl.col("_n"),
        pc_early_rank=pl.when(pl.col("_cnt_known") > 1)
        .then((pl.col("_rank") - 1) / (pl.col("_cnt_known") - 1).cast(pl.Float64)),
        pc_early_z=pl.when(pl.col("_sd") > 0).then((pl.col("pc_early_mean") - pl.col("_mu")) / pl.col("_sd")),
        pc_lead_others=pl.col("pc_fld_lead_exp") - pl.col("_pc_lead_rate_f"),
        pc_nige_others=pl.col("pc_fld_nige_exp") - pl.col("_pc_nige_rate_f"),
        pc_lead_share=pl.when(pl.col("pc_fld_lead_exp") > 0)
        .then(pl.col("_pc_lead_rate_f") / pl.col("pc_fld_lead_exp")),
        pc_front_inside=pl.col("_front_cum") - pl.col("_pc_front_rate_f"),
        pc_front_outside=pl.col("pc_fld_front_exp") - pl.col("_front_cum"),
        pc_gate_x_early=(pl.col("umaban").cast(pl.Float64) / pl.col("_n") - 0.5) * (pl.col("pc_early_mean") - 0.5),
    )
    return d


def _course_bias(d: pl.DataFrame, pc: PaceConfig) -> pl.DataFrame:
    """3. レースごとの「序盤に前の馬の着順の百分位 − それ以外」を、前日までで集計する（当日のレースは入らない）。"""
    front = pl.col("_early") <= pc.front_pct
    per_race = (d.filter(pl.col("_early").is_not_null())
                .group_by("race_key", "date", "_course", "_vs", "surface")
                .agg(_a=pl.col("_fin").filter(front).mean() - pl.col("_fin").filter(~front).mean())
                .drop_nulls("_a"))

    def daily(keys: list[str]) -> pl.DataFrame:
        # 日の格子は出走の行から作る（その日の結果で行の有無が変わらないように）
        grid = d.select(*keys, "date").unique()
        agg = per_race.group_by(*keys, "date").agg(_s=pl.col("_a").sum(), _c=pl.len())
        return (grid.join(agg, on=[*keys, "date"], how="left")
                .with_columns(pl.col("_s").fill_null(0.0), pl.col("_c").fill_null(0)).sort(*keys, "date"))

    def asof(keys: list[str], name: str) -> pl.DataFrame:
        day = daily(keys)
        return day.with_columns(
            **{f"{name}_s": (pl.col("_s").cum_sum() - pl.col("_s")).over(keys),
               f"{name}_c": (pl.col("_c").cum_sum() - pl.col("_c")).over(keys)}).drop("_s", "_c")

    course = asof(["_course"], "_co")
    surf = asof(["surface"], "_su")
    # 直近 bias_days 日（当日を除く）: 競馬場・芝ダの日ごとの和を、日付の窓で足す
    vday = daily(["_vs"])
    vwin = vday.rolling(index_column="date", period=f"{pc.bias_days}d", closed="left", group_by="_vs").agg(
        _bi_s=pl.col("_s").sum(), _bi_c=pl.col("_c").sum())
    vday = vday.join(vwin, on=["_vs", "date"], how="left").drop("_s", "_c")

    d = (d.join(course, on=["_course", "date"], how="left").join(surf, on=["surface", "date"], how="left")
         .join(vday, on=["_vs", "date"], how="left"))
    g = pl.when(pl.col("_su_c") > 0).then(pl.col("_su_s") / pl.col("_su_c")).otherwise(0.0)
    k, kb = pc.course_prior_races, pc.bias_prior_races
    co_c, bi_c = pl.col("_co_c").fill_null(0), pl.col("_bi_c").fill_null(0)
    d = d.with_columns(
        pc_course_front_adv=(pl.col("_co_s").fill_null(0.0) + k * g) / (co_c + k),
        pc_course_n_log=co_c.cast(pl.Float64).log1p(),
    )
    d = d.with_columns(
        pc_bias_front_adv=(pl.col("_bi_s").fill_null(0.0) + kb * pl.col("pc_course_front_adv")) / (bi_c + kb))
    return d.with_columns(
        pc_style_fit=pl.col("pc_course_front_adv") * (0.5 - pl.col("pc_early_mean")),
        pc_bias_fit=pl.col("pc_bias_front_adv") * (0.5 - pl.col("pc_early_mean")))


def _similar(d: pl.DataFrame, pc: PaceConfig) -> pl.DataFrame:
    """4. その日の展開の側（hi = 先行馬が多い）と同じ側だった過去 n_sim 走の着順。過去のレースの側も出走前の期待で決める。"""
    d = d.sort("horse_id", "date", "race_key").with_columns(_hi=pl.col("pc_fld_front_frac") >= pc.hi_front_frac)
    n = pc.n_sim
    lag = lambda c, k: pl.col(c).shift(k).over("horse_id")  # noqa: E731
    same = [pl.when(lag("_hi", k) == pl.col("_hi")).then(lag("_fin", k)) for k in range(1, n + 1)]
    other = [pl.when(lag("_hi", k) != pl.col("_hi")).then(lag("_fin", k)) for k in range(1, n + 1)]
    allf = [lag("_fin", k) for k in range(1, n + 1)]
    d = d.with_columns(
        _s_sum=pl.sum_horizontal(same), _s_n=pl.sum_horizontal([x.is_not_null().cast(pl.Int32) for x in same]),
        _o_mean=pl.mean_horizontal(other), _a_mean=pl.mean_horizontal(allf))
    m = pc.sim_prior_runs
    return d.with_columns(
        pc_sim_pos=(pl.col("_s_sum") + m * pl.col("_a_mean")) / (pl.col("_s_n") + m),
        pc_sim_n=pl.col("_s_n").cast(pl.Float64),
        pc_sim_minus_other=pl.when(pl.col("_s_n") > 0).then(pl.col("_s_sum") / pl.col("_s_n")) - pl.col("_o_mean"),
    )


def build_pace(races: pl.DataFrame, entries: pl.DataFrame, pc: PaceConfig = PaceConfig()) -> pl.DataFrame:
    d = _prepare(races, entries, pc)
    d = _horse_style(d, pc)
    d = _field(d)
    d = _course_bias(d, pc)
    d = _similar(d, pc)
    return (d.filter(pl.col("date").dt.year() >= pc.from_year)
            .select("race_key", "umaban", *FEATURES).sort("race_key", "umaban"))


SRC_COLS = {"races": ["race_key", "date", "venue_code", "surface", "track_code", "distance", "is_cancelled"],
            "entries": ["race_key", "umaban", "horse_id", "abnormal_code", "finish_pos", "corner1", "corner2", "corner3",
                        "corner4", "running_style"]}


def load_pace(pc: PaceConfig = PaceConfig(), data_dir: Path = DATA_DIR, refresh: bool = False) -> pl.DataFrame:
    path = data_dir / "derived" / f"{VERSION}.parquet"
    meta = path.with_suffix(".json")
    srcs = [data_dir / f"{t}.parquet" for t in SRC_COLS]
    cfg_d = json.loads(json.dumps(asdict(pc)))
    if (not refresh and path.exists() and meta.exists()
            and path.stat().st_mtime >= max(p.stat().st_mtime for p in srcs)
            and json.loads(meta.read_text(encoding="utf-8")).get("pace_config") == cfg_d):
        return pl.read_parquet(path)
    races = pl.read_parquet(data_dir / "races.parquet", columns=SRC_COLS["races"])
    entries = pl.read_parquet(data_dir / "entries.parquet", columns=SRC_COLS["entries"])
    df = build_pace(races, entries, pc)
    df.write_parquet(path)
    meta.write_text(json.dumps({"features": FEATURES, "pace_config": cfg_d}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    return df
