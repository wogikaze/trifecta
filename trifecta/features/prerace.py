"""発走前の情報の特徴量 prerace_v1。1 行 = 1 レースの 1 出走馬。

`prerace_cov.build_covariates` の共変量のうち、features_v1 にないものだけを `pr_` を付けて返す。
調教は train_date < レースの日、過去のレースは date < レースの日だけを使う（tests/test_features_prerace.py）。
障害のレースは build_covariates の対象外なので行がない（結合すると欠損）。
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from trifecta.features import prerace_cov as P
from trifecta.paths import PROCESSED as DATA_DIR

VERSION = "prerace_v1"
FROM_YEAR = 2004   # 探索の母集団（preds_offset_lgbm）の最初の年。これより前のレースの行は作らない（過去の成績には使う）

# 列名 -> (build_covariates の列, 説明)
FEATURES = {
    "pr_slope_best4f": ("slope_best4f", "坂路 4F の 14 日以内で最速の 1 本 − その日・トレセンの速い方 10% 点（秒）"),
    "pr_slope_best1f": ("slope_best1f", "その 1 本のラスト 1F"),
    "pr_wood_best3f": ("wood_best3f", "ウッド 3F の 14 日以内で最速の 1 本 − その日・トレセン・コースの速い方 10% 点（秒）"),
    "pr_wood_best1f": ("wood_best1f", "その 1 本のラスト 1F"),
    "pr_hw_vs_mean": ("hw_vs_mean", "馬体重 − 過去 5 走の馬体重の平均"),
    "pr_runs_90d": ("runs_90d", "90 日以内の出走数"),
    "pr_apt_going": ("apt_going", "芝の同じ馬場（良かそれ以外か）での相対タイムの平均 − 全体の平均（縮小）"),
    "pr_apt_going_n": ("apt_going_n", "その件数"),
    "pr_apt_dist": ("apt_dist", "芝の近い距離（±200 m）での同じもの"),
    "pr_apt_dist_n": ("apt_dist_n", "その件数"),
    "pr_apt_venue": ("apt_venue", "芝の同じ競馬場での同じもの"),
    "pr_prev_dirt": ("prev_dirt", "前走がダートか"),
    "pr_blinker_change": ("blinker_change", "前走からのブリンカーの付け外し"),
    "pr_trend": ("trend", "芝の直近の相対タイム − 芝の相対タイムの平均"),
}


def build_years(races: pl.DataFrame, entries: pl.DataFrame, slope: pl.DataFrame, wood: pl.DataFrame,
                cc: P.CovConfig = P.CovConfig(), from_year: int = FROM_YEAR) -> pl.DataFrame:
    """年ごとに build_covariates を呼ぶ（調教との結合が大きくならないように）。入力は load_sources と同じ列。"""
    yr = races.select("race_key", pl.col("date").dt.year().alias("yr"))
    out = []
    for y in sorted(v for v in yr["yr"].unique().to_list() if v >= from_year):
        keys = yr.filter(pl.col("yr") == y)["race_key"].to_list()
        lo = pl.date(y, 1, 1) - pl.duration(days=cc.train_window_days + 2)
        hi = pl.date(y + 1, 1, 1)
        s = slope.filter((pl.col("train_date") >= lo) & (pl.col("train_date") < hi))
        w = wood.filter((pl.col("train_date") >= lo) & (pl.col("train_date") < hi))
        cov = P.build_covariates(races, entries, s, w, keys, resid=None, cc=cc)
        out.append(cov.select("race_key", pl.col("umaban").cast(pl.Int16),
                              *[pl.col(src).alias(c) for c, (src, _) in FEATURES.items()]))
    return pl.concat(out).sort("race_key", "umaban")


def load_prerace(data_dir: Path = DATA_DIR, refresh: bool = False) -> pl.DataFrame:
    path = data_dir / "derived" / f"{VERSION}.parquet"
    srcs = [data_dir / f"{t}.parquet" for t in ("races", "entries", "training_slope", "training_wood")]
    if not refresh and path.exists() and path.stat().st_mtime >= max(p.stat().st_mtime for p in srcs):
        return pl.read_parquet(path)
    races, entries, slope, wood = P.load_sources(data_dir)
    df = build_years(races, entries, slope, wood)
    df.write_parquet(path)
    path.with_suffix(".json").write_text(json.dumps(
        {"features": {k: v[1] for k, v in FEATURES.items()}, "cov_config": P.CovConfig().__dict__},
        ensure_ascii=False, indent=1, default=str))
    return df
