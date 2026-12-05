"""学習・評価の母集団（1 行 1 出走）。

母集団の条件:

1. race_universe（中止でないレース、異常区分 1〜3 の馬を除く）。
2. 6 つのオッズ源（発走 60・30・10・5 分前、最後の中間、確定）すべてで全出走馬の単勝オッズがあるレース。
3. features_v1 が全出走馬にあるレース。
4. 勝ち馬（y=1）のいるレース。

p_mkt は 10 分前の単勝オッズの power_fit。k は train の期間の結果だけで当てはめる。
split は configs の期間（train・valid・test）と、それより後の holdout。

    build_population(uni, odds, feat_keys, split, holdout_from) -> (母集団, 情報)   # 純粋な関数
    load_population(split, holdout_from) -> 母集団（キャッシュ derived/population.parquet と .json）
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import polars as pl

from trifecta import paths
from trifecta.features import market_odds as mo
from trifecta.features import v1 as F

HOLDOUT = "holdout"
ODDS_SOURCES = ("60", "30", "10", "5", "last", "final")
DECISION = "10"  # p_mkt に使うオッズ源（発走 10 分前）
CACHE_NAME = "population"
FEATURE_CONFIG = dict(min_year=1986, not_started_codes=[1, 2, 3], n_last=5, n_recent_mean=3,
                      rate_prior_strength=20.0, recent_days=365, speed_min_n=30, behind_clip=[-2.0, 10.0],
                      fig_clip=[-10.0, 10.0], training_window_days=14)


def _d(s: str):
    return pd.Timestamp(s).date()


def build_population(uni: pl.DataFrame, odds: dict[str, pl.DataFrame], feat_keys: pl.DataFrame,
                     split: dict, holdout_from: str) -> tuple[pl.DataFrame, dict]:
    """母集団（race_key, umaban, date, split, p_mkt, y）と情報（k、落としたレース数）を返す。

    uni: race_universe の形（race_key, date, umaban, y）。odds: オッズ源 → (race_key, umaban, win_odds)。
    feat_keys: features_v1 のある (race_key, umaban)。
    """
    assert _d(split["test"][1]) < _d(holdout_from), "holdout は test の後でなければならない"
    df = uni.filter(pl.col("date") >= _d(split["train"][0])).select("race_key", "date", "umaban", "y")
    df = df.with_columns(
        split=pl.when(pl.col("date").is_between(*map(_d, split["train"]))).then(pl.lit("train"))
        .when(pl.col("date").is_between(*map(_d, split["valid"]))).then(pl.lit("valid"))
        .when(pl.col("date").is_between(*map(_d, split["test"]))).then(pl.lit("test"))
        .when(pl.col("date") >= _d(holdout_from)).then(pl.lit(HOLDOUT)))
    assert df["split"].null_count() == 0, "どの分割にも入らない日付がある"
    for s in ODDS_SOURCES:
        o = odds[s].select("race_key", pl.col("umaban").cast(df["umaban"].dtype), pl.col("win_odds").alias(f"odds_{s}"))
        df = df.join(o, on=["race_key", "umaban"], how="left")
    info = {"n_races_universe": df["race_key"].n_unique()}
    bad_by = {s: df.filter(pl.col(f"odds_{s}").is_null() | (pl.col(f"odds_{s}") <= 0)) for s in ODDS_SOURCES}
    info["n_races_missing_odds_by_source"] = {s: int(b["race_key"].n_unique()) for s, b in bad_by.items()}
    bad = pl.concat([b["race_key"] for b in bad_by.values()]).unique()
    df = df.filter(~pl.col("race_key").is_in(bad.implode()))
    info["n_races_after_common_odds"] = df["race_key"].n_unique()
    # k は train だけで当てはめる（特徴量の有無で絞る前）
    tr = df.filter(pl.col("split") == "train").select("race_key", f"odds_{DECISION}", "y").to_pandas()
    k = mo.fit_power_k(tr, odds=f"odds_{DECISION}")
    info["power_fit_k"] = k
    info["power_fit_n_train_races"] = int(tr["race_key"].nunique())

    fk = feat_keys.select("race_key", pl.col("umaban").cast(df["umaban"].dtype)).unique().with_columns(
        _has_feat=pl.lit(True))
    df = df.join(fk, on=["race_key", "umaban"], how="left")
    miss = df.filter(pl.col("_has_feat").is_null())
    info["n_races_dropped_missing_features"] = int(miss["race_key"].n_unique())
    df = df.filter(~pl.col("race_key").is_in(miss["race_key"].unique().implode())).drop("_has_feat")
    nowin = df.group_by("race_key").agg(pl.col("y").sum()).filter(pl.col("y") == 0)
    info["n_races_dropped_no_winner"] = nowin.height
    df = df.filter(~pl.col("race_key").is_in(nowin["race_key"].implode())).sort("date", "race_key", "umaban")

    p = mo.market_probs(df.select("race_key", f"odds_{DECISION}").to_pandas(), "power_fit", k=k,
                        odds=f"odds_{DECISION}")["p_market"].to_numpy()
    df = df.with_columns(p_mkt=pl.Series(p, dtype=pl.Float64)).select("race_key", "umaban", "date", "split", "p_mkt", "y")
    info["n_races_by_split"] = {r["split"]: r["n"] for r in
                                df.group_by("split").agg(n=pl.col("race_key").n_unique()).to_dicts()}
    info["n_horses_by_split"] = {r["split"]: r["n"] for r in df.group_by("split").agg(n=pl.len()).to_dicts()}
    info["date_max"] = str(df["date"].max())
    return df, info


def _sources(data_dir: Path) -> list[Path]:
    return [data_dir / "races.parquet", data_dir / "entries.parquet", data_dir / "payouts.parquet",
            data_dir / "odds_final.parquet", *(data_dir / "odds_ts_win").glob("year=*/*.parquet"),
            data_dir / "derived" / f"{F.FEATURES_VERSION}.parquet"]


def _odds(data_dir: Path, s: str) -> pl.DataFrame:
    return mo.final_odds(data_dir=data_dir) if s == "final" else mo.pre_deadline_odds(
        None if s == "last" else int(s), data_dir=data_dir)


def load_population(split: dict, holdout_from: str, data_dir: Path | None = None,
                    refresh: bool = False) -> tuple[pl.DataFrame, dict]:
    """母集団と情報。元の表より新しいキャッシュがあればそれを読む（分割の設定が同じときだけ）。"""
    data_dir = Path(data_dir or paths.PROCESSED)
    out = data_dir / "derived" / f"{CACHE_NAME}.parquet"
    meta = out.with_suffix(".json")
    key = {"split": {k: list(v) for k, v in split.items()}, "holdout_from": holdout_from}
    srcs = [p for p in _sources(data_dir) if p.exists()]
    if (not refresh and out.exists() and meta.exists()
            and out.stat().st_mtime >= max(p.stat().st_mtime for p in srcs)):
        info = json.loads(meta.read_text(encoding="utf-8"))
        if info.get("key") == key:
            return pl.read_parquet(out), info
    uni = mo.race_universe(data_dir=data_dir)
    feat = F.load_features(F.FeatureConfig.from_dict(FEATURE_CONFIG), data_dir).select("race_key", "umaban")
    pop, info = build_population(uni, {s: _odds(data_dir, s) for s in ODDS_SOURCES}, feat, split, holdout_from)
    info["key"] = key
    out.parent.mkdir(parents=True, exist_ok=True)
    pop.write_parquet(out)
    meta.write_text(json.dumps(info, indent=1, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    return pop, info
