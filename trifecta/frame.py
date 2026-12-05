"""学習の表（母集団 + 特徴量）と、レース内ソフトマックスの LightGBM の学習。

    load_frame(split, holdout_from, extra=[...]) -> pandas の表（1 行 1 出走、日付順）
    feature_list(blocks_or_columns, pdf) -> 特徴量の列
    train(pdf, cfg, seed) -> (全行の補正 f, 情報)

特徴量のブロック:
  v1（features_v1）、market_v1・market_v2（10 分前までの単勝・馬連）、market_v3（馬連・複勝から逆算した強さ）、
  history_v2、rating_v1、ctx（10 分前の市場の形）、prerace_v1（調教・適性など）、pedigree_v1（血統）、pace_v1（展開）。
"""

from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

from trifecta import evaluate as ev
from trifecta import market_offset as mof
from trifecta import paths
from trifecta import population as POP
from trifecta.features import hist2 as H2
from trifecta.features import market as FM
from trifecta.features import market3 as FM3
from trifecta.features import pace as FPC
from trifecta.features import pedigree as FPD
from trifecta.features import prerace as FP
from trifecta.features import rating as FR
from trifecta.features import v1 as F

RACE = "race_id"
FEATURE_CONFIG = POP.FEATURE_CONFIG

CTX = {
    "ctx_entropy": "10 分前の市場確率のエントロピー（レース単位）",
    "ctx_pmax": "最も人気の馬の市場確率",
    "ctx_p2": "2 番人気の市場確率",
    "ctx_rel_max": "log(自分の市場確率 / 最大)",
    "ctx_n_gt10": "市場確率 10% 超の頭数",
}


def add_ctx(pdf: pd.DataFrame) -> pd.DataFrame:
    """レースの市場の形（10 分前の p_mkt だけから作る）。"""
    p = pdf["p_mkt"].clip(lower=1e-12)
    g = pdf.groupby(RACE)["p_mkt"]
    pdf["ctx_entropy"] = (-(p * np.log(p))).groupby(pdf[RACE]).transform("sum")
    pdf["ctx_pmax"] = g.transform("max")
    pdf["ctx_p2"] = g.transform(lambda v: np.sort(v.to_numpy())[-2] if len(v) > 1 else np.nan)
    pdf["ctx_rel_max"] = np.log(p / pdf["ctx_pmax"])
    pdf["ctx_n_gt10"] = (pdf["p_mkt"] > 0.1).groupby(pdf[RACE]).transform("sum").astype(float)
    return pdf


def blocks() -> dict[str, list[str]]:
    """特徴量のブロック。*_LATE は決定時刻が 10 分前より後のときだけ表にある列で、ないときは feature_list が落とす。"""
    return {"v1": list(F.FEATURES), "market_v1": [*FM.FEATURES, *FM.FEATURES_LATE], "history_v2": list(H2.FEATURES),
            "rating_v1": list(FR.FEATURES),
            "market_v2": [*FM.FEATURES2, *FM.FEATURES2_LATE], "market_v3": [*FM3.FEATURES3, *FM3.FEATURES3_LATE],
            "ctx": list(CTX), "prerace_v1": list(FP.FEATURES),
            "pedigree_v1": list(FPD.FEATURES), FPC.VERSION: list(FPC.FEATURES)}


def load_frame(split: dict, holdout_from: str, extra: list[pl.DataFrame] | None = None) -> pd.DataFrame:
    """母集団に特徴量を結合した表。日付・race_key・umaban の順。

    カテゴリの水準は holdout 以外の行だけから決める（holdout にしかない水準は欠損になる）。
    """
    base, _ = POP.load_population(split, holdout_from)
    base = base.with_columns(pl.col("umaban").cast(pl.Int16))
    fv1 = F.load_features(F.FeatureConfig.from_dict(FEATURE_CONFIG)).select("race_key", *F.FEATURES)
    fv1 = fv1.with_columns(pl.col("umaban").cast(pl.Int16))
    n = FM.DECISION_MIN
    fm = FM.load_market_features(decision_minutes=n).with_columns(pl.col("umaban").cast(pl.Int16))
    fin = pl.read_parquet(paths.PROCESSED / "entries.parquet", columns=["race_key", "umaban", "finish_pos"]).with_columns(
        pl.col("umaban").cast(pl.Int16))
    base = base.join(fin, on=["race_key", "umaban"], how="left")
    h2 = H2.load_hist2().with_columns(pl.col("umaban").cast(pl.Int16))
    df = (base.join(fv1, on=["race_key", "umaban"], how="left").join(fm, on=["race_key", "umaban"], how="left")
          .join(h2, on=["race_key", "umaban"], how="left")
          .join(FM.load_market_v2(decision_minutes=n).with_columns(pl.col("umaban").cast(pl.Int16)),
                on=["race_key", "umaban"], how="left")
          .join(FM3.load_market_v3(decision_minutes=n).with_columns(pl.col("umaban").cast(pl.Int16)),
                on=["race_key", "umaban"], how="left")
          .join(FR.load_rating().with_columns(pl.col("umaban").cast(pl.Int16)), on=["race_key", "umaban"], how="left")
          .join(FP.load_prerace().with_columns(pl.col("umaban").cast(pl.Int16)), on=["race_key", "umaban"], how="left")
          .join(FPD.load_pedigree().with_columns(pl.col("umaban").cast(pl.Int16)), on=["race_key", "umaban"],
                how="left"))
    for e in extra or []:
        df = df.join(e.with_columns(pl.col("umaban").cast(pl.Int16)), on=["race_key", "umaban"], how="left")
    pdf = df.to_pandas()
    pdf["date"] = pd.to_datetime(pdf["date"])
    pdf[RACE] = pdf["race_key"]
    pdf = add_ctx(pdf)
    for c in F.CATEGORICAL:
        if c in pdf:
            cats = pdf.loc[pdf["split"] != POP.HOLDOUT, c].astype("category").cat.categories
            pdf[c] = pd.Categorical(pdf[c], categories=cats)
    return pdf.sort_values(["date", "race_key", "umaban"]).reset_index(drop=True)


def feature_list(names: list[str], pdf: pd.DataFrame) -> list[str]:
    """ブロック名か列名の並びから、表にある特徴量の列（重複なし、並びは保つ）。"""
    b = blocks()
    cols = []
    for name in names:
        cols += b[name] if name in b else [name]
    return [c for c in dict.fromkeys(cols) if c in pdf.columns]


def train(pdf: pd.DataFrame, cfg: dict, seed: int, *, booster_out: list | None = None) -> tuple[np.ndarray, dict]:
    """1 つの seed で、split == "train" の行で学習し、split == "valid" の行で early stopping する。

    目的関数はレース内ソフトマックス（同着は等分）、オフセットは log(cfg["init"] の列)。全行の補正 f（生のスコア）を返す。
    cfg: features, init, params, num_boost_round, early_stopping_rounds, train_from。
    """
    feats = feature_list(cfg["features"], pdf)
    cats = [c for c in F.CATEGORICAL if c in feats]
    init = np.log(np.clip(pdf[cfg["init"]].to_numpy(float), ev.EPS, None))
    tr = (pdf["split"] == "train") & (pdf["date"] >= pd.Timestamp(cfg.get("train_from", "2004-01-01")))
    va = pdf["split"] == "valid"
    obj = mof.RaceSoftmax(pdf.loc[tr, RACE].to_numpy(), pdf.loc[tr, "y"].to_numpy(float))
    ev_va = mof.RaceSoftmax(pdf.loc[va, RACE].to_numpy(), pdf.loc[va, "y"].to_numpy())
    dtr = lgb.Dataset(pdf.loc[tr, feats], label=pdf.loc[tr, "y"].to_numpy(float), init_score=init[tr.to_numpy()],
                      categorical_feature=cats, free_raw_data=False)
    dva = lgb.Dataset(pdf.loc[va, feats], label=pdf.loc[va, "y"].to_numpy(float), init_score=init[va.to_numpy()],
                      categorical_feature=cats, reference=dtr, free_raw_data=False)
    params = {**cfg["params"], "objective": obj.objective, "metric": "None", "seed": seed, "verbose": -1}
    log: dict = {}
    t0 = time.time()
    b = lgb.train(params, dtr, num_boost_round=cfg["num_boost_round"], valid_sets=[dva],
                  valid_names=["valid"], feval=mof.make_feval({id(dva): ev_va}),
                  callbacks=[lgb.early_stopping(cfg["early_stopping_rounds"], verbose=False),
                             lgb.record_evaluation(log)])
    if booster_out is not None:
        booster_out.append(b)
    f = b.predict(pdf[feats], num_iteration=b.best_iteration, raw_score=True)
    info = {"seed": seed, "best_iteration": b.best_iteration, "train_seconds": round(time.time() - t0, 1),
            "valid_logloss_best": float(log["valid"]["race_logloss"][b.best_iteration - 1]),
            "n_features": len(feats), "n_train_rows": int(tr.sum()), "n_valid_rows": int(va.sum())}
    return f, info
