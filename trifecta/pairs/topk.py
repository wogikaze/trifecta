"""2 着以内・3 着以内を直接学ぶ 2 値のモデル（F の材料）。

入力は単勝本命モデルと同じ 231 列（前日までの 222 列 + 6 分前までのオッズ 9 列、honmei.dataset.feature_list）。
目的変数は「着順が k 着以内」（k = 2, 3）。1 年ずつ、その年の 1 月 1 日より前のレースだけで学び直し、その年のレースを予想する。
予想はレース内で確率の合計が min(k, 頭数) になるように、生のスコアに同じ値を足してそろえる（engine.shift_to_sum）。

出力: <PROCESSED>/derived/pairs/topk.parquet（race_id・umaban・p2・p3）。モデルは <MODELS>/pairs_topk/top<k>_<年>.txt
（同じ年はやり直さない。--retrain で作り直す）。
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .. import paths
from ..honmei import dataset as HD
from . import data, engine

log = logging.getLogger(__name__)


def model_dir() -> Path:
    return paths.MODELS / "pairs_topk"


def load_features() -> pd.DataFrame:
    d = HD.out_dir()
    feat = HD.with_odds(pd.read_pickle(d / "features.pkl"), pd.read_pickle(d / "odds_win.pkl"), pd.read_pickle(d / "odds_quinella.pkl"))
    return feat.sort_values(["date", "race_id", "umaban"], kind="stable").reset_index(drop=True)


def train_year(feat: pd.DataFrame, year: int, cfg: dict, retrain: bool = False) -> None:
    t = cfg["topk"]
    out = model_dir()
    out.mkdir(parents=True, exist_ok=True)
    cols = HD.feature_list()
    tr = None
    for k in (2, 3):
        f = out / f"top{k}_{year}.txt"
        if f.exists() and not retrain:
            continue
        if tr is None:
            tr = feat[(feat["date"] >= t["train_start"]) & (feat["date"] < f"{year}-01-01") & (feat["rank"] > 0)]
        t0 = time.time()
        b = lgb.train({**t["params"], "objective": "binary"}, lgb.Dataset(tr[cols], label=tr["rank"].between(1, k).to_numpy(dtype=float)),
                      num_boost_round=t["num_boost_round"])
        b.save_model(str(f))
        log.info("学習 %d 着以内 %d: %s 行、%.0f 秒", k, year, f"{len(tr):,}", time.time() - t0)


def predict_year(feat: pd.DataFrame, year: int) -> pd.DataFrame:
    x = feat[feat["date"].dt.year == year].sort_values(["race_id", "umaban"], kind="stable")
    cols = HD.feature_list()
    out = x[["race_id", "umaban"]].copy()
    pos = x.groupby("race_id", sort=False).indices
    for k in (2, 3):
        raw = lgb.Booster(model_file=str(model_dir() / f"top{k}_{year}.txt")).predict(x[cols], raw_score=True)
        vals = np.empty(len(x))
        for ii in pos.values():
            vals[ii] = engine.shift_to_sum(raw[ii], min(k, len(ii)))
        out[f"p{k}"] = vals
    return out


def run(cfg: dict, retrain: bool = False) -> pd.DataFrame:
    feat = load_features()
    years = list(range(int(cfg["topk"]["first_year"]), int(cfg["topk"]["last_year"]) + 1))
    parts = []
    for y in years:
        train_year(feat, y, cfg, retrain)
        parts.append(predict_year(feat, y))
        log.info("予想 %d: %s 頭", y, f"{len(parts[-1]):,}")
    p = pd.concat(parts, ignore_index=True)
    p.to_parquet(data.out_dir() / "topk.parquet", index=False)
    return p
