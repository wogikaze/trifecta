"""学習済み 3 モデル（models/<name>/）を読み込み、特徴量テーブルから f、p_nomkt、p_naive を推論する。"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import live as LV


def softmax_by_race(score: np.ndarray, race: np.ndarray) -> np.ndarray:
    s = pd.Series(np.asarray(score, float))
    g = np.asarray(race)
    e = np.exp(s - s.groupby(g).transform("max"))
    return (e / e.groupby(g).transform("sum")).to_numpy()


def _boosters(path: Path, prefix: str, seeds) -> list:
    return [lgb.Booster(model_file=str(path / f"{prefix}_seed{seed}.txt")) for seed in seeds]


def _raw(ensemble: list, rows: pd.DataFrame, threads: int) -> np.ndarray:
    """全 seed の raw score 平均値を算出する。カテゴリ水準は Booster に保存された学習時の定義を用いる。"""
    features = ensemble[0].feature_name()
    categories = [name for name in features if name in LV._categorical()]
    cats = dict(zip(categories, ensemble[0].pandas_categorical or [], strict=True))
    x = LV.model_frame(rows, features, cats)
    return np.mean([b.predict(x, raw_score=True, num_threads=threads) for b in ensemble], axis=0)


class TanshoModel:
    def __init__(self, model_dir: Path, threads: int = 2):
        self.dir = Path(model_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        self.k = float(self.meta["power_fit_k"])
        self.threads = threads
        self.residual = _boosters(self.dir, "residual", self.meta["seeds"]["residual"])
        self.nomkt = _boosters(self.dir, "nomkt", self.meta["seeds"]["nomkt"])
        self.naive_features = json.loads((self.dir / "naive_features.json").read_text(encoding="utf-8"))
        self.naive = lgb.Booster(model_file=str(self.dir / "naive.txt"))

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """race_key, umaban 順に f（残差 raw score）、p_nomkt（レース内 softmax）、p_naive（レース内正規化確率）を返す。"""
        rows = frame.sort_values(["race_key", "umaban"]).reset_index(drop=True)
        races = rows["race_key"].to_numpy()
        out = rows[["race_key", "umaban"]].assign(f=_raw(self.residual, rows, self.threads))
        out["p_nomkt"] = softmax_by_race(_raw(self.nomkt, rows, self.threads), races)
        scores = self.naive.predict(rows[self.naive_features].to_numpy(np.float32), num_threads=self.threads)
        out["p_naive"] = scores / pd.Series(scores).groupby(races).transform("sum").to_numpy()
        if "p_mkt" in rows.columns:
            out["p_mkt"] = rows["p_mkt"].to_numpy(float)
        return out
