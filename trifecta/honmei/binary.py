"""LightGBM の二値分類（scikit-learn なしで lightgbm.LGBMClassifier と同じ設定・同じ出力にする）。

移植元は LGBMClassifier(**params) を使っていた。n_estimators を学習の回数にし、残りの設定はそのまま lgb.train に渡す
（LGBMClassifier の既定値は LightGBM 本体の既定値と同じ）。
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd


class Binary:
    def __init__(self, params: dict):
        p = dict(params)
        self.rounds = int(p.pop("n_estimators", 100))
        p.setdefault("objective", "binary")
        self.params = p
        self.booster: lgb.Booster | None = None

    def fit(self, x: pd.DataFrame, y) -> "Binary":
        self.booster = lgb.train(self.params, lgb.Dataset(x, label=np.asarray(y, dtype=float)), num_boost_round=self.rounds)
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        p = self.booster.predict(x)
        return np.column_stack([1 - p, p])
