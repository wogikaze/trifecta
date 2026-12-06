"""単勝本命モデルの学習と推論。

確定単勝オッズの市場確率 p_final を土台（オフセット）にしたレース内ソフトマックス
    P(i 番の馬が勝つ) = softmax_i(f_i + log p_final_i)
で、市場との差分 f だけを LightGBM で学ぶ（勾配 p − y、ヘッセ p(1 − p)）。確定オッズは学習の土台だけに使い、入力には入れない。
入力は前日までの 222 列 + 6 分前までのオッズ 9 列（dataset.feature_list）。乱数の種 4 本で学び、f は 4 本の平均。

当日は、確定オッズの代わりに 6 分前の市場確率 p_m5 を土台にして p = softmax(f + log p_m5) とする（policy.py）。
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import dataset

LABEL = "win"


def race_softmax(raw: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """レースごとのソフトマックス（行はレース順に並べ、starts = 各レースの先頭行）。"""
    mx = np.maximum.reduceat(raw, starts)
    sizes = np.diff(np.append(starts, len(raw)))
    e = np.exp(raw - np.repeat(mx, sizes))
    return e / np.repeat(np.add.reduceat(e, starts), sizes)


def starts_of(race_id: pd.Series) -> np.ndarray:
    return np.flatnonzero(race_id.ne(race_id.shift()).to_numpy())


def add_market_prob(df: pd.DataFrame, odds_col: str, prob_col: str) -> pd.DataFrame:
    inv = 1 / df[odds_col].where(df[odds_col] > 0)
    df[prob_col] = inv / inv.groupby(df["race_id"]).transform("sum")
    return df


def add_p_final(df: pd.DataFrame) -> pd.DataFrame:
    return add_market_prob(df, "win_odds", "p_final")


def training_rows(feat: pd.DataFrame, start: str, end: str | pd.Timestamp, offset: str = "final") -> pd.DataFrame:
    """start 以上 end 未満で、全頭のオフセット対象オッズがそろうレース（取消・除外は特徴量の段階で除いてある）。"""
    odds_col = "win_odds" if offset == "final" else "odds_m5"
    tr = feat[(feat["date"] >= start) & (feat["date"] < pd.Timestamp(end))].copy()
    tr = add_market_prob(tr, odds_col, "p_offset")
    tr = tr[tr["p_offset"].notna().groupby(tr["race_id"]).transform("all")]
    return tr.sort_values(["date", "race_id", "umaban"], kind="stable").reset_index(drop=True)


def train(feat: pd.DataFrame, cfg: dict, end: str | pd.Timestamp, out: Path, log=print, retrain: bool = True) -> dict:
    """end より前のレースで種の数だけ学び、out/honmei_<種>.txt と meta.json を書く。feat は dataset.with_odds の結果。"""
    m = cfg["model"]
    offset = m.get("offset", "final")
    cols = dataset.feature_list()
    tr = training_rows(feat, m["train_start"], end, offset=offset)
    st = starts_of(tr["race_id"])
    off = np.log(tr["p_offset"].to_numpy())

    def objective(preds: np.ndarray, data: lgb.Dataset):
        p = race_softmax(preds + off, st)
        return p - data.get_label(), np.maximum(p * (1 - p), 1e-6)

    out.mkdir(parents=True, exist_ok=True)
    todo = [seed for seed in m["seeds"] if retrain or not (out / f"honmei_{seed}.txt").exists()]
    if todo:
        y = tr[LABEL].to_numpy(dtype=float)
        dtrain = lgb.Dataset(tr[cols], label=y, free_raw_data=False).construct()
        for seed in todo:
            t0 = time.time()
            b = lgb.train({**m["params"], "seed": seed, "objective": objective}, dtrain,
                          num_boost_round=m["num_boost_round"])
            b.save_model(str(out / f"honmei_{seed}.txt"))
            log(f"学習 種 {seed}: {len(tr):,} 行、{time.time() - t0:.0f} 秒")
    meta = {"name": cfg["name"], "offset": offset, "train_start": m["train_start"], "train_end": str(pd.Timestamp(end).date()),
            "rows": int(len(tr)), "races": int(tr["race_id"].nunique()), "last_date": f"{tr['date'].max():%Y-%m-%d}",
            "seeds": m["seeds"], "features": cols, "trained_at": datetime.now().isoformat(timespec="seconds")}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


class Honmei:
    """学習済みの種 4 本。predict_f は f（4 本の生の出力の平均）を返す。"""

    def __init__(self, model_dir: Path):
        self.dir = Path(model_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        self.features = self.meta["features"]
        self.boosters = [lgb.Booster(model_file=str(self.dir / f"honmei_{s}.txt")) for s in self.meta["seeds"]]

    def predict_f(self, df: pd.DataFrame) -> np.ndarray:
        return np.mean([b.predict(df[self.features], raw_score=True) for b in self.boosters], axis=0)
