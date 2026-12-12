"""足す列のリークの点検: ある日のレースの結果の列を壊しても、その日の行の足す列が変わらないことを確かめる。

期間 [start, end) の単勝本命モデルの表で、最後の開催日の結果の列（着順・タイムから作った値・通過順・ペースなど）をでたらめな値に替え、
add_corrections・add_xdomain を作り直して、その日の行の 64 列が元と完全に一致するかを見る。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..honmei import dataset as HD
from . import extra

OUTCOME = ["rank", "finish_ratio", "win", "speed", "last3f", "pci", "early_pos", "race_pace", "pace_burden", "time_sec",
           "corner1", "corner2", "corner3", "corner4"]


def _both(df: pd.DataFrame, training: pd.DataFrame) -> pd.DataFrame:
    x = extra.add_xdomain(extra.add_corrections(df), training)
    return x.set_index(["race_id", "umaban"])[extra.CORR_COLS + extra.XD_COLS].sort_index()


def check(start: str, end: str, log_fn=print) -> bool:
    d = HD.out_dir()
    df = pd.read_pickle(d / "features.pkl")
    df = df[(df["date"] >= start) & (df["date"] < end)].reset_index(drop=True)
    tr = pd.read_pickle(d / "training.pkl")
    tr = tr[tr["date"] < end]
    day = df["date"].max()
    rows = df["date"] == day
    bad = df.copy()
    rng = np.random.default_rng(0)
    for c in OUTCOME:
        if c in bad.columns:
            bad[c] = bad[c].astype(float)
            v = bad.loc[rows, c].to_numpy(dtype=float)
            bad.loc[rows, c] = rng.permutation(v) + rng.normal(0, 1, len(v))
    a, b = _both(df, tr), _both(bad, tr)
    keys = df.loc[rows, ["race_id", "umaban"]].apply(tuple, axis=1).tolist()
    a, b = a.loc[keys], b.loc[keys]
    same = np.isclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True)
    diff = [c for c, ok in zip(a.columns, same.all(axis=0)) if not ok]
    log_fn(f"{day:%Y-%m-%d} の {rows.sum():,} 頭 × {a.shape[1]} 列: " + ("すべて一致（リークなし）" if not diff else f"変わった列 {diff}"))
    return not diff
