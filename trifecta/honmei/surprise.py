"""負けて強し（予想外度）。特徴量の prev1_surprise などと elo_v9 の元。

(1) 1 年ずつ学習し直した二値分類のモデル（前日までの 31 列 = M8）で、Y 年のレースを「Y 年より前（かつ train_end より前）」のデータだけで予想する。
(2) 各レースを n_sim 回シミュレーション（勝率に比例して 1 着から順に決める Plackett-Luce、Gumbel 法）し、
    予想外度 surprise = P(シミュレーションの着順が実際より良い) − P(実際より悪い)、p_better = P(実際より良い) を出す。
そのレースの結果から作る値なので、特徴量には前走以前の値だけを使う（features.add_fus）。
各レースの乱数シードは (基準シード, race_id) から決定的に決めるため、末尾に未来のレースを追加しても過去レースの値は変わらない。
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .binary import Binary

M8 = ["place", "surface", "course_flag", "distance", "going", "class_code", "n_horses", "umaban", "sex", "age", "weight_carried",
      "body_weight", "affiliation", "prev1_finish_ratio", "prev2_finish_ratio", "prev3_finish_ratio", "past_target_rate", "past_win_rate",
      "n_past", "same_cond_speed", "sire_cond_top3_rate", "prev1_last3f_rank", "avg5_last3f_rank", "prev1_early_pos", "avg5_early_pos",
      "ch_last_f4", "ch_last_lap1", "days_since_last", "runs_since_layoff", "prev1_speed", "avg5_speed"]
CATEGORICAL = ["place", "surface", "going", "sex", "course_flag", "affiliation"]


def race_seed(race_id: str, base_seed: int = 0) -> int:
    """レース ID と基準シードから決定的な 64bit 乱数シードを作る。"""
    digest = hashlib.blake2b(f"{base_seed}:{race_id}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def simulate(df: pd.DataFrame, seed: int, n_sim: int) -> pd.DataFrame:
    """レースごとに独立な乱数生成器（race_seed）で Plackett-Luce シミュレーションを行う。"""
    if df.empty:
        return pd.DataFrame(columns=["race_id", "umaban", "p_better", "p_worse", "surprise"])
    g = df.sort_values(["race_id", "umaban"], kind="stable")
    rids = g["race_id"].to_numpy()
    umas = g["umaban"].to_numpy()
    logp = np.log(g["pred"].to_numpy(dtype=float).clip(1e-12)).astype(np.float32)
    actual = g["rank_ok"].to_numpy()
    starts = np.flatnonzero(g["race_id"].ne(g["race_id"].shift()).to_numpy())
    ends = np.append(starts[1:], len(g))
    p_better = np.empty(len(g), dtype=np.float64)
    p_worse = np.empty(len(g), dtype=np.float64)
    for s, e in zip(starts, ends):
        n = e - s
        rng = np.random.default_rng(race_seed(str(rids[s]), seed))
        keys = logp[s:e][None, :] + rng.gumbel(size=(n_sim, n)).astype(np.float32)
        sim_rank = (-keys).argsort(axis=1).argsort(axis=1) + 1
        act = actual[s:e][None, :]
        p_better[s:e] = (sim_rank < act).mean(axis=0)
        p_worse[s:e] = (sim_rank > act).mean(axis=0)
    return pd.DataFrame({"race_id": rids, "umaban": umas, "p_better": p_better, "p_worse": p_worse, "surprise": p_better - p_worse})


def compute(feat: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """feat = features.build_base の結果（全期間）。戻り値は race_id・umaban・date・pred・surprise・p_better。"""
    df = feat[feat["date"] >= cfg["train_start"]].copy()
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    train_end = pd.Timestamp(cfg["train_end"])
    preds = []
    models: dict[pd.Timestamp, Binary] = {}
    for y in range(cfg["first_year"], df["date"].dt.year.max() + 1):
        test = df[df["date"].dt.year == y].copy()
        if test.empty:
            continue
        end = min(pd.Timestamp(f"{y}-01-01"), train_end)
        if end not in models:
            tr = df[df["date"] < end]
            models[end] = Binary(cfg["params"]).fit(tr[M8], tr["win"])
        test["pred"] = models[end].predict_proba(test[M8])[:, 1]
        test["pred"] /= test.groupby("race_id")["pred"].transform("sum")
        preds.append(test[["date", "race_id", "umaban", "rank", "pred"]])
    if not preds:
        return pd.DataFrame(columns=["date", "race_id", "umaban", "pred", "surprise", "p_better"])
    oos = pd.concat(preds, ignore_index=True)
    oos["field"] = oos.groupby("race_id")["umaban"].transform("size")
    oos["rank_ok"] = oos["rank"].where(oos["rank"] > 0, oos["field"])
    seed = int(cfg.get("seed", 0))
    sim = simulate(oos, seed, int(cfg["n_sim"]))
    oos = oos.merge(sim, on=["race_id", "umaban"], how="left")
    oos.loc[oos["rank"] <= 0, ["p_better", "p_worse", "surprise"]] = np.nan
    return oos[["date", "race_id", "umaban", "pred", "surprise", "p_better"]]
