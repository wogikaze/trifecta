"""負けて強し（予想外度）。特徴量の prev1_surprise などと elo_v9 の元。

(1) 1 年ずつ学習し直した二値分類のモデル（前日までの 31 列 = M8）で、Y 年のレースを「Y 年より前（かつ train_end より前）」のデータだけで予想する。
(2) 各レースを n_sim 回シミュレーション（勝率に比例して 1 着から順に決める Plackett-Luce、Gumbel 法）し、
    予想外度 surprise = P(シミュレーションの着順が実際より良い) − P(実際より悪い)、p_better = P(実際より良い) を出す。
そのレースの結果から作る値なので、特徴量には前走以前の値だけを使う（features.add_fus）。
乱数は区間ごとに種を決める（configs/honmei.yaml の surprise.segments）。同じ区間の中ではレースの集合が同じなら同じ値になる。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .binary import Binary

M8 = ["place", "surface", "course_flag", "distance", "going", "class_code", "n_horses", "umaban", "sex", "age", "weight_carried",
      "body_weight", "affiliation", "prev1_finish_ratio", "prev2_finish_ratio", "prev3_finish_ratio", "past_target_rate", "past_win_rate",
      "n_past", "same_cond_speed", "sire_cond_top3_rate", "prev1_last3f_rank", "avg5_last3f_rank", "prev1_early_pos", "avg5_early_pos",
      "ch_last_f4", "ch_last_lap1", "days_since_last", "runs_since_layoff", "prev1_speed", "avg5_speed"]
CATEGORICAL = ["place", "surface", "going", "sex", "course_flag", "affiliation"]


def simulate(df: pd.DataFrame, rng: np.random.Generator, n_sim: int) -> pd.DataFrame:
    out = []
    for n, g in df.groupby("field"):
        g = g.sort_values(["race_id", "umaban"])
        races = g["race_id"].to_numpy().reshape(-1, n)[:, 0]
        logp = np.log(g["pred"].to_numpy().reshape(-1, n).clip(1e-12)).astype(np.float32)
        actual = g["rank_ok"].to_numpy().reshape(-1, n)
        for s in range(0, len(races), 200):
            lp = logp[s:s + 200]
            keys = lp[:, None, :] + rng.gumbel(size=(len(lp), n_sim, n)).astype(np.float32)
            sim_rank = (-keys).argsort(axis=2).argsort(axis=2) + 1
            act = actual[s:s + 200][:, None, :]
            out.append(pd.DataFrame({"race_id": np.repeat(races[s:s + 200], n),
                                     "umaban": g["umaban"].to_numpy().reshape(-1, n)[s:s + 200].ravel(),
                                     "p_better": (sim_rank < act).mean(axis=1).ravel(), "p_worse": (sim_rank > act).mean(axis=1).ravel()}))
    res = pd.concat(out)
    res["surprise"] = res["p_better"] - res["p_worse"]
    return res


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
    oos = pd.concat(preds, ignore_index=True)
    out = []
    for seg in cfg["segments"]:
        s = oos[(oos["date"] >= seg["from"]) & (oos["date"] < seg["to"])].copy()
        if s.empty:
            continue
        s["field"] = s.groupby("race_id")["umaban"].transform("size")
        s["rank_ok"] = s["rank"].where(s["rank"] > 0, s["field"])
        s = s.merge(simulate(s, np.random.default_rng(seg["seed"]), cfg["n_sim"]), on=["race_id", "umaban"], how="left")
        s.loc[s["rank"] <= 0, ["p_better", "p_worse", "surprise"]] = np.nan
        out.append(s[["date", "race_id", "umaban", "pred", "surprise", "p_better"]])
    return pd.concat(out, ignore_index=True)
