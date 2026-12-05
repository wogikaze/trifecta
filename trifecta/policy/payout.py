"""自己投票インパクトを考慮した実効払戻倍率の計算。"""
from __future__ import annotations

import numpy as np


def effective_pay(pay, s, S, pool, k, t):
    """自身の賭け金をプールへ加えた後の実効払戻倍率（1 円あたり）を算出する。外れ（pay = 0）は 0 のまま返す。

    pay: 確定払戻倍率（1 円あたり）、s: 対象馬への自身の賭け金、S: 当該レースへの自身の総賭け金、
    pool: 単勝の総売上（円）、k: 的中組数（同着頭数）、t: 控除率。
    確定払戻倍率から自身を除く的中票数 W を逆算し、自身の投票額を加算したプールで払戻倍率を再計算する。
    """
    pay = np.asarray(pay, float)
    s = np.asarray(s, float)
    pool = np.asarray(pool, float)
    out = pay.copy()
    hit = (pay > 0) & np.isfinite(pool) & (pool > 0) & (s > 0)
    if hit.any():
        kk = np.broadcast_to(np.asarray(k, float), pay.shape)[hit]
        tt = np.broadcast_to(np.asarray(t, float), pay.shape)[hit]
        SS = np.broadcast_to(np.asarray(S, float), pay.shape)[hit]
        W = pool[hit] * (1 - tt) / (kk * pay[hit])
        out[hit] = (pool[hit] + SS) * (1 - tt) / (kk * (W + s[hit]))
    return out
