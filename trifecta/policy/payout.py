"""払戻の計算。"""
from __future__ import annotations

import numpy as np


def effective_pay(pay, s, S, pool, k, t):
    """自分の賭け金を入れた後の払戻（1 円あたり）。pay = 0（外れ）はそのまま 0。

    pay: 確定の払戻（1 円あたり）、s: その馬への自分の賭け金、S: そのレースの自分の賭け金の合計、
    pool: 単勝の総票数（円）、k: 的中の組の数（同着）、t: 控除率。
    確定の払戻から自分の票のない的中票数 W を逆算し、自分の票を足したプールで払戻を作り直す。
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
