"""組の確率を出す式（どれもレース 1 つ分の配列を受け取る。過去の検証と当日で同じ関数を使う）。

1. 勝率 p1 から 1〜3 着の並びの確率 T[a, b, c] を作る（tensor）。2 着・3 着は「残りの馬の中で p^λ に比例して選ぶ」
   （λ は 2 着・3 着ごとに最尤で決める。fit_lambda）
2. T を、各馬の 1 着・2 着・3 着の確率が (p1, p2 − p1, p3 − p2) になるように比例で直す（rake_tensor）。
   p2・p3 は 2・3 着以内を直接学んだモデルの確率（topk.py）。直した T を F と呼ぶ
3. 馬連の組の確率 = P(a→b) + P(b→a)（pair_matrix）。ワイドは 2 頭とも 3 着以内の確率（wide_matrix）
4. 馬連P の組の確率 = F と 6 分前の馬連の市場の条件付きロジット（mix_probs、重みは fit_mix）
5. 枠の組の確率 = 馬連P の確率を枠ごとに足したもの（frame_of で馬番 → 枠番）
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

LAMBDA_GRID = np.round(np.arange(0.5, 1.21, 0.02), 2)


def shift_to_sum(raw: np.ndarray, k: int) -> np.ndarray:
    """2 値のモデルの生のスコア（log オッズ）に同じ値を足して、レース内の確率の合計を k にそろえる（二分法）。"""
    lo, hi = -20.0, 20.0
    for _ in range(40):
        m = (lo + hi) / 2
        if (1 / (1 + np.exp(-(raw + m)))).sum() > k:
            hi = m
        else:
            lo = m
    return 1 / (1 + np.exp(-(raw + lo)))


def tensor(pv: np.ndarray, l2: float, l3: float) -> np.ndarray:
    """T[a, b, c] = P(a が 1 着、b が 2 着、c が 3 着)。pv は合計 1 の勝率。"""
    n = len(pv)
    w2, w3 = pv ** l2, pv ** l3
    q2 = w2[None, :] / (w2.sum() - w2)[:, None]
    np.fill_diagonal(q2, 0)
    den3 = w3.sum() - w3[:, None] - w3[None, :]
    T = pv[:, None, None] * q2[:, :, None] * w3[None, None, :] / np.where(den3 > 0, den3, np.inf)[:, :, None]
    idx = np.arange(n)
    T[idx, :, idx] = 0
    T[:, idx, idx] = 0
    T[idx, idx, :] = 0
    return T


def rake_tensor(T: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, iters: int = 12) -> np.ndarray:
    """T を、1 着・2 着・3 着の確率が (p1, p2 − p1, p3 − p2) になるように比例で直す（反復比例当てはめ）。"""
    margins = []
    for m in (p1, p2 - p1, p3 - p2):
        m = np.clip(m, 1e-6, None)
        margins.append(m / m.sum())
    T = T.copy()
    for _ in range(iters):
        T *= (margins[0] / np.clip(T.sum(axis=(1, 2)), 1e-15, None))[:, None, None]
        T *= (margins[1] / np.clip(T.sum(axis=(0, 2)), 1e-15, None))[None, :, None]
        T *= (margins[2] / np.clip(T.sum(axis=(0, 1)), 1e-15, None))[None, None, :]
    return T


def pair_matrix(T: np.ndarray) -> np.ndarray:
    """Q[i, j] = 馬連の組 {i, j} の確率（対称）。"""
    P2 = T.sum(axis=2)
    return P2 + P2.T


def wide_matrix(T: np.ndarray) -> np.ndarray:
    """W[i, j] = i と j がどちらも 3 着以内の確率（対称）。"""
    M = T.sum(axis=2) + T.sum(axis=1) + T.sum(axis=0)
    return M + M.T


def f_pairs(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, lam: tuple[float, float]) -> np.ndarray:
    """F の馬連の組の確率（上三角 i < j の順、np.triu_indices と同じ並び）。"""
    pv = np.clip(p1, 1e-9, None)
    pv = pv / pv.sum()
    Q = pair_matrix(rake_tensor(tensor(pv, *lam), pv, p2, p3))
    ii, jj = np.triu_indices(len(pv), 1)
    return Q[ii, jj]


def mix_probs(q_f: np.ndarray, q_mkt: np.ndarray, w: tuple[float, float]) -> np.ndarray:
    """馬連P の組の確率 = softmax(w0 · log F + w1 · log 市場)（レースの全組の中で合計 1）。"""
    s = w[0] * np.log(np.clip(q_f, 1e-12, None)) + w[1] * np.log(np.clip(q_mkt, 1e-12, None))
    e = np.exp(s - s.max())
    return e / e.sum()


def fit_mix(races: list[tuple[np.ndarray, np.ndarray, int]]) -> tuple[float, float]:
    """条件付きロジットの重みを最尤で決める。races = [(F の組の確率, 市場の組の確率, 当たった組の位置), ...]。"""
    X = [np.c_[np.log(np.clip(f, 1e-12, None)), np.log(np.clip(m, 1e-12, None))] for f, m, _ in races]
    hit = [h for _, _, h in races]

    def nll(w: np.ndarray) -> tuple[float, np.ndarray]:
        total, grad = 0.0, np.zeros(2)
        for x, h in zip(X, hit):
            s = x @ w
            mx = s.max()
            e = np.exp(s - mx)
            z = e.sum()
            total -= s[h] - mx - np.log(z)
            grad -= x[h] - (e / z) @ x
        return total, grad

    r = minimize(nll, np.array([0.8, 0.2]), jac=True, method="L-BFGS-B")
    return float(r.x[0]), float(r.x[1])


def fit_lambda(races: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, float]:
    """2 着・3 着の式の λ を最尤で決める。races = [(勝率, 着順), ...]（1〜3 着が 1 頭ずつ決まっているレースだけ渡す）。"""
    best = []
    for place in (2, 3):
        ll = np.zeros(len(LAMBDA_GRID))
        for pv, r in races:
            pv = np.clip(pv, 1e-9, None)
            ahead = np.isin(r, list(range(1, place)))
            tgt = r == place
            for i, lam in enumerate(LAMBDA_GRID):
                w = pv ** lam
                ll[i] += np.log(w[tgt].sum() / w[~ahead].sum())
        best.append(float(LAMBDA_GRID[ll.argmax()]))
    return best[0], best[1]


def frame_of(umaban: np.ndarray, n_reg: np.ndarray | int) -> np.ndarray:
    """馬番 → 枠番（登録頭数による JRA の決まり。8 頭以下は馬番 = 枠番）。"""
    u = np.asarray(umaban, int)
    n = np.broadcast_to(np.asarray(n_reg, int), u.shape)
    single = np.clip(16 - n, 0, 8)
    f = np.where(u <= single, u, single + np.ceil((u - single) / 2)).astype(int)
    f = np.where(n <= 8, u, f)
    f17 = np.where(u <= 14, np.ceil(u / 2), 8).astype(int)
    f18 = np.where(u <= 12, np.ceil(u / 2), np.where(u <= 15, 7, 8)).astype(int)
    return np.where(n == 17, f17, np.where(n == 18, f18, f))
