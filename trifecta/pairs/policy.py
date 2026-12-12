"""馬連P・枠連振替・枠連P の買い目（レース 1 つ分。過去の検証と当日で同じ関数を使う）。

- 馬連P: 組の確率（engine.mix_probs）× 6 分前の馬連オッズ が ev_ge 以上、かつオッズ cap 倍まで
- 枠連振替: 馬連P の買い目のうち、枠の組の確率 × 6 分前の枠連オッズ ≥ 組の確率 × 6 分前の馬連オッズ なら枠連で買う。
  同じ枠の組になる買い目が 2 つ以上あれば 1 点にまとめる。枠連の無いレース（登録 8 頭以下）・オッズの欠けた組は馬連のまま
- 枠連P: 枠の組の確率 × 6 分前の枠連オッズ が ev_ge 以上、かつ cap 倍まで。枠連振替と同じ組には dup = True の印
  （買うときは 1 点にまとめる。枠連P だけの成績を見るときは印の行も数える）
数値は configs/pairs.yaml の policy。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import engine


@dataclass(frozen=True)
class Policy:
    lam: tuple[float, float]
    mix_w: tuple[float, float]
    umaren_ev: float
    umaren_cap: float
    waku_ev: float
    waku_cap: float
    waku_min_reg: int

    @staticmethod
    def from_cfg(cfg: dict, fitted: dict) -> Policy:
        p = cfg["policy"]
        return Policy(tuple(fitted["lambda"]), tuple(fitted["mix_w"]), float(p["umaren_ev_ge"]), float(p["umaren_cap"]),
                      float(p["waku_ev_ge"]), float(p["waku_cap"]), int(p["waku_min_reg"]))


def race_probs(umaban: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, qn_odds: np.ndarray,
               pol: Policy) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """全組の (小さい方の馬番, 大きい方の馬番, F の確率, 馬連P の確率)。qn_odds は上三角の順の 6 分前の馬連オッズ。
    馬連オッズが 1 組でも欠けるレースは作らない（None）。"""
    if len(umaban) < 3 or not (np.isfinite(qn_odds).all() and (qn_odds > 0).all()):
        return None
    if not (np.isfinite(p1).all() and np.isfinite(p2).all() and np.isfinite(p3).all()):
        return None
    ii, jj = np.triu_indices(len(umaban), 1)
    qf = engine.f_pairs(p1, p2, p3, pol.lam)
    mk = (1 / qn_odds) / (1 / qn_odds).sum()
    return umaban[ii], umaban[jj], qf, engine.mix_probs(qf, mk, pol.mix_w)


def frame_probs(a: np.ndarray, b: np.ndarray, q: np.ndarray, n_reg: int) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    """各組の枠 (fa ≤ fb) と、枠の組の確率（馬連P の確率を枠ごとに足したもの）。"""
    fa_, fb_ = engine.frame_of(a, n_reg), engine.frame_of(b, n_reg)
    fa, fb = np.minimum(fa_, fb_), np.maximum(fa_, fb_)
    return fa, fb, pd.Series(q).groupby([fa, fb]).sum()


def select(umaban: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, qn_odds: np.ndarray,
           waku_odds: dict[tuple[int, int], float], n_reg: int, pol: Policy) -> list[dict]:
    """1 レースの買い目。1 行 = 1 点: strategy（umaren_p = 馬連P と枠連振替 / waku_p = 枠連P）・bet（馬連 / 枠連）・
    combo（「03-05」）・prob・odds（6 分前）・ev・orig（枠連振替の元の馬連の組）・dup（枠連P のうち枠連振替と同じ組）。"""
    r = race_probs(umaban, p1, p2, p3, qn_odds, pol)
    if r is None:
        return []
    a, b, _, q = r
    ev = q * qn_odds
    sel = np.flatnonzero((ev >= pol.umaren_ev) & (qn_odds <= pol.umaren_cap))
    use_waku = n_reg >= pol.waku_min_reg and bool(waku_odds)
    fa, fb, pf = frame_probs(a, b, q, n_reg) if use_waku else (None, None, None)
    out: list[dict] = []
    used: dict[str, int] = {}
    for k in sel:
        pair = f"{int(a[k]):02d}-{int(b[k]):02d}"
        if use_waku:
            key = (int(fa[k]), int(fb[k]))
            wq, wo = float(pf[key]), waku_odds.get(key, np.nan)
            if np.isfinite(wo) and wo > 0 and wq * wo >= q[k] * qn_odds[k]:
                combo = f"{key[0]:02d}-{key[1]:02d}"
                if combo in used:
                    out[used[combo]]["orig"] += f" / {pair}"
                    continue
                used[combo] = len(out)
                out.append({"strategy": "umaren_p", "bet": "枠連", "combo": combo, "prob": wq, "odds": wo, "ev": wq * wo, "orig": pair})
                continue
        out.append({"strategy": "umaren_p", "bet": "馬連", "combo": pair, "prob": float(q[k]), "odds": float(qn_odds[k]),
                    "ev": float(ev[k]), "orig": pair})
    if use_waku:
        for (x, y), wq in pf.items():
            wo = waku_odds.get((int(x), int(y)), np.nan)
            combo = f"{int(x):02d}-{int(y):02d}"
            if not (np.isfinite(wo) and 0 < wo <= pol.waku_cap and wq * wo >= pol.waku_ev):
                continue
            out.append({"strategy": "waku_p", "bet": "枠連", "combo": combo, "prob": float(wq), "odds": float(wo),
                        "ev": float(wq * wo), "orig": "", "dup": combo in used})
    for o in out:
        o.setdefault("dup", False)
    return out
