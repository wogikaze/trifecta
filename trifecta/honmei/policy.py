"""単勝本命モデルの買い目と金額。当日（live.py）とバックテスト（backtest.py）で同じ関数を使う。

買い目（1 レースの全頭について）:
    p     = softmax(f + log p_m5)              p_m5 = 6 分前の単勝オッズの市場確率（1/O を合計 1 に）
    見込み = p ÷ p_m5 × shrink                  確定までにオッズが下がる分の目安として 0.8 を掛ける
    買う  = odds_lo ≤ O_m5 < odds_hi かつ 見込み ≥ ev_ge

金額（1 点）:
    ケリー比 = max(見込み − 1, 0) ÷ (O_m5 − 1)
    基準額   = stake_frac × max(元の資金, 今の資金)      今の資金 = 元の資金 + 精算済み損益 − 未確定の投票額
    1 点     = max(基準額 × ケリー比 を unit 円に四捨五入, unit)
    上限     = 1 レース race_yen（超えたら比率を保って縮め、それでも超えたらケリー比の小さい点から外す）、
               その日の残り（day_yen − 使った額）・今の資金（いずれもケリー比の大きい点から入るだけ）
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import race_softmax

POLICY_ID = "HONMEI"


@dataclass(frozen=True)
class Policy:
    odds_lo: float
    odds_hi: float
    shrink: float
    ev_ge: float

    @classmethod
    def from_cfg(cls, cfg: dict) -> "Policy":
        p = cfg["policy"]
        return cls(float(p["odds_lo"]), float(p["odds_hi"]), float(p["shrink"]), float(p["ev_ge"]))


def market_prob(odds: np.ndarray) -> np.ndarray:
    inv = 1 / np.asarray(odds, float)
    return inv / inv.sum()


def select(f: np.ndarray, odds_m5: np.ndarray, pol: Policy) -> dict[str, np.ndarray]:
    """1 レース分（全頭、同じ並び）。戻り値: p_m5・p・ev（見込み）・sel（買う馬）。"""
    o = np.asarray(odds_m5, float)
    if not (np.isfinite(o).all() and (o >= 1).all()):
        raise ValueError("6 分前のオッズがそろっていません")
    p_m5 = market_prob(o)
    p = race_softmax(np.asarray(f, float) + np.log(p_m5), np.array([0]))
    ev = p / p_m5 * pol.shrink
    return {"p_m5": p_m5, "p": p, "ev": ev, "sel": (o >= pol.odds_lo) & (o < pol.odds_hi) & (ev >= pol.ev_ge)}


@dataclass(frozen=True)
class Stake:
    """金額の決まりと投票の上限（configs の policy・limits）。vote モジュールからも使う。"""
    stake_frac: float
    unit: float
    race_limit: float
    day_limit: float
    start_loss_limit: float
    policy_id: str = POLICY_ID

    @classmethod
    def from_cfg(cls, cfg: dict) -> "Stake":
        p, lim = cfg["policy"], cfg["limits"]
        return cls(float(p["stake_frac"]), float(p["unit_yen"]), float(lim["race_yen"]), float(lim["day_yen"]),
                   float(lim["start_loss_yen"]))

    def race_stakes(self, ev, odds, *, room: float, spent_today: float) -> np.ndarray:
        """1 レースの買い目の金額（円）。room = 元の資金 + 精算済み損益 − 未確定の投票額（= 今の資金）。"""
        ev, o = np.asarray(ev, float), np.asarray(odds, float)
        if not (np.isfinite(ev).all() and np.isfinite(o).all()) or (o <= 1).any():
            raise ValueError("見込みまたはオッズを確認できません")
        k = np.maximum(ev - 1, 0) / (o - 1)
        scale = self.stake_frac * max(self.start_loss_limit, float(room))
        yen = np.where(k > 0, np.maximum(np.round(scale * k / self.unit) * self.unit, self.unit), 0.0)
        if yen.sum() > self.race_limit:
            yen = np.where(yen > 0, np.maximum(np.floor(yen * self.race_limit / yen.sum() / self.unit) * self.unit, self.unit), 0.0)
            for i in np.argsort(k):
                if yen.sum() <= self.race_limit:
                    break
                yen[i] = 0.0
        left = min(self.day_limit - spent_today, float(room))
        if yen.sum() > left:
            keep = np.zeros_like(yen)
            for i in np.argsort(-k):
                if yen[i] <= left - keep.sum():
                    keep[i] = yen[i]
            yen = keep
        return yen
