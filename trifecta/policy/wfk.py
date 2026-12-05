"""賭け金計算モジュール（WFK）。WFN で選定された馬に対し、現在の資金余力に応じて購入額を決定する。

1 レースの賭け金 = 資金余力 × λ × オッズ下落補正後ケリー比率 × ペーシング係数（unit 円単位に四捨五入）。
- 資金余力 = 開始時点からの累計赤字上限 + 精算済み損益 - 未確定の投票額。
- ケリー比率はオッズ下落を見込んだ補正オッズ O_adj = O * exp(δ) で (p * O_adj - 1) / (O_adj - 1) を計算し、負値は 0 とする。
  δ（DriftStake）は発走 10 分前から確定までのオッズ下落予測値。
- ペーシング係数 = min(1, pace * 当日残枠 / (当日の残レース数 * mu_adj * λ * 資金余力))。
  午前中のレースで日次上限を使い切らないように配分する役割を持つ。
- 1 レース上限、当日残枠、資金余力のいずれかを超える場合は、各馬の比率を保ったまま縮小する（unit 円単位切り捨て）。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class DriftStake:
    mu: tuple[float, ...]
    sd: tuple[float, ...]
    beta: tuple[float, ...]
    edge_clip: tuple[float, float]
    trend: float

    @classmethod
    def from_dict(cls, d: dict) -> "DriftStake":
        assert len(d["mu"]) == len(d["sd"]) == 4 and len(d["beta"]) == 5, d
        return cls(mu=tuple(map(float, d["mu"])), sd=tuple(map(float, d["sd"])), beta=tuple(map(float, d["beta"])),
                   edge_clip=(float(d["edge_clip"][0]), float(d["edge_clip"][1])), trend=float(d["trend"]))

    def delta(self, p: np.ndarray, p_o: np.ndarray, odds: np.ndarray) -> np.ndarray:
        """オッズ下落予測値 δ = beta0 + ((x - mu) / sd) * beta[1:] + trend を算出する。x = (clip(edge), log O, clip(edge) * log O, (log O)^2)、edge = log p - log p_O。"""
        e = np.clip(np.log(np.asarray(p, float)) - np.log(np.asarray(p_o, float)), *self.edge_clip)
        lo = np.log(np.asarray(odds, float))
        x = np.column_stack([e, lo, e * lo, lo ** 2])
        b = np.asarray(self.beta)
        return b[0] + ((x - np.asarray(self.mu)) / np.asarray(self.sd)) @ b[1:] + self.trend


@dataclass(frozen=True)
class WFKSpec:
    lam: float
    unit: float
    pace: float
    mu_adj: float
    drift: DriftStake
    race_limit: float
    day_limit: float
    start_loss_limit: float

    @classmethod
    def from_cfg(cls, cfg: dict) -> "WFKSpec":
        w, lim = cfg["policy"]["wfk"], cfg["limits"]
        return cls(lam=float(w["lambda"]), unit=float(w["unit_yen"]), pace=float(w["pace"]), mu_adj=float(w["mu_adj"]),
                   drift=DriftStake.from_dict(w["drift"]), race_limit=float(lim["race_yen"]),
                   day_limit=float(lim["day_yen"]), start_loss_limit=float(lim["start_loss_yen"]))


def kelly_adj(spec: WFKSpec, p, p_o, odds) -> np.ndarray:
    """オッズ下落補正後オッズに基づくケリー比率を算出する（負値は 0 に切り上げ）。"""
    p, p_o, o = (np.asarray(x, float) for x in (p, p_o, odds))
    oa = np.maximum(o * np.exp(spec.drift.delta(p, p_o, o)), 1.0 + 1e-9)
    return np.maximum((p * oa - 1.0) / (oa - 1.0), 0.0)


def race_stakes(spec: WFKSpec, p, p_o, odds, *, room: float, spent_today: float, n_remaining: int) -> np.ndarray:
    """1 レースの各候補馬に対する賭け金（円）を算出する。room = 累計赤字上限 + 精算済み損益 - 未確定の投票額。n_remaining には当該レースを含む。"""
    p, p_o, o = (np.asarray(x, float) for x in (p, p_o, odds))
    if not (np.isfinite(p).all() and np.isfinite(p_o).all() and np.isfinite(o).all()) or (p_o <= 0).any() or (o <= 1).any():
        raise ValueError("確率またはオッズを確認できません")
    if n_remaining < 1:
        raise ValueError("残りのレースの数を確認できません")
    base = max(float(room), 0.0)
    f = kelly_adj(spec, p, p_o, o)
    left = max(spec.day_limit - spent_today, 0.0)
    fac = 1.0
    expected = n_remaining * spec.mu_adj * spec.lam * base
    if expected > 0:
        fac = min(1.0, spec.pace * left / expected)
    stakes = np.floor(spec.lam * f * base * fac / spec.unit + 0.5) * spec.unit
    for cap in (spec.race_limit, left, base):
        total = stakes.sum()
        if total > cap:
            stakes = np.floor(stakes * (cap / total) / spec.unit) * spec.unit
    return stakes


def day_schedule(card_dir: Path, day: str, layouts: dict) -> dict[str, object]:
    """当日の最新出走表（0B15）から race_key -> 発走時刻の対応表を作成する。中止などで発走時刻がないレースは含めない。"""
    from trifecta.live import parse as P

    files = sorted(Path(card_dir).glob(f"{day}_*.txt"))
    if not files:
        return {}
    frame = P.parse_schedule(files[-1], datetime.now(), layouts)
    return dict(frame.select("race_key", "post_at").iter_rows())


def remaining(schedule: dict[str, object], race_key: str) -> int:
    """当該レースを含む当日残レース数を返す。出走表に存在しないレースは 0 を返す。"""
    if race_key not in schedule:
        return 0
    post = schedule[race_key]
    return sum(1 for k, t in schedule.items() if (t, k) >= (post, race_key))
