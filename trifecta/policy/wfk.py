"""賭け金（WFK）: WFN が選んだ馬を、今の余裕に合わせて買う。

1 レースの賭け金 = 余裕 × λ × ケリーの比 × 配分の係数（unit 円単位に四捨五入）。
- 余裕 = 開始時からの累計赤字の上限 + 精算済みの損益 − 結果待ち。
- ケリーの比は、目減りを見込んだオッズ O_adj = O·exp(δ) で (p·O_adj − 1)/(O_adj − 1)、0 未満は 0。
  δ（DriftStake）は 10 分前から確定までのオッズの下がり方の見込み。
- 配分の係数 = min(1, pace × その日の残りの枠 / (その日の残りのレースの数 × mu_adj × λ × 余裕))。
  午前に枠を使い切らないため。
- 1 レースの上限・その日の残りの枠・余裕を超える分は、比を保って縮める（unit 円単位に切り捨て）。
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
        """δ = beta0 + ((x − mu)/sd)·beta[1:] + trend、x = (clip(edge), log O, clip(edge)·log O, (log O)²)、edge = log p − log p_O。"""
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
    """目減りを見込んだオッズでのケリーの比（0 未満は 0）。"""
    p, p_o, o = (np.asarray(x, float) for x in (p, p_o, odds))
    oa = np.maximum(o * np.exp(spec.drift.delta(p, p_o, o)), 1.0 + 1e-9)
    return np.maximum((p * oa - 1.0) / (oa - 1.0), 0.0)


def race_stakes(spec: WFKSpec, p, p_o, odds, *, room: float, spent_today: float, n_remaining: int) -> np.ndarray:
    """1 レースの馬ごとの賭け金（円）。room = 累計赤字の上限 + 精算済みの損益 − 結果待ち。n_remaining はこのレースを含む。"""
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
    """その開催日の出走表（0B15 の最新の記録）の race_key → 発走時刻。中止などで発走時刻のないレースは入らない。"""
    from trifecta.live import parse as P

    files = sorted(Path(card_dir).glob(f"{day}_*.txt"))
    if not files:
        return {}
    frame = P.parse_schedule(files[-1], datetime.now(), layouts)
    return dict(frame.select("race_key", "post_at").iter_rows())


def remaining(schedule: dict[str, object], race_key: str) -> int:
    """このレースを含む、その日のこのレースの発走以後のレースの数。出走表にないレースは 0。"""
    if race_key not in schedule:
        return 0
    post = schedule[race_key]
    return sum(1 for k, t in schedule.items() if (t, k) >= (post, race_key))
