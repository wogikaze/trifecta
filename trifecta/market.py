"""オッズからレース内の勝率（市場確率）を算出するユーティリティ。データソースに依存しない汎用実装。

入力は 1 行 1 頭の縦持ち DataFrame（既定列名は ``race_id``、``odds``。引数で変更可能）。
オッズが欠損または 0 以下の馬（取消、除外など）は確率 NaN とし、残りの馬で合計 1 に正規化する。

    implied_probs(df, method="proportional" | "power" | "shin" | "goto",
                  race="race_id", odds="odds") -> pd.Series   # df と同じ index
    overround(df, race="race_id", odds="odds") -> pd.Series   # レースごとの Σ(1 / odds)

変換手法（q_i = 1 / o_i、S = Σq_i）:

- proportional: p_i = q_i / S による比例正規化。
- power: p_i = q_i^k とし、Σp = 1 となる指数 k をレースごとに二分法で解く。
- shin: Shin (1992/1993) のインサイダー取引モデル。
  p_i = (sqrt(z^2 + 4(1 - z) q_i^2 / S) - z) / (2(1 - z)) とし、Σp = 1 となる z ∈ [0, 1) を解く。
  PyPI の ``shin`` は Python 3.14 でビルドできないため自前実装としている。
- goto: goto_conversion (Goto 2024, MIT) の変換式を移植。
  se_i = sqrt(1 - q_i) として p_i = q_i - se_i * (S - 1) / Σse を求める。
  負の確率が生じるレースまたは S <= 1 のレースでは proportional にフォールバックする
  （PyPI 版の ``multiplicativeIfImprudentOdds=True`` と同等）。
  PyPI の ``goto-conversion`` 4.x には画像・テキスト処理など無関係なコードが含まれるため、計算式のみ移植している。

これらはいずれも固定オッズ市場向けの補正手法であり、パリミュチュエル方式の JRA で有効かは時系列分割で検証したうえで使用する。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

METHODS = ("proportional", "power", "shin", "goto")
_BISECT_ITERS = 100  # 二分法の反復回数（区間幅は 2^-100 倍になる）


def _groups(df: pd.DataFrame, race: str, odds: str):
    """有効な行のマスク、グループ番号、q=1/odds、グループ和の関数を返す。"""
    o = pd.to_numeric(df[odds], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(o) & (o > 0)
    g, _ = pd.factorize(df[race].to_numpy()[valid])
    q = 1.0 / o[valid]
    n_groups = int(g.max()) + 1 if len(g) else 0

    def gsum(x):
        return np.bincount(g, weights=x, minlength=n_groups)

    return valid, g, q, gsum


def _bisect(f, lo, hi):
    """f(x) はグループごとの配列を返す単調減少関数。f(x)=0 をグループごとに解く。"""
    for _ in range(_BISECT_ITERS):
        mid = (lo + hi) / 2
        pos = f(mid) > 0
        lo = np.where(pos, mid, lo)
        hi = np.where(pos, hi, mid)
    return (lo + hi) / 2


def _power(q, g, gsum):
    # Σ q^k は k について単調減少（q<1）。q≥1（元返し 1.0 倍以下）があっても上限で止まる。
    n = len(gsum(np.zeros_like(q)))
    k = _bisect(lambda k: gsum(q ** k[g]) - 1.0, np.full(n, 1e-6), np.full(n, 100.0))
    return q ** k[g]


def _shin(q, g, gsum):
    S = gsum(q)

    def p_of(z):
        zg = z[g]
        return (np.sqrt(zg**2 + 4 * (1 - zg) * q**2 / S[g]) - zg) / (2 * (1 - zg))

    z = _bisect(lambda z: gsum(p_of(z)) - 1.0, np.zeros(len(S)), np.full(len(S), 1 - 1e-12))
    z = np.where(S > 1, z, 0.0)  # 控除がないレースは z=0（後段の正規化で proportional と同じ）
    return p_of(z)


def _goto(q, g, gsum):
    S = gsum(q)
    se = np.sqrt(np.clip(1 - q, 0, None))
    p = q - se * ((S - 1) / gsum(se))[g]
    bad = (gsum((p <= 0).astype(float)) > 0) | (S <= 1)
    return np.where(bad[g], q, p)  # 異常値が出たレースは q をそのまま残し、後段の正規化で proportional と同値にする


def implied_probs(
    df: pd.DataFrame, method: str = "proportional", race: str = "race_id", odds: str = "odds"
) -> pd.Series:
    """オッズからレース内の市場確率を算出する。オッズが無効な行は NaN とする。"""
    if method not in METHODS:
        raise ValueError(f"method は {METHODS} のいずれか: {method!r}")
    valid, g, q, gsum = _groups(df, race, odds)
    p = {"proportional": lambda: q, "power": lambda: _power(q, g, gsum),
         "shin": lambda: _shin(q, g, gsum), "goto": lambda: _goto(q, g, gsum)}[method]()
    p = p / gsum(p)[g]  # 数値誤差と 1 頭立て・フォールバックをまとめて正規化
    out = np.full(len(df), np.nan)
    out[valid] = p
    return pd.Series(out, index=df.index, name=f"p_{method}")


def overround(df: pd.DataFrame, race: str = "race_id", odds: str = "odds") -> pd.Series:
    """レースごとの Σ1/odds（JRA 単勝なら控除率 20% で約 1.25）。"""
    o = pd.to_numeric(df[odds], errors="coerce")
    q = (1.0 / o.where(o > 0)).rename("overround")
    return q.groupby(df[race]).sum(min_count=1)
