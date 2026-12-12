"""F4 + IPF 追加（hv + F の 4 項）の長期推移（2021〜2025・2026）の検証とグラフ生成。

使い方:
    uv run --extra ml python experiments/2026-12-12_f4-ipf-add/run.py

出力:
    results.json         全期間の logloss・ROI・日次資金推移・月次集計・ペア差 CI
    chart_2021_2025.svg  2021〜2025 長期資金推移 & 累積 ROI（F4 現行 vs F4 + IPF 追加）
    chart_2026.svg       2026 年（1/4〜11/8）資金推移 & 月次 ROI（F4 現行 vs F4 + IPF 追加）
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import yaml

HERE = Path(__file__).resolve().parent


def _resolve_root() -> Path:
    cand = HERE.parents[1]
    if (cand / "data/processed/jra-van/derived").exists():
        return cand
    return Path("/home/wogikaze/keiba-ai")


ROOT = _resolve_root()
DATA_DIR = ROOT / "data" / "processed" / "jra-van"
sys.path.insert(0, str(ROOT / "src"))

ab_cfg = yaml.safe_load((ROOT / "experiments/2026-11-16_r4-ab-residual-quinella/config.yaml").read_text(encoding="utf-8"))
_sp = importlib.util.spec_from_file_location("r4g_bet", ROOT / ab_cfg["bet"]["r4g_bet"])
RG = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(RG)
RG.BC["models"] = ab_cfg["bet"]["models"]

B, RC = RG.B, RG.RC
from keiba_ai import evaluate as ev  # noqa: E402
from keiba_ai import market_offset as mof  # noqa: E402
from keiba_ai import place_model as pm  # noqa: E402
from keiba_ai.betting import data as bd  # noqa: E402
from keiba_ai.betting import policy as P  # noqa: E402

SEED = 42
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)


# --- IPF (exact match to trifecta PR #15 engine.py) ---

def tensor(pv: np.ndarray, l2: float, l3: float) -> np.ndarray:
    n = len(pv)
    w2, w3 = pv ** l2, pv ** l3
    q2 = w2[None, :] / (w2.sum() - w2)[:, None]
    np.fill_diagonal(q2, 0.0)
    den3 = w3.sum() - w3[:, None] - w3[None, :]
    T = pv[:, None, None] * q2[:, :, None] * w3[None, None, :] / np.where(den3 > 0, den3, np.inf)[:, :, None]
    idx = np.arange(n)
    T[idx, :, idx] = 0.0
    T[:, idx, idx] = 0.0
    T[idx, idx, :] = 0.0
    return T


def rake_tensor(T: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, iters: int = 12) -> np.ndarray:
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


def f_pairs(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, g2: float, g3: float) -> np.ndarray:
    pv = np.clip(p1, 1e-9, None)
    pv = pv / pv.sum()
    T = rake_tensor(tensor(pv, g2, g3), pv, p2, p3, iters=12)
    P2 = T.sum(axis=2)
    Q = P2 + P2.T
    ii, jj = np.triu_indices(len(pv), 1)
    q = Q[ii, jj]
    return q / q.sum()


def add_qfin(fr: dict, rkeys: np.ndarray) -> None:
    keys = set(rkeys[np.unique(fr["race_idx"])])
    tab = B.by_race(bd.final_exotic("quinella", race_keys=keys).filter(pl.col("status") == "ok"), "odds")
    ri = fr["race_idx"]
    rb = np.r_[0, np.flatnonzero(np.diff(ri)) + 1, len(ri)]
    q = np.full(len(ri), np.nan)
    for a, e in zip(rb[:-1], rb[1:]):
        if not fr["complete"][a]:
            continue
        of = B.lookup(tab, rkeys[ri[a]], fr["code"][a:e])
        if np.all(np.isfinite(of) & (of > 0)):
            inv = 1.0 / of
            q[a:e] = inv / inv.sum()
    fr["p_qfin"] = q
    fr["fin_ok"] = np.isfinite(q)


def attach_ipf(fr: dict, rkeys: np.ndarray, py_map: dict, tk_map: dict, g2: float, g3: float, label: str) -> None:
    ri = fr["race_idx"]
    codes = fr["code"]
    rb = np.r_[0, np.flatnonzero(np.diff(ri)) + 1, len(ri)]
    pF = np.full(len(ri), np.nan)
    n_ok = 0
    for a, e in zip(rb[:-1], rb[1:]):
        rk = rkeys[ri[a]]
        tinfo = tk_map.get(rk)
        pinfo = py_map.get(rk)
        if tinfo is None or pinfo is None:
            continue
        um_t, p2, p3 = tinfo
        um_p, p1 = pinfo
        if not np.array_equal(um_t, um_p) or len(um_p) < 3 or not np.isfinite(p1).all():
            continue
        qf = f_pairs(p1, p2, p3, g2, g3)
        ii, jj = np.triu_indices(len(um_p), 1)
        code_map = {int(um_p[i]) * 100 + int(um_p[j]): float(v) for i, j, v in zip(ii, jj, qf)}
        vals = np.array([code_map.get(int(c), np.nan) for c in codes[a:e]], dtype=float)
        if np.isfinite(vals).all():
            pF[a:e] = vals
            n_ok += 1
    fr["p_F"] = pF
    fr["lq_F"] = np.log(np.clip(np.where(np.isfinite(pF), pF, 1e-12), 1e-12, None))
    log(f"  [{label}] IPF matched {n_ok:,}/{len(rb) - 1:,} races ({np.isfinite(pF).mean() * 100:.2f}%)")


def predict_place_2026(d26: pd.DataFrame) -> dict:
    """Predict p_top2 and p_top3 for 2026 holdout using frozen model_place_stage{2,3}_seed42.txt + r4ai_cache/frame_holdout.parquet."""
    log("predicting p_top2 / p_top3 for 2026 holdout...")
    pinfo = json.loads((DATA_DIR / "derived/preds_place_model.json").read_text(encoding="utf-8"))
    b2 = lgb.Booster(model_file=str(DATA_DIR / "derived/model_place_stage2_seed42.txt"))
    b3 = lgb.Booster(model_file=str(DATA_DIR / "derived/model_place_stage3_seed42.txt"))
    feats = b2.feature_name()
    assert feats == b3.feature_name()

    need = list(dict.fromkeys(["race_key", "umaban", "date", "split", "p_mkt"] + feats))
    fh = pl.scan_parquet(DATA_DIR / "derived/r4ai_cache/frame_holdout.parquet").filter(
        pl.col("split") == "holdout"
    ).select(need).collect().to_pandas()
    fh["umaban"] = fh["umaban"].astype(int)
    fh = fh.merge(d26[["race_key", "umaban", "p_y"]], on=["race_key", "umaban"], how="inner", validate="1:1")
    fh = fh.sort_values(["date", "race_key", "umaban"], kind="stable").reset_index(drop=True)

    gid, n = mof.group_ids(fh["race_key"].to_numpy())
    pad = pm.Padded.from_gid(gid, n)
    logp_mkt = np.log(np.clip(fh["p_mkt"].to_numpy(float), ev.EPS, None))
    p_win = fh["p_y"].to_numpy(float)
    p_win = np.where(np.isfinite(p_win) & (p_win > 0), p_win, fh["p_mkt"].to_numpy(float))
    p_win = p_win / np.bincount(gid, weights=p_win, minlength=n)[gid]
    logp_win = np.log(np.clip(p_win, ev.EPS, None))

    scores = {}
    for k, bst in ((2, b2), (3, b3)):
        g_off = float(pinfo["gamma_offset_train"][str(k)])
        cmb = pinfo["combine_valid"][str(k)]
        s_mkt = g_off * logp_mkt + bst.predict(fh[feats], raw_score=True)
        scores[k] = float(cmb["a_stage"]) * s_mkt + float(cmb["b_logp_win"]) * logp_win

    s2 = pm.normalize(pad, scores[2])
    s3 = pm.normalize(pad, scores[3])
    p_top2, p_top3 = pm.top_probs(pad, p_win, s2, s3)
    fh["p_top2"] = p_top2
    fh["p_top3"] = p_top3
    log(f"  predicted 2026 place probs: {len(fh):,} rows, {fh['race_key'].nunique():,} races")
    return {
        rk: (g["umaban"].to_numpy(int), g["p_top2"].to_numpy(float), g["p_top3"].to_numpy(float))
        for rk, g in fh.sort_values(["race_key", "umaban"]).groupby("race_key", sort=False)
    }


def build_2026_rows(d26: pd.DataFrame, g_model: dict, g_mkt: dict, drift_m: dict) -> tuple[dict, dict, np.ndarray]:
    """Build 2026 quinella rows matching R4-AI run.py exactly."""
    x = pl.from_pandas(d26[["race_key", "umaban", "date", "split", "p_mkt", "y", "p_y"]]).rename({"p_y": "p_offset"})
    x = x.with_columns(pl.col("umaban").cast(pl.Int16))
    races = pl.read_parquet(DATA_DIR / "races.parquet", columns=["race_key", "post_at"])
    w10 = B._snap(f"market_odds_{B.cfg['decision']['minutes_before']}", "win_odds", "win_status", "o10")
    df = x.join(races, on="race_key", how="left").join(w10, on=["race_key", "umaban"], how="left")
    snap_n = w10.filter(pl.col("o10").is_not_null()).group_by("race_key").agg(n_snap=pl.len())
    df = df.join(snap_n, on="race_key", how="left").with_columns(n=pl.len().over("race_key"))
    bad = df.filter((pl.col("n_snap") != pl.col("n")) | pl.col("o10").is_null() | pl.col("n_snap").is_null())["race_key"].unique()
    df = df.filter(~pl.col("race_key").is_in(bad.implode())).sort("post_at", "race_key", "umaban")
    df = df.with_columns(
        s2=pl.col("p_offset") / pl.col("p_offset").sum().over("race_key"),
        pl10=pl.lit(None, pl.Float64), pl30=pl.lit(None, pl.Float64),
        p_top2=pl.lit(None, pl.Float64), p_top3=pl.lit(None, pl.Float64),
    )
    pdf = df.to_pandas()
    pdf["date"] = pd.to_datetime(pdf["date"])
    fr, meta, info = RC.build(pdf, g_model, g_mkt, drift_m, "Y/2026")
    fr["p_qmkt"] = np.where(fr["complete"], np.exp(np.nan_to_num(fr["lq_mkt"], nan=-50)), np.nan)
    k = pdf["race_key"].to_numpy()
    rkeys = k[B.race_bounds(k)[:-1]]
    log(f"  2026 rows built: {info}")
    return fr, meta, rkeys


def daily_series_from_bets(fr: dict, idx: np.ndarray, stake: np.ndarray, ret: np.ndarray, dates: np.ndarray,
                           bankroll0: float = 1_000_000.0) -> list[dict]:
    """Compute daily bankroll, cumulative ROI, drawdown, and monthly stats."""
    d_idx = pd.Index(pd.to_datetime(dates))
    b_dates = pd.to_datetime(fr["date"][idx])
    g = pd.DataFrame({"date": b_dates, "stake": stake, "ret": ret, "hit": (fr["pay"][idx] > 0).astype(int)}).groupby("date").agg(
        bets=("stake", "size"), hits=("hit", "sum"), stake=("stake", "sum"), ret=("ret", "sum")
    ).reindex(d_idx, fill_value=0.0)
    B_cur = bankroll0
    peak = bankroll0
    cum_s = cum_r = 0.0
    out = []
    for dt, row in g.iterrows():
        s, r = float(row["stake"]), float(row["ret"])
        B_cur = B_cur - s + r
        peak = max(peak, B_cur)
        dd = (peak - B_cur) / peak if peak > 0 else 0.0
        cum_s += s
        cum_r += r
        out.append({
            "date": dt.strftime("%Y-%m-%d"),
            "bets": int(row["bets"]),
            "hits": int(row["hits"]),
            "stake": round(s, 1),
            "ret": round(r, 1),
            "bankroll": round(B_cur, 1),
            "cum_roi": (cum_r / cum_s) if cum_s > 0 else 1.0,
            "dd": dd,
        })
    return out


def run_continuous_2021_2025(fv: dict, mv: dict, ft: dict, mt: dict, col_2021: str, col_2225: str, prm: dict) -> dict:
    """Run continuous Kelly starting at 1,000,000 yen on 2021-01-01 through 2025-12-28 (2021 uses sel, 2022-25 uses full)."""
    nd_v = len(mv["dates"])
    d_cut = int(np.searchsorted(mv["dates"], np.datetime64("2021-01-01")))
    # 2021 part (starts at 1M)
    i1, s1, r1, p1 = B.run_bets("K", fv, col_2021, prm, mv, d_cut, nd_v)
    b_end_2021 = float(p1[-1])
    # 2022-25 part: scale bankroll0 cleanly by running K with initial bankroll = b_end_2021
    prm_cont = {**prm, "bankroll0": b_end_2021}
    # B.run_bets uses B.G["K"]["bankroll0"], so temporarily override it cleanly
    old_b0 = B.G["K"]["bankroll0_yen"]
    try:
        B.G["K"]["bankroll0_yen"] = b_end_2021
        i2, s2, r2, p2 = B.run_bets("K", ft, col_2225, prm, mt, 0, len(mt["dates"]))
    finally:
        B.G["K"]["bankroll0_yen"] = old_b0

    ser1 = daily_series_from_bets(fv, i1, s1, r1, mv["dates"][d_cut:], bankroll0=1_000_000.0)
    # Combine daily stake/ret for unified cum_roi & peak DD across 2021-2025
    d2 = pd.Index(pd.to_datetime(mt["dates"]))
    g2 = pd.DataFrame({"date": pd.to_datetime(ft["date"][i2]), "stake": s2, "ret": r2, "hit": (ft["pay"][i2] > 0).astype(int)}).groupby("date").agg(
        bets=("stake", "size"), hits=("hit", "sum"), stake=("stake", "sum"), ret=("ret", "sum")
    ).reindex(d2, fill_value=0.0)
    B_cur = ser1[-1]["bankroll"]
    peak = max(x["bankroll"] for x in ser1)
    cum_s = sum(x["stake"] for x in ser1)
    cum_r = sum(x["ret"] for x in ser1)
    ser = list(ser1)
    for dt, row in g2.iterrows():
        s, r = float(row["stake"]), float(row["ret"])
        B_cur = B_cur - s + r
        peak = max(peak, B_cur)
        dd = (peak - B_cur) / peak if peak > 0 else 0.0
        cum_s += s
        cum_r += r
        ser.append({
            "date": dt.strftime("%Y-%m-%d"),
            "bets": int(row["bets"]),
            "hits": int(row["hits"]),
            "stake": round(s, 1),
            "ret": round(r, 1),
            "bankroll": round(B_cur, 1),
            "cum_roi": (cum_r / cum_s) if cum_s > 0 else 1.0,
            "dd": dd,
        })
    # Yearly breakdown from continuous run
    by_yr = {}
    for x in ser:
        y = x["date"][:4]
        by_yr.setdefault(y, [0, 0, 0.0, 0.0])
        by_yr[y][0] += x["bets"]
        by_yr[y][1] += x["hits"]
        by_yr[y][2] += x["stake"]
        by_yr[y][3] += x["ret"]
    return {
        "n_bets": sum(x["bets"] for x in ser),
        "n_hits": sum(x["hits"] for x in ser),
        "stake_yen": round(cum_s, 1),
        "return_yen": round(cum_r, 1),
        "roi": (cum_r / cum_s) if cum_s > 0 else None,
        "final_bankroll": ser[-1]["bankroll"],
        "max_dd": max(x["dd"] for x in ser),
        "by_year": {y: {"bets": v[0], "hits": v[1], "roi": v[3] / v[2] if v[2] else None} for y, v in sorted(by_yr.items())},
        "daily": ser,
    }


def make_svg_2021_2025(orig: dict, ipf: dict, out_path: Path) -> None:
    W, H = 980, 620
    ml, mr = 72, 28
    pw = W - ml - mr
    # Panel 1 (Bankroll log scale): y in [58, 325], Panel 2 (Cum ROI %): y in [378, 568]
    p1_t, p1_b = 58, 325
    p2_t, p2_b = 378, 568

    dates = [x["date"] for x in orig["daily"]]
    n = len(dates)
    xs = [ml + pw * (i / max(n - 1, 1)) for i in range(n)]

    b_orig = [max(x["bankroll"] / 1e4, 1.0) for x in orig["daily"]]  # in 万円
    b_ipf = [max(x["bankroll"] / 1e4, 1.0) for x in ipf["daily"]]
    r_orig = [x["cum_roi"] * 100.0 for x in orig["daily"]]
    r_ipf = [x["cum_roi"] * 100.0 for x in ipf["daily"]]

    lo_b = min(min(b_orig), min(b_ipf), 80.0)
    hi_b = max(max(b_orig), max(b_ipf)) * 1.15
    log_lo, log_hi = np.log10(lo_b), np.log10(hi_b)

    def y1(v):
        return p1_b - (p1_b - p1_t) * ((np.log10(max(v, 1.0)) - log_lo) / (log_hi - log_lo))

    lo_r = min(85.0, min(min(r_orig[10:]), min(r_ipf[10:])) - 5.0)
    hi_r = max(130.0, max(max(r_orig[10:]), max(r_ipf[10:])) + 5.0)

    def y2(v):
        vc = min(max(v, lo_r), hi_r)
        return p2_b - (p2_b - p2_t) * ((vc - lo_r) / (hi_r - lo_r))

    def poly(vals, yfn):
        return " ".join(f"{xs[i]:.1f},{yfn(vals[i]):.1f}" for i in range(n))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#ffffff;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">',
        f'<text x="{ml}" y="26" font-size="16" font-weight="700" fill="#111827">2021–2025 長期推移: F4 現行 vs F4 + IPF 追加（hv + F の 4 項 / 100万円スタート・自己インパクト込）</text>',
        f'<text x="{ml}" y="44" font-size="11.5" fill="#4b5563">2021年は sel (2019–20 学習)、2022–25年は full (2019–21 学習)。同時ケリー λ=0.1, レース上限 3%, drift_lo</text>',
    ]

    # Year boundary grid lines
    yr_starts = {}
    for i, dt in enumerate(dates):
        y = dt[:4]
        if y not in yr_starts:
            yr_starts[y] = i
    for y, i in yr_starts.items():
        x = xs[i]
        lines.append(f'<line x1="{x:.1f}" y1="{p1_t}" x2="{x:.1f}" y2="{p1_b}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        lines.append(f'<line x1="{x:.1f}" y1="{p2_t}" x2="{x:.1f}" y2="{p2_b}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{x + 4:.1f}" y="{p2_b + 16}" font-size="11" fill="#374151">{y}</text>')

    # Panel 1 Y grid (log ticks)
    ticks_b = [t for t in [100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000] if lo_b * 0.9 <= t <= hi_b * 1.05]
    for tv in ticks_b:
        yy = y1(tv)
        st = "#9ca3af" if tv == 100 else "#f3f4f6"
        lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{W - mr}" y2="{yy:.1f}" stroke="{st}"/>')
        lbl = f"{tv:,}万"
        lines.append(f'<text x="{ml - 8}" y="{yy + 4:.1f}" font-size="10.5" text-anchor="end" fill="#4b5563">{lbl}</text>')
    lines.append(f'<rect x="{ml}" y="{p1_t}" width="{pw}" height="{p1_b - p1_t}" fill="none" stroke="#d1d5db"/>')
    lines.append(f'<text x="{ml + 8}" y="{p1_t + 16}" font-size="11.5" font-weight="600" fill="#374151">資金推移（万円・対数軸）</text>')

    # Panel 1 curves
    lines.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2.2" points="{poly(b_orig, y1)}"/>')
    lines.append(f'<polyline fill="none" stroke="#ea580c" stroke-width="2.2" points="{poly(b_ipf, y1)}"/>')

    # Legend in Panel 1
    lx, ly = ml + 12, p1_t + 30
    lines.append(f'<rect x="{lx}" y="{ly}" width="470" height="44" rx="4" fill="#ffffff" fill-opacity="0.92" stroke="#e5e7eb"/>')
    lines.append(f'<line x1="{lx + 10}" y1="{ly + 14}" x2="{lx + 32}" y2="{ly + 14}" stroke="#2563eb" stroke-width="2.5"/>')
    lines.append(f'<text x="{lx + 38}" y="{ly + 18}" font-size="11.5" fill="#111827">F4 現行 (mix3): 最終 {orig["final_bankroll"]/1e4:,.0f}万円 / ROI {orig["roi"]*100:.1f}% / MaxDD {orig["max_dd"]*100:.1f}%</text>')
    lines.append(f'<line x1="{lx + 10}" y1="{ly + 32}" x2="{lx + 32}" y2="{ly + 32}" stroke="#ea580c" stroke-width="2.5"/>')
    lines.append(f'<text x="{lx + 38}" y="{ly + 36}" font-size="11.5" fill="#111827">F4 + IPF 追加 (4項): 最終 {ipf["final_bankroll"]/1e4:,.0f}万円 / ROI {ipf["roi"]*100:.1f}% / MaxDD {ipf["max_dd"]*100:.1f}%</text>')

    # Panel 2 Y grid (Cum ROI %)
    for tv in range(int(lo_r // 10) * 10, int(hi_r // 10 + 1) * 10 + 1, 10):
        if lo_r <= tv <= hi_r:
            yy = y2(tv)
            st = "#6b7280" if tv == 100 else "#f3f4f6"
            da = ' stroke-dasharray="4,3"' if tv == 100 else ""
            lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{W - mr}" y2="{yy:.1f}" stroke="{st}"{da}/>')
            lines.append(f'<text x="{ml - 8}" y="{yy + 4:.1f}" font-size="10.5" text-anchor="end" fill="#4b5563">{tv}%</text>')
    lines.append(f'<rect x="{ml}" y="{p2_t}" width="{pw}" height="{p2_b - p2_t}" fill="none" stroke="#d1d5db"/>')
    lines.append(f'<text x="{ml + 8}" y="{p2_t + 16}" font-size="11.5" font-weight="600" fill="#374151">累積回収率（%）</text>')
    lines.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2.0" points="{poly(r_orig, y2)}"/>')
    lines.append(f'<polyline fill="none" stroke="#ea580c" stroke-width="2.0" points="{poly(r_ipf, y2)}"/>')

    # Footer note
    lines.append(f'<text x="{ml}" y="{H - 12}" font-size="10.5" fill="#6b7280">期間: {dates[0]} 〜 {dates[-1]}（{n} 開催日） | 賭け回数: F4 {orig["n_bets"]:,} 回 / IPF追加 {ipf["n_bets"]:,} 回</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def make_svg_2026(orig: dict, ipf: dict, out_path: Path) -> None:
    W, H = 980, 620
    ml, mr = 72, 28
    pw = W - ml - mr
    p1_t, p1_b = 58, 325
    p2_t, p2_b = 378, 568

    dates = [x["date"] for x in orig["daily"]]
    n = len(dates)
    xs = [ml + pw * (i / max(n - 1, 1)) for i in range(n)]

    b_orig = [x["bankroll"] / 1e4 for x in orig["daily"]]
    b_ipf = [x["bankroll"] / 1e4 for x in ipf["daily"]]

    lo_b = min(min(b_orig), min(b_ipf), 90.0) - 5.0
    hi_b = max(max(b_orig), max(b_ipf), 110.0) + 8.0

    def y1(v):
        return p1_b - (p1_b - p1_t) * ((v - lo_b) / (hi_b - lo_b))

    def poly(vals, yfn):
        return " ".join(f"{xs[i]:.1f},{yfn(vals[i]):.1f}" for i in range(n))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#ffffff;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">',
        f'<text x="{ml}" y="26" font-size="16" font-weight="700" fill="#111827">2026 年（1/4〜11/8）推移: F4 現行 vs F4 + IPF 追加（hv + F の 4 項 / 100万円スタート・自己インパクト込）</text>',
        f'<text x="{ml}" y="44" font-size="11.5" fill="#4b5563">2019–21 学習の full 係数を使用。同時ケリー λ=0.1, レース上限 3%, drift_lo</text>',
    ]

    # Month starts for Panel 1
    m_starts = {}
    for i, dt in enumerate(dates):
        ym = dt[:7]
        if ym not in m_starts:
            m_starts[ym] = i
    for ym, i in m_starts.items():
        x = xs[i]
        lines.append(f'<line x1="{x:.1f}" y1="{p1_t}" x2="{x:.1f}" y2="{p1_b}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{x + 3:.1f}" y="{p1_b + 14}" font-size="10.5" fill="#4b5563">{ym[5:]}月</text>')

    # Panel 1 Y grid (linear 万円)
    step_b = 20 if (hi_b - lo_b) > 70 else 10
    for tv in range(int(lo_b // step_b) * step_b, int(hi_b // step_b + 1) * step_b + 1, step_b):
        if lo_b <= tv <= hi_b:
            yy = y1(tv)
            st = "#6b7280" if tv == 100 else "#f3f4f6"
            da = ' stroke-dasharray="4,3"' if tv == 100 else ""
            lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{W - mr}" y2="{yy:.1f}" stroke="{st}"{da}/>')
            lines.append(f'<text x="{ml - 8}" y="{yy + 4:.1f}" font-size="10.5" text-anchor="end" fill="#4b5563">{tv}万</text>')
    lines.append(f'<rect x="{ml}" y="{p1_t}" width="{pw}" height="{p1_b - p1_t}" fill="none" stroke="#d1d5db"/>')
    lines.append(f'<text x="{ml + 8}" y="{p1_t + 16}" font-size="11.5" font-weight="600" fill="#374151">資金推移（万円）</text>')

    lines.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2.4" points="{poly(b_orig, y1)}"/>')
    lines.append(f'<polyline fill="none" stroke="#ea580c" stroke-width="2.4" points="{poly(b_ipf, y1)}"/>')

    lx, ly = ml + 12, p1_t + 26
    lines.append(f'<rect x="{lx}" y="{ly}" width="470" height="44" rx="4" fill="#ffffff" fill-opacity="0.92" stroke="#e5e7eb"/>')
    lines.append(f'<line x1="{lx + 10}" y1="{ly + 14}" x2="{lx + 32}" y2="{ly + 14}" stroke="#2563eb" stroke-width="2.5"/>')
    lines.append(f'<text x="{lx + 38}" y="{ly + 18}" font-size="11.5" fill="#111827">F4 現行 (mix3): 最終 {orig["final_bankroll"]/1e4:,.1f}万円 / ROI {orig["roi"]*100:.1f}% / MaxDD {orig["max_dd"]*100:.1f}%</text>')
    lines.append(f'<line x1="{lx + 10}" y1="{ly + 32}" x2="{lx + 32}" y2="{ly + 32}" stroke="#ea580c" stroke-width="2.5"/>')
    lines.append(f'<text x="{lx + 38}" y="{ly + 36}" font-size="11.5" fill="#111827">F4 + IPF 追加 (4項): 最終 {ipf["final_bankroll"]/1e4:,.1f}万円 / ROI {ipf["roi"]*100:.1f}% / MaxDD {ipf["max_dd"]*100:.1f}%</text>')

    # Panel 2: Monthly ROI % grouped bar chart
    months = sorted(set(x["date"][:7] for x in orig["daily"]))
    def m_roi(ser):
        agg = {}
        for x in ser:
            ym = x["date"][:7]
            agg.setdefault(ym, [0.0, 0.0])
            agg[ym][0] += x["stake"]
            agg[ym][1] += x["ret"]
        return {m: (agg[m][1] / agg[m][0] * 100.0 if agg[m][0] > 0 else 0.0) for m in months}

    mo_orig, mo_ipf = m_roi(orig["daily"]), m_roi(ipf["daily"])
    max_r = max(160.0, max(max(mo_orig.values()), max(mo_ipf.values())) + 15.0)

    def y2(v):
        return p2_b - (p2_b - p2_t) * (min(max(v, 0.0), max_r) / max_r)

    for tv in range(0, int(max_r // 50 + 1) * 50 + 1, 50):
        if tv <= max_r:
            yy = y2(tv)
            st = "#6b7280" if tv == 100 else "#f3f4f6"
            da = ' stroke-dasharray="4,3"' if tv == 100 else ""
            lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{W - mr}" y2="{yy:.1f}" stroke="{st}"{da}/>')
            lines.append(f'<text x="{ml - 8}" y="{yy + 4:.1f}" font-size="10.5" text-anchor="end" fill="#4b5563">{tv}%</text>')

    slot = pw / len(months)
    bw = min(22.0, slot * 0.34)
    for idx_m, ym in enumerate(months):
        cx = ml + slot * (idx_m + 0.5)
        for offset, val, col in ((-bw - 1.5, mo_orig[ym], "#2563eb"), (1.5, mo_ipf[ym], "#ea580c")):
            yy = y2(val)
            hh = p2_b - yy
            lines.append(f'<rect x="{cx + offset:.1f}" y="{yy:.1f}" width="{bw:.1f}" height="{hh:.1f}" fill="{col}" fill-opacity="0.85"/>')
            lines.append(f'<text x="{cx + offset + bw/2:.1f}" y="{yy - 3:.1f}" font-size="9" text-anchor="middle" fill="#374151">{val:.0f}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{p2_b + 16}" font-size="11" text-anchor="middle" fill="#374151">{ym[5:]}月</text>')

    lines.append(f'<rect x="{ml}" y="{p2_t}" width="{pw}" height="{p2_b - p2_t}" fill="none" stroke="#d1d5db"/>')
    lines.append(f'<text x="{ml + 8}" y="{p2_t + 16}" font-size="11.5" font-weight="600" fill="#374151">月別回収率（%）</text>')
    lines.append(f'<text x="{ml}" y="{H - 12}" font-size="10.5" fill="#6b7280">期間: {dates[0]} 〜 {dates[-1]}（{n} 開催日） | 賭け回数: F4 {orig["n_bets"]:,} 回 / IPF追加 {ipf["n_bets"]:,} 回</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(HERE))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    g_model = {k: RG.SPEC["probabilities"]["hv"][k] for k in ("g2", "g3")}
    g_mkt = {k: RC.V3RES["gamma"]["market_train"][k] for k in ("g2", "g3")}
    drift_m = {RG.T: RG.SPEC["odds_sources"]["drift_models_train"][RG.T]}
    h2 = RG.frozen_rules()["H2"]
    prm = h2["prm"]

    log("1. building valid (2019-21) & test (2022-25)...")
    M = RG.build_model("Y", g_model, g_mkt, drift_m, ["valid", "test"])
    B.cfg["model"]["preds"] = str(RG.model_preds("Y"))
    df_h, _ = B.load_horses()
    pdf_h = df_h.select("race_key", "split").to_pandas()
    rkeys = {sp: pdf_h.loc[pdf_h["split"] == sp, "race_key"].to_numpy()[B.race_bounds(pdf_h.loc[pdf_h["split"] == sp, "race_key"].to_numpy())[:-1]]
             for sp in ("valid", "test")}

    tk_vt = pd.read_parquet(DATA_DIR / "derived/preds_place_model.parquet", columns=["race_key", "umaban", "split", "p_top2", "p_top3"])
    tk_vt = tk_vt[tk_vt["split"].isin(["valid", "test"])]
    tk_map_vt = {rk: (g["umaban"].to_numpy(int), g["p_top2"].to_numpy(float), g["p_top3"].to_numpy(float))
                 for rk, g in tk_vt.sort_values(["race_key", "umaban"]).groupby("race_key", sort=False)}
    preds_vt = pd.read_parquet(DATA_DIR / "derived/preds_2026-11-16_r4-ab-residual-quinella.parquet", columns=["race_key", "umaban", "p_y"])
    py_map_vt = {rk: (g["umaban"].to_numpy(int), g["p_y"].to_numpy(float))
                 for rk, g in preds_vt.sort_values(["race_key", "umaban"]).groupby("race_key", sort=False)}

    for sp in ("valid", "test"):
        add_qfin(M["rows"][sp], rkeys[sp])
        attach_ipf(M["rows"][sp], rkeys[sp], py_map_vt, tk_map_vt, g_model["g2"], g_model["g3"], sp)

    fv, ft = M["rows"]["valid"], M["rows"]["test"]
    mv, mt = M["meta"]["valid"], M["meta"]["test"]
    dv = fv["date"]
    f_ok_v = np.isfinite(fv["p_F"])
    m_sel = (dv >= np.datetime64(RG.NEST["select"][0])) & (dv <= np.datetime64(RG.NEST["select"][1]))

    variants = {
        "F4_hv": ["lq_mkt", "lq_hv", "lq_hvm"],
        "F4_IPF_add": ["lq_mkt", "lq_hv", "lq_F", "lq_hvm"],
    }
    fits = {}
    for nm, terms in variants.items():
        fits[nm] = {
            "sel": RC.fit(fv, terms, fv["eval"] & f_ok_v & m_sel),
            "full": RC.fit(fv, terms, fv["eval"] & f_ok_v),
        }
        fv[f"p_{nm}_sel"] = RC.predict(fv, fits[nm]["sel"])
        fv[f"p_{nm}"] = RC.predict(fv, fits[nm]["full"])
        ft[f"p_{nm}"] = RC.predict(ft, fits[nm]["full"])
        RC.add_kelly(fv, f"{nm}_sel", RG.SRCS)
        RC.add_kelly(fv, nm, RG.SRCS)
        RC.add_kelly(ft, nm, RG.SRCS)

    # Continuous 2021-2025
    log("2. running continuous 2021-2025...")
    cont_orig = run_continuous_2021_2025(fv, mv, ft, mt, "F4_hv_sel", "F4_hv", prm)
    cont_ipf = run_continuous_2021_2025(fv, mv, ft, mt, "F4_IPF_add_sel", "F4_IPF_add", prm)

    # 2026 holdout
    log("3. building & running 2026 holdout...")
    d_ai = pd.read_parquet(DATA_DIR / "derived/preds_2026-11-17_r4-ai-holdout-2026.parquet")
    d26 = d_ai[d_ai["split"] == "holdout"].copy()
    o10 = pd.read_parquet(DATA_DIR / "derived/market_odds_10.parquet", columns=["race_key", "umaban", "win_odds", "win_status"])
    o10 = o10[o10["win_status"] == "ok"][["race_key", "umaban", "win_odds"]].rename(columns={"win_odds": "o10"})
    o10["umaban"] = o10["umaban"].astype(int)
    d26["umaban"] = d26["umaban"].astype(int)
    m26 = d26[["race_key", "umaban", "f_lgb"]].merge(o10, on=["race_key", "umaban"], how="left", validate="1:1")
    ok26 = (m26["o10"].notna() & (m26["o10"] > 0)).groupby(m26["race_key"]).transform("all")
    inv26 = (1.0 / m26["o10"]).where(ok26)
    p10_26 = inv26 / inv26.groupby(m26["race_key"]).transform("sum")
    num26 = p10_26 * np.exp(m26["f_lgb"])
    d26["p_y"] = (num26 / num26.groupby(m26["race_key"]).transform("sum")).to_numpy()

    fr26, meta26, rkeys26 = build_2026_rows(d26, g_model, g_mkt, drift_m)
    add_qfin(fr26, rkeys26)
    tk_map_26 = predict_place_2026(d26)
    py_map_26 = {rk: (g["umaban"].to_numpy(int), g["p_y"].to_numpy(float))
                 for rk, g in d26.sort_values(["race_key", "umaban"]).groupby("race_key", sort=False)}
    attach_ipf(fr26, rkeys26, py_map_26, tk_map_26, g_model["g2"], g_model["g3"], "2026")

    res26 = {}
    frames26 = {}
    for nm in variants:
        fr26[f"p_{nm}"] = RC.predict(fr26, fits[nm]["full"])
        RC.add_kelly(fr26, nm, RG.SRCS)
        idx, stake, ret, path = B.run_bets("K", fr26, nm, prm, meta26, 0, len(meta26["dates"]))
        nd = len(meta26["dates"])
        boot = B.Boot(nd, B.BOOT["n_boot"], SEED, 0, nd)
        pdv = B.per_date(fr26, idx, stake, ret, nd)
        st = boot.stats(*pdv, RG.LEVEL)
        ser = daily_series_from_bets(fr26, idx, stake, ret, meta26["dates"], bankroll0=1_000_000.0)
        res26[nm] = {
            "n_bets": int(len(idx)),
            "n_hits": int((fr26["pay"][idx] > 0).sum()),
            "stake_yen": float(stake.sum()),
            "return_yen": float(ret.sum()),
            "roi": float(ret.sum() / stake.sum()) if stake.sum() else None,
            "roi_ci": [1.0 + st["ci_lo"], 1.0 + st["ci_hi"]] if st.get("ci_lo") is not None else None,
            "final_bankroll": ser[-1]["bankroll"],
            "max_dd": max(x["dd"] for x in ser),
            "daily": ser,
        }
        frames26[nm] = (B.bets_frame(fr26, idx, stake, ret, prm["src"], meta26), idx)

    # 2026 paired diff & logloss
    paired_26 = B.paired_diff(frames26["F4_IPF_add"][0], frames26["F4_hv"][0],
                              frames26["F4_IPF_add"][1], frames26["F4_hv"][1], meta26["dates"])
    mask26 = np.isfinite(fr26["p_F"]) & fr26["fin_ok"]
    b26 = {**fr26, "eval": fr26["eval"] & mask26}
    n_q10_26 = RC.race_nll(b26, fr26["p_qmkt"])
    n_qfin_26 = RC.race_nll(b26, fr26["p_qfin"])
    n_hv_26 = RC.race_nll(b26, fr26["p_F4_hv"])
    n_add_26 = RC.race_nll(b26, fr26["p_F4_IPF_add"])
    ll_26 = {
        "n_races": int(len(n_hv_26)),
        "qmkt10": float(n_q10_26["nll"].mean()),
        "qfin": float(n_qfin_26["nll"].mean()),
        "F4_hv": float(n_hv_26["nll"].mean()),
        "F4_IPF_add": float(n_add_26["nll"].mean()),
        "IPF_add_minus_hv": RC.boot_mean(n_add_26["nll"] - n_hv_26["nll"], n_hv_26["date"], SEED),
    }

    # Logloss 2021-2025
    mask_t = np.isfinite(ft["p_F"]) & ft["fin_ok"]
    bt = {**ft, "eval": ft["eval"] & mask_t}
    n_hv_t = RC.race_nll(bt, ft["p_F4_hv"])
    n_add_t = RC.race_nll(bt, ft["p_F4_IPF_add"])
    ll_t = {
        "n_races": int(len(n_hv_t)),
        "F4_hv": float(n_hv_t["nll"].mean()),
        "F4_IPF_add": float(n_add_t["nll"].mean()),
        "IPF_add_minus_hv": RC.boot_mean(n_add_t["nll"] - n_hv_t["nll"], n_hv_t["date"], SEED),
    }

    # Generate SVGs
    log("4. generating SVG charts...")
    make_svg_2021_2025(cont_orig, cont_ipf, out_dir / "chart_2021_2025.svg")
    make_svg_2026(res26["F4_hv"], res26["F4_IPF_add"], out_dir / "chart_2026.svg")

    out = {
        "coefs": {nm: {k: {"terms": variants[nm], "coef": np.round(v["coef"], 4).tolist(), "se": np.round(v["se"], 4).tolist()}
                       for k, v in fits[nm].items()} for nm in variants},
        "logloss": {"test_2022_25": ll_t, "holdout_2026": ll_26},
        "continuous_2021_2025": {
            "F4_hv": {k: v for k, v in cont_orig.items() if k != "daily"},
            "F4_IPF_add": {k: v for k, v in cont_ipf.items() if k != "daily"},
        },
        "holdout_2026": {
            "F4_hv": {k: v for k, v in res26["F4_hv"].items() if k != "daily"},
            "F4_IPF_add": {k: v for k, v in res26["F4_IPF_add"].items() if k != "daily"},
            "paired_IPF_add_minus_hv": paired_26,
        },
    }
    (out_dir / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"DONE. Wrote results.json + chart_2021_2025.svg + chart_2026.svg to {out_dir}")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
