"""単勝本命モデルの統計的評価（確率予測・較正・開催日ブロックブートストラップ CI・リスク指標）。

`backtest.py` が出力する `preds.parquet` から、モデルを再学習せずに全指標を算出できる。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .. import evaluate as E
from . import policy
from .model import add_p_final


def _ensure_p_final(df: pd.DataFrame) -> pd.DataFrame:
    if "p_final" in df.columns and df["p_final"].notna().all():
        return df
    return add_p_final(df.copy())


def _ci(boot: np.ndarray, level: float = 0.95) -> list[float]:
    valid = boot[np.isfinite(boot)]
    if len(valid) == 0:
        return [float("nan"), float("nan")]
    a = (1 - level) / 2
    return [float(np.quantile(valid, a)), float(np.quantile(valid, 1 - a))]


def _max_streak(is_loss: np.ndarray) -> int:
    best = cur = 0
    for x in is_loss:
        if x:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return int(best)


def prob_metrics(df: pd.DataFrame, n_boot: int = 10000, seed: int = 0) -> dict:
    """全出走馬の勝率予測性能（LogLoss・Brier・ECE・p_m5 / p_final との ΔLogLoss と開催日 CI・較正表）。"""
    if df.empty:
        return {"n_races": 0, "n_days": 0, "n_horses": 0}
    d = _ensure_p_final(df)
    d = d.assign(_day=pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d"))
    dm5 = E.delta_logloss(d, "p", "p_m5", y="win", race="race_id", cluster="_day", n_boot=n_boot, seed=seed)
    dfin = E.delta_logloss(d, "p", "p_final", y="win", race="race_id", cluster="_day", n_boot=n_boot, seed=seed + 1)
    cal = E.calibration_table(d, "p", y="win", race="race_id", bins=10, strategy="quantile")
    b = pd.qcut(d["p"].rank(method="first"), 10, labels=False)
    cal["p_m5_mean"] = d.groupby(b)["p_m5"].mean()
    cal["p_final_mean"] = d.groupby(b)["p_final"].mean()
    return {
        "n_races": int(d["race_id"].nunique()),
        "n_days": int(d["_day"].nunique()),
        "n_horses": int(len(d)),
        "model": E.summary(d, "p", y="win", race="race_id", bins=10),
        "m5": E.summary(d, "p_m5", y="win", race="race_id", bins=10),
        "final": E.summary(d, "p_final", y="win", race="race_id", bins=10),
        "delta_vs_m5": {
            "delta": dm5["delta"],
            "gain": -dm5["delta"],
            "ci95": list(dm5["ci"]),
            "gain_ci95": [-dm5["ci"][1], -dm5["ci"][0]],
            "se": dm5["se"],
            "p_value": dm5["p_value"],
            "n_clusters": dm5["n_clusters"],
        },
        "delta_vs_final": {
            "delta": dfin["delta"],
            "gain": -dfin["delta"],
            "ci95": list(dfin["ci"]),
            "gain_ci95": [-dfin["ci"][1], -dfin["ci"][0]],
            "se": dfin["se"],
            "p_value": dfin["p_value"],
            "n_clusters": dfin["n_clusters"],
        },
        "calibration_10bin": cal.reset_index().to_dict(orient="records"),
    }


def _bin_stats(g: pd.DataFrame) -> dict:
    n = len(g)
    if n == 0:
        return {"n": 0}
    hits = int((g["win"] == 1).sum())
    p = g["p"].to_numpy(float)
    ratio = (g["win_odds"] / g["odds_m5"]).to_numpy(float)
    ret = np.where(g["win"] == 1, g["win_odds"], 0.0)
    var = float(np.sum(p * (1 - p)))
    z = float((hits - p.sum()) / np.sqrt(var)) if var > 0 else float("nan")
    p_val = float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else float("nan")
    hit_mask = g["win"].to_numpy() == 1
    return {
        "n": int(n),
        "hits": hits,
        "actual_win_rate": float(hits / n),
        "mean_p": float(p.mean()),
        "mean_p_m5": float(g["p_m5"].mean()),
        "mean_p_final": float(g["p_final"].mean()),
        "overestimation": float(p.mean() - hits / n),
        "z_score": z,
        "p_value": p_val,
        "mean_odds_m5": float(g["odds_m5"].mean()),
        "mean_win_odds": float(g["win_odds"].mean()),
        "odds_ratio_mean": float(np.nanmean(ratio)),
        "odds_ratio_median": float(np.nanmedian(ratio)),
        "odds_ratio_hit_mean": float(np.nanmean(ratio[hit_mask])) if hit_mask.any() else None,
        "log_odds_drift_mean": float(np.nanmean(np.log(ratio))),
        "expected_roi_m5": float((g["p"] * g["odds_m5"]).mean()),
        "expected_roi_final": float((g["p"] * g["win_odds"]).mean()),
        "roi_flat": float(ret.mean()),
    }


def selected_calibration(df: pd.DataFrame) -> dict:
    """購入対象馬（sel == True）に限定した予測勝率・実勝率・オッズ下落率の較正。"""
    d = _ensure_p_final(df)
    b = d[d["sel"]].copy()
    if b.empty:
        return {"overall": {"n": 0}, "by_ev": {}, "by_odds_m5": {}}
    ev_bins = pd.cut(b["ev"], [1.2, 1.3, 1.4, 1.6, np.inf], right=False, labels=["1.2-1.3", "1.3-1.4", "1.4-1.6", "1.6+"])
    od_bins = pd.cut(b["odds_m5"], [3.0, 4.0, 6.0, 8.0, 10.0], right=False, labels=["3-4", "4-6", "6-8", "8-10"])
    return {
        "overall": _bin_stats(b),
        "by_ev": {str(k): _bin_stats(g) for k, g in b.groupby(ev_bins, observed=False) if len(g)},
        "by_odds_m5": {str(k): _bin_stats(g) for k, g in b.groupby(od_bins, observed=False) if len(g)},
    }


def betting_metrics(df: pd.DataFrame, *, stake_col: str | None = None, ret_col: str | None = None,
                    all_days: np.ndarray | None = None, n_boot: int = 10000, seed: int = 0,
                    start_bank: float = 30000.0) -> dict:
    """回収率の開催日ブロックブートストラップ 95% CI・p 値、割合除外 ROI、最大 DD、連敗数を算出する。"""
    b = df[df["sel"]].copy() if "sel" in df.columns else df.copy()
    order_cols = [c for c in ("date", "start", "race_id", "umaban") if c in b.columns]
    b = b.sort_values(order_cols, kind="stable").reset_index(drop=True)
    if stake_col is None:
        st = np.full(len(b), 100.0)
        ret = np.where(b["win"].to_numpy() == 1, b["win_odds"].to_numpy(float) * 100.0, 0.0)
    else:
        st = b[stake_col].fillna(0.0).to_numpy(float)
        ret = b[ret_col].fillna(0.0).to_numpy(float)
        pos = st > 0
        b, st, ret = b[pos].reset_index(drop=True), st[pos], ret[pos]
    n = len(b)
    if n == 0 or st.sum() <= 0:
        return {"bets": 0, "hits": 0, "roi": None}
    hits = int((b["win"].to_numpy() == 1).sum())
    tot_st, tot_ret = float(st.sum()), float(ret.sum())
    roi = tot_ret / tot_st

    # 開催日ブロックブートストラップ（未購入日も母集団の開催日に含める）
    day = pd.to_datetime(b["date"]).dt.strftime("%Y-%m-%d").to_numpy()
    days = all_days if all_days is not None else np.unique(day)
    sd = pd.Series(st).groupby(day).sum().reindex(days, fill_value=0.0).to_numpy()
    rd = pd.Series(ret).groupby(day).sum().reindex(days, fill_value=0.0).to_numpy()
    rng = np.random.default_rng(seed)
    boot_parts = []
    chunk = 500
    for s0 in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s0)
        idx = rng.integers(0, len(days), size=(m, len(days)))
        den = sd[idx].sum(axis=1)
        boot_parts.append(np.where(den > 0, rd[idx].sum(axis=1) / den, np.nan))
    boot = np.concatenate(boot_parts)
    valid = boot[np.isfinite(boot)]
    se = float(valid.std(ddof=1)) if len(valid) > 1 else float("nan")
    z = (roi - 1.0) / se if se > 0 and np.isfinite(se) else float("nan")
    p_two = float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else float("nan")
    p_gt100 = float(stats.norm.sf(z)) if np.isfinite(z) else float("nan")
    boot_prob_gt100 = float(np.mean(valid > 1.0)) if len(valid) else float("nan")

    # 外れ値除外（割合ベース + 従来の件数ベース）
    order_ret = np.argsort(-ret)
    def _wo_k(k: int) -> float | None:
        if n <= k or k <= 0:
            return None
        keep = np.ones(n, dtype=bool)
        keep[order_ret[:k]] = False
        den = float(st[keep].sum())
        return float(ret[keep].sum() / den) if den > 0 else None

    k1 = max(1, int(round(n * 0.01)))
    k5 = max(1, int(round(n * 0.05)))

    # ドローダウン・連敗数
    pnl = np.cumsum(ret - st)
    peak_pnl = np.maximum.accumulate(np.r_[0.0, pnl])[1:]
    dd_yen = float((peak_pnl - pnl).max())
    min_pnl = float(min(0.0, pnl.min()))
    bank = start_bank + pnl
    peak_bank = np.maximum.accumulate(np.r_[start_bank, bank])[1:]
    dd_pct = float(((peak_bank - bank) / np.maximum(peak_bank, 1.0)).max())

    # 開催日単位の損益と負け開催日率
    bet_days = np.unique(day)
    day_pnl = pd.Series(ret - st).groupby(day).sum().reindex(bet_days).to_numpy()
    losing_days = int((day_pnl < 0).sum())
    return {
        "bets": int(n),
        "hits": hits,
        "hit_rate": float(hits / n),
        "mean_odds_m5": float(b["odds_m5"].mean()),
        "stake_yen": int(round(tot_st)),
        "return_yen": int(round(tot_ret)),
        "profit_yen": int(round(tot_ret - tot_st)),
        "roi": float(roi),
        "roi_ci95": _ci(valid, 0.95),
        "roi_se": se,
        "p_value_two_sided": p_two,
        "p_value_gt100": p_gt100,
        "boot_prob_gt100": boot_prob_gt100,
        "roi_wo_top1pct": _wo_k(k1),
        "roi_wo_top5pct": _wo_k(k5),
        "roi_wo_top20": _wo_k(20),
        "max_drawdown_yen": int(round(dd_yen)),
        "max_drawdown_units": float(dd_yen / 100.0) if stake_col is None else None,
        "max_drawdown_pct": dd_pct if stake_col is not None else None,
        "max_deficit_from_start_yen": int(round(min_pnl)),
        "max_losing_streak": _max_streak(b["win"].to_numpy() == 0),
        "bet_days": int(len(bet_days)),
        "all_days": int(len(days)),
        "losing_days": losing_days,
        "losing_day_rate": float(losing_days / len(bet_days)) if len(bet_days) else None,
        "max_losing_day_streak": _max_streak(day_pnl < 0),
    }


def evaluate_slice(df: pd.DataFrame, cfg: dict, simulate_fn=None) -> dict:
    """任意の期間スライスの確率予測・購入対象較正・固定/変動ベット統計をまとめて返す。"""
    if df.empty:
        return {"prob": {"n_races": 0}, "selected_calibration": {"overall": {"n": 0}}, "fixed": {"bets": 0}, "variable": {"bets": 0}}
    bc = cfg["backtest"]
    n_boot, seed = int(bc.get("n_boot", 10000)), int(bc.get("seed", 0))
    start_bank = float(cfg["limits"]["start_loss_yen"])
    all_days = np.unique(pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").to_numpy())
    prob = prob_metrics(df, n_boot=n_boot, seed=seed)
    cal = selected_calibration(df)
    fixed = betting_metrics(df, all_days=all_days, n_boot=n_boot, seed=seed + 10, start_bank=start_bank)
    var_df = df
    if simulate_fn is not None and df["sel"].any():
        stake = policy.Stake.from_cfg(cfg)
        bets = simulate_fn(df[df["sel"]], stake, float(bc["win_takeout"]))
        var_df = bets
    elif "yen" in df.columns and "ret_yen" in df.columns:
        var_df = df[df["sel"]]
    else:
        var_df = df.iloc[:0]
    variable = betting_metrics(var_df, stake_col="yen", ret_col="ret_yen", all_days=all_days,
                               n_boot=n_boot, seed=seed + 20, start_bank=start_bank) if len(var_df) else {"bets": 0, "hits": 0, "roi": None}
    return {"prob": prob, "selected_calibration": cal, "fixed": fixed, "variable": variable}


def evaluate_preds(preds: pd.DataFrame, cfg: dict, simulate_fn=None) -> dict:
    """preds.parquet 全体に対する全統計評価（全期間・指定区分・年別・ウォークフォワード期間別）。"""
    df = _ensure_p_final(preds)
    df["date"] = pd.to_datetime(df["date"])
    blocks_cfg = cfg["backtest"].get("eval_blocks", [])
    blocks = {}
    for b in blocks_cfg:
        sub = df[(df["date"] >= pd.Timestamp(b["from"])) & (df["date"] < pd.Timestamp(b["to"]))]
        if not sub.empty:
            blocks[b["name"]] = evaluate_slice(sub, cfg, simulate_fn=simulate_fn)
    by_year = {str(y): evaluate_slice(g, cfg, simulate_fn=simulate_fn) for y, g in df.groupby(df["date"].dt.year)}
    by_period = {str(k): evaluate_slice(g, cfg, simulate_fn=simulate_fn) for k, g in df.groupby("period")} if "period" in df.columns else {}
    return {
        "all": evaluate_slice(df, cfg, simulate_fn=simulate_fn),
        "blocks": blocks,
        "by_year": by_year,
        "by_period": by_period,
    }


def format_report(eval_res: dict) -> str:
    """統計評価の結果を Markdown 表で整形する。"""
    def pct(x) -> str:
        return f"{x * 100:.1f}%" if x is not None and np.isfinite(x) else "-"

    def ci_str(ci) -> str:
        if not ci or not all(np.isfinite(ci)):
            return "-"
        return f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]"

    def p_str(x) -> str:
        return f"{x:.4f}" if x is not None and np.isfinite(x) else "-"

    lines = ["### 期間別サマリ（固定ベット 100 円・開催日ブロックブートストラップ 95% CI）",
             "| 期間 | 点数 | 的中率 | 回収率 [95% CI] | p値(>100%) | 上位1%除 | 最大DD(円) | 最大連敗 | ΔLL(vs m5) | 予測勝率/実勝率 |",
             "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for name, s in eval_res.get("blocks", {}).items():
        fx, pr, cal = s["fixed"], s["prob"], s["selected_calibration"]["overall"]
        if fx.get("bets", 0) == 0:
            continue
        gain = pr["delta_vs_m5"]["gain"]
        lines.append(
            f"| {name} | {fx['bets']:,} | {pct(fx['hit_rate'])} | {pct(fx['roi'])} {ci_str(fx['roi_ci95'])} | "
            f"{p_str(fx['p_value_gt100'])} | {pct(fx['roi_wo_top1pct'])} | {fx['max_drawdown_yen']:,} | "
            f"{fx['max_losing_streak']} | {gain:+.4f} | {pct(cal.get('mean_p'))} / {pct(cal.get('actual_win_rate'))} |"
        )

    lines += ["", "### 年別サマリ（固定ベット 100 円）",
              "| 年 | 点数 | 的中 | 回収率 [95% CI] | 上位1%除 | 上位20除 | 最大DD(円) | 最大連敗 | 変動金額 | 変動払戻 |",
              "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for y, s in eval_res.get("by_year", {}).items():
        fx, vr = s["fixed"], s["variable"]
        if fx.get("bets", 0) == 0:
            continue
        lines.append(
            f"| {y} | {fx['bets']:,} | {fx['hits']:,} | {pct(fx['roi'])} {ci_str(fx['roi_ci95'])} | "
            f"{pct(fx['roi_wo_top1pct'])} | {pct(fx['roi_wo_top20'])} | {fx['max_drawdown_yen']:,} | "
            f"{fx['max_losing_streak']} | {vr.get('stake_yen', 0):,} | {vr.get('return_yen', 0):,} |"
        )
    return "\n".join(lines)
