"""honmei × drift（直前オッズ下落モデル）ウォークフォワード検証スクリプト。

開発期間（2021-01-01〜2025-12-31）で候補を比較し、最良候補＋全候補の参照結果を holdout（2026-01-01〜2026-11-30）で 1 回確認する。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from trifecta import config as C  # noqa: E402
from trifecta.honmei import policy, stats  # noqa: E402
from trifecta.policy.payout import effective_pay  # noqa: E402
from trifecta.policy.wfk import DriftStake  # noqa: E402

EXP_DIR = Path(__file__).resolve().parent


def git_hash() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def fit_drift_for_year(df: pd.DataFrame, target_year: int, *, edge_clip: tuple[float, float], ridge_l2: float,
                       use_trend: bool) -> dict:
    """target_year - 2 と target_year - 1 の勝ち馬のみで 6 分前→確定オッズ下落モデルを推定する。"""
    y0, y1 = target_year - 2, target_year - 1
    sub = df[(df["date"].dt.year >= y0) & (df["date"].dt.year <= y1)].copy()
    sub = sub[(sub["odds_m5"] > 0) & (sub["win_odds"] > 0) & (sub["p"] > 0) & (sub["p_m5"] > 0)]
    edge = np.clip(np.log(sub["p"].to_numpy(float)) - np.log(sub["p_m5"].to_numpy(float)), edge_clip[0], edge_clip[1])
    lo = np.log(sub["odds_m5"].to_numpy(float))
    lr = np.log(sub["win_odds"].to_numpy(float) / sub["odds_m5"].to_numpy(float))
    tr = (sub["win"].to_numpy() == 1) & np.isfinite(lr) & np.isfinite(edge) & np.isfinite(lo)
    X = np.column_stack([edge[tr], lo[tr], edge[tr] * lo[tr], lo[tr] ** 2])
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    beta = np.linalg.solve(Z.T @ Z + ridge_l2 * np.diag([0.0, 1.0, 1.0, 1.0, 1.0]), Z.T @ lr[tr])

    # 年次市場傾き（勝ち馬平均 log(win_odds / odds_m5) の前年差を外挿）
    w = sub[tr].assign(_lr=lr[tr], _yr=sub.loc[tr, "date"].dt.year)
    ym = w.groupby("_yr")["_lr"].mean().to_dict()
    slope = float(ym[y1] - ym[y0]) if (y0 in ym and y1 in ym) else 0.0
    trend = (target_year - 0.5 * (y0 + y1)) * slope if use_trend else 0.0
    return {
        "target_year": int(target_year),
        "fit_years": [int(y0), int(y1)],
        "n_fit": int(tr.sum()),
        "mu": mu.tolist(),
        "sd": sd.tolist(),
        "beta": beta.tolist(),
        "edge_clip": list(edge_clip),
        "trend": float(trend),
        "market_slope": {int(k): float(v) for k, v in ym.items()},
    }


def add_walkforward_drift(df: pd.DataFrame, years: list[int], *, edge_clip: tuple[float, float], ridge_l2: float,
                          use_trend: bool, fit_source: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """各年に対して前 2 年のみで当てはめた drift 予測（delta, o_adj, ev_adj）を付与する。"""
    src = df if fit_source is None else fit_source
    out = []
    fits = {}
    for y in years:
        d_fit = fit_drift_for_year(src, y, edge_clip=edge_clip, ridge_l2=ridge_l2, use_trend=use_trend)
        fits[str(y)] = d_fit
        ds = DriftStake.from_dict(d_fit)
        sub = df[df["date"].dt.year == y].copy()
        if sub.empty:
            continue
        delta = ds.delta(sub["p"].to_numpy(float), sub["p_m5"].to_numpy(float), sub["odds_m5"].to_numpy(float))
        o_adj = np.maximum(sub["odds_m5"].to_numpy(float) * np.exp(delta), 1.01)
        sub["drift_delta"] = delta
        sub["o_adj"] = o_adj
        sub["ev_adj"] = sub["p"].to_numpy(float) * o_adj
        out.append(sub)
    return pd.concat(out, ignore_index=True), fits


def simulate_stakes_adj(bets: pd.DataFrame, stake: policy.Stake, takeout: float, *, use_adj_kelly: bool) -> pd.DataFrame:
    """発走順に資金を動かして賭け金を算出する。use_adj_kelly=True なら O_adj と EV_adj でケリー比を計算する。"""
    b = bets.sort_values(["date", "start", "race_id", "umaban"], kind="stable").copy()
    pnl, yen_all, ret_all = 0.0, np.zeros(len(b)), np.zeros(len(b))
    spent, day = 0.0, None
    ev_col = "ev_adj" if use_adj_kelly else "ev"
    od_col = "o_adj" if use_adj_kelly else "odds_m5"
    for _, idx in b.groupby(["date", "start", "race_id"], sort=False).indices.items():
        d = b["date"].iloc[idx[0]]
        if d != day:
            day, spent = d, 0.0
        room = stake.start_loss_limit + pnl
        yen = stake.race_stakes(b[ev_col].to_numpy()[idx], b[od_col].to_numpy()[idx], room=room, spent_today=spent)
        pay = np.where(b["win"].to_numpy()[idx] == 1, b["win_odds"].to_numpy()[idx], 0.0)
        eff = effective_pay(pay, yen, yen.sum(), b["pool_final"].to_numpy()[idx] * 100, 1, takeout)
        ret = np.floor(yen * eff / 10) * 10
        yen_all[idx], ret_all[idx] = yen, ret
        spent += yen.sum()
        pnl += ret.sum() - yen.sum()
    b["yen"], b["ret_yen"] = yen_all, ret_all
    return b


def eval_rule(df: pd.DataFrame, sel_mask: np.ndarray, stake: policy.Stake, *, takeout: float, use_adj_kelly: bool,
              n_boot: int, seed: int) -> dict:
    all_days = np.unique(df["date"].dt.strftime("%Y-%m-%d").to_numpy())
    sub = df.assign(sel=sel_mask)
    fx = stats.betting_metrics(sub, all_days=all_days, n_boot=n_boot, seed=seed, start_bank=stake.start_loss_limit)
    # 年率シャープ比（固定 100 円・全開催日ベース、年 104 開催日換算）
    sb = sub[sub["sel"]]
    if len(sb):
        pnl = np.where(sb["win"] == 1, sb["win_odds"] * 100.0, 0.0) - 100.0
        dp = pd.Series(pnl).groupby(sb["date"].dt.strftime("%Y-%m-%d").to_numpy()).sum().reindex(all_days, fill_value=0.0)
        fx["ann_sharpe"] = float(dp.mean() / dp.std(ddof=1) * np.sqrt(104)) if dp.std(ddof=1) > 0 else None
        vr_bets = simulate_stakes_adj(sb, stake, takeout, use_adj_kelly=use_adj_kelly)
        vr = stats.betting_metrics(vr_bets, stake_col="yen", ret_col="ret_yen", all_days=all_days,
                                   n_boot=n_boot, seed=seed + 10, start_bank=stake.start_loss_limit)
    else:
        fx["ann_sharpe"] = None
        vr = {"bets": 0, "hits": 0, "roi": None}
    return {"fixed": fx, "variable": vr}


def drift_fit_diagnostics(df: pd.DataFrame) -> dict:
    """予測 drift_delta と実測 log(win_odds / odds_m5) の適合度（全馬・勝ち馬・3-10倍購入候補）。"""
    out = {}
    actual = np.log(df["win_odds"].to_numpy(float) / df["odds_m5"].to_numpy(float))
    pred = df["drift_delta"].to_numpy(float)
    for tag, mask in [
        ("all_horses", np.isfinite(actual) & np.isfinite(pred)),
        ("winners", (df["win"].to_numpy() == 1) & np.isfinite(actual) & np.isfinite(pred)),
        ("honmei_sel", df["sel"].to_numpy(bool) & np.isfinite(actual) & np.isfinite(pred)),
        ("honmei_sel_hits", df["sel"].to_numpy(bool) & (df["win"].to_numpy() == 1) & np.isfinite(actual) & np.isfinite(pred)),
    ]:
        a, p = actual[mask], pred[mask]
        rmse = float(np.sqrt(np.mean((a - p) ** 2)))
        rmse_zero = float(np.sqrt(np.mean(a ** 2)))
        corr = float(np.corrcoef(a, p)[0, 1]) if len(a) > 2 else float("nan")
        out[tag] = {
            "n": int(len(a)),
            "actual_mean": float(a.mean()),
            "pred_mean": float(p.mean()),
            "actual_ratio_geom": float(np.exp(a.mean())),
            "pred_ratio_geom": float(np.exp(p.mean())),
            "rmse": rmse,
            "rmse_vs_zero": rmse_zero,
            "corr": corr,
        }
    return out


def main() -> None:
    ecfg = yaml.safe_load((EXP_DIR / "config.yaml").read_text(encoding="utf-8"))
    hcfg = C.load(ROOT / ecfg["base_config"])
    stake = policy.Stake.from_cfg(hcfg)
    evc = ecfg["evaluation"]
    dfc = ecfg["drift_fit"]
    cand = ecfg["candidates"]
    lo, hi = float(cand["odds_lo"]), float(cand["odds_hi"])

    preds = pd.read_parquet(ecfg["data"]["preds_final"])
    preds["date"] = pd.to_datetime(preds["date"])
    preds = stats._ensure_p_final(preds)

    dev_a, dev_b = pd.Timestamp(ecfg["split"]["dev"][0]), pd.Timestamp(ecfg["split"]["dev"][1])
    ho_a, ho_b = pd.Timestamp(ecfg["split"]["holdout"][0]), pd.Timestamp(ecfg["split"]["holdout"][1])

    results: dict = {
        "git_hash": git_hash(),
        "data_version": f"preds.parquet ({preds['date'].min():%Y-%m-%d}..{preds['date'].max():%Y-%m-%d}, {len(preds):,} rows)",
        "seed": int(evc["seed"]),
        "metrics": {},
    }

    # --- 1. offset=final (現行 preds.parquet) で trend=True / False を検証 ---
    for use_trend in dfc["trend_modes"]:
        mode_key = "trend_on" if use_trend else "trend_off"
        wf, fits = add_walkforward_drift(
            preds, [2021, 2022, 2023, 2024, 2025, 2026],
            edge_clip=tuple(dfc["edge_clip"]), ridge_l2=float(dfc["ridge_l2"]), use_trend=use_trend,
        )
        dev = wf[(wf["date"] >= dev_a) & (wf["date"] <= dev_b)].copy()
        ho = wf[(wf["date"] >= ho_a) & (wf["date"] <= ho_b)].copy()

        mode_res = {
            "fits": fits,
            "diagnostics": {"dev": drift_fit_diagnostics(dev), "holdout": drift_fit_diagnostics(ho)},
            "dev": {},
            "holdout": {},
        }

        def _rules(d: pd.DataFrame) -> list[tuple[str, np.ndarray, bool]]:
            band = (d["odds_m5"] >= lo) & (d["odds_m5"] < hi)
            base = band & (d["ev"] >= float(cand["baseline_ev_ge"]))
            items = [
                ("baseline_honmei", base.to_numpy(bool), False),
                ("baseline_sel_adj_stake", base.to_numpy(bool), True),
            ]
            for thr in cand["filter_ev_adj_thresholds"]:
                m = (base & (d["ev_adj"] >= float(thr))).to_numpy(bool)
                items.append((f"filter_ev_adj>={thr:.2f}_orig_stake", m, False))
                items.append((f"filter_ev_adj>={thr:.2f}_adj_stake", m, True))
            for thr in cand["replace_ev_adj_thresholds"]:
                m = (band & (d["ev_adj"] >= float(thr))).to_numpy(bool)
                items.append((f"replace_ev_adj>={thr:.2f}_orig_stake", m, False))
                items.append((f"replace_ev_adj>={thr:.2f}_adj_stake", m, True))
            return items

        for name, mask, use_adj in _rules(dev):
            mode_res["dev"][name] = eval_rule(dev, mask, stake, takeout=float(evc["win_takeout"]),
                                              use_adj_kelly=use_adj, n_boot=int(evc["n_boot"]), seed=int(evc["seed"]))
        for name, mask, use_adj in _rules(ho):
            mode_res["holdout"][name] = eval_rule(ho, mask, stake, takeout=float(evc["win_takeout"]),
                                                  use_adj_kelly=use_adj, n_boot=int(evc["n_boot"]), seed=int(evc["seed"]))
        results["metrics"][f"offset_final_{mode_key}"] = mode_res

    # --- 2. offset=m5 (2 分割 OOS) × drift ---
    m5_21 = pd.read_parquet(ecfg["data"]["preds_m5_2021"])
    m5_24 = pd.read_parquet(ecfg["data"]["preds_m5_202407"])
    m5 = pd.concat([m5_21, m5_24], ignore_index=True)
    m5["date"] = pd.to_datetime(m5["date"])
    m5 = stats._ensure_p_final(m5)
    # 2021, 2022 の drift 当てはめには 2019, 2020 のデータが必要なので 2023-2025 を dev（2021-2022 学習済）、2026 を holdout とする
    wf_m5, fits_m5 = add_walkforward_drift(
        m5, [2023, 2024, 2025, 2026],
        edge_clip=tuple(dfc["edge_clip"]), ridge_l2=float(dfc["ridge_l2"]), use_trend=True,
    )
    m5_dev = wf_m5[(wf_m5["date"] >= pd.Timestamp("2023-01-01")) & (wf_m5["date"] <= dev_b)].copy()
    m5_ho = wf_m5[(wf_m5["date"] >= ho_a) & (wf_m5["date"] <= ho_b)].copy()
    m5_res = {"fits": fits_m5, "dev_2023_2025": {}, "holdout_2026": {}}
    for sp_name, d in [("dev_2023_2025", m5_dev), ("holdout_2026", m5_ho)]:
        band = (d["odds_m5"] >= lo) & (d["odds_m5"] < hi)
        base_m5 = (band & (d["ev"] >= float(cand["baseline_ev_ge"]))).to_numpy(bool)
        m5_res[sp_name]["m5_baseline"] = eval_rule(d, base_m5, stake, takeout=float(evc["win_takeout"]),
                                                   use_adj_kelly=False, n_boot=int(evc["n_boot"]), seed=int(evc["seed"]))
        for thr in cand["m5_ev_adj_thresholds"]:
            m_rep = (band & (d["ev_adj"] >= float(thr))).to_numpy(bool)
            m5_res[sp_name][f"m5_replace_ev_adj>={thr:.2f}"] = eval_rule(
                d, m_rep, stake, takeout=float(evc["win_takeout"]),
                use_adj_kelly=True, n_boot=int(evc["n_boot"]), seed=int(evc["seed"]),
            )
    results["metrics"]["offset_m5_trend_on"] = m5_res

    # 比較参照として offset=final の 2023-2025 dev / 2026 holdout ベースラインも併記
    wf_fin_t, _ = add_walkforward_drift(
        preds, [2023, 2024, 2025, 2026],
        edge_clip=tuple(dfc["edge_clip"]), ridge_l2=float(dfc["ridge_l2"]), use_trend=True,
    )
    f23 = wf_fin_t[(wf_fin_t["date"] >= pd.Timestamp("2023-01-01")) & (wf_fin_t["date"] <= dev_b)]
    results["metrics"]["offset_final_2023_2025_ref"] = eval_rule(
        f23, f23["sel"].to_numpy(bool), stake, takeout=float(evc["win_takeout"]),
        use_adj_kelly=False, n_boot=int(evc["n_boot"]), seed=int(evc["seed"]),
    )

    out_path = EXP_DIR / "results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved {out_path}")

    # サマリ出力
    print("\n=== DRIFT DIAGNOSTICS (offset_final, trend_on) ===")
    for sp in ("dev", "holdout"):
        print(sp, json.dumps(results["metrics"]["offset_final_trend_on"]["diagnostics"][sp], ensure_ascii=False))
    for mode_key in ("offset_final_trend_on", "offset_final_trend_off"):
        print(f"\n=== {mode_key} (DEV 2021-2025 vs HOLDOUT 2026) ===")
        for name in results["metrics"][mode_key]["dev"]:
            d_fx = results["metrics"][mode_key]["dev"][name]["fixed"]
            d_vr = results["metrics"][mode_key]["dev"][name]["variable"]
            h_fx = results["metrics"][mode_key]["holdout"][name]["fixed"]
            h_vr = results["metrics"][mode_key]["holdout"][name]["variable"]
            if d_fx.get("bets", 0) == 0:
                continue
            print(f"{name:34s} | DEV: n={d_fx['bets']:4d} fx={d_fx['roi']*100:5.1f}% [{d_fx['roi_ci95'][0]*100:5.1f},{d_fx['roi_ci95'][1]*100:5.1f}] sh={d_fx['ann_sharpe']:.2f} dd={d_fx['max_drawdown_yen']:5d} vr={d_vr['roi']*100:5.1f}% | HO26: n={h_fx['bets']:3d} fx={h_fx['roi']*100:5.1f}% [{h_fx['roi_ci95'][0]*100:5.1f},{h_fx['roi_ci95'][1]*100:5.1f}] vr={h_vr['roi']*100:5.1f}%")
    print("\n=== offset_m5_trend_on (DEV 2023-2025 vs HOLDOUT 2026) ===")
    for name in results["metrics"]["offset_m5_trend_on"]["dev_2023_2025"]:
        d_fx = results["metrics"]["offset_m5_trend_on"]["dev_2023_2025"][name]["fixed"]
        h_fx = results["metrics"]["offset_m5_trend_on"]["holdout_2026"][name]["fixed"]
        if d_fx.get("bets", 0) == 0:
            continue
        print(f"{name:30s} | DEV23-25: n={d_fx['bets']:4d} fx={d_fx['roi']*100:5.1f}% [{d_fx['roi_ci95'][0]*100:5.1f},{d_fx['roi_ci95'][1]*100:5.1f}] sh={d_fx['ann_sharpe']:.2f} | HO26: n={h_fx['bets']:3d} fx={h_fx['roi']*100:5.1f}% [{h_fx['roi_ci95'][0]*100:5.1f},{h_fx['roi_ci95'][1]*100:5.1f}]")


if __name__ == "__main__":
    main()
