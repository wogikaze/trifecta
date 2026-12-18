"""帯分離なし × 両脚 drift（H_drift + K_all）および重複馬処理の検証スクリプト。"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from trifecta import config as C  # noqa: E402
from trifecta.honmei import policy  # noqa: E402
from trifecta.policy import wfk as K  # noqa: E402


def _load_parent_module():
    p = ROOT / "experiments" / "2026-12-07_wogikaze_portfolio-band-split" / "run.py"
    spec = importlib.util.spec_from_file_location("portfolio_band_split_run", p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def git_hash() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def subset_stats(df: pd.DataFrame, mask: np.ndarray, *, n_boot: int, seed: int, pb) -> dict:
    zero = np.zeros(len(df), bool)
    return pb.eval_fixed_portfolio(df, mask, zero, 1.0, 0.0, unit_yen=100.0, n_boot=n_boot, seed=seed)


def main() -> None:
    pb = _load_parent_module()
    ecfg = yaml.safe_load((EXP_DIR / "config.yaml").read_text(encoding="utf-8"))
    hcfg = C.load(ROOT / ecfg["base_configs"]["honmei"])
    kcfg = C.load(ROOT / ecfg["base_configs"]["kihon"])
    h_stake = policy.Stake.from_cfg(hcfg)
    k_spec = K.WFKSpec.from_cfg(kcfg)

    m, k_drifts = pb.build_aligned_frame(hcfg, kcfg)
    dev_a, dev_b = pd.Timestamp(ecfg["split"]["dev"][0]), pd.Timestamp(ecfg["split"]["dev"][1])
    ho_a, ho_b = pd.Timestamp(ecfg["split"]["holdout"][0]), pd.Timestamp(ecfg["split"]["holdout"][1])
    dev = m[(m["date"] >= dev_a) & (m["date"] <= dev_b)].copy()
    ho = m[(m["date"] >= ho_a) & (m["date"] <= ho_b)].copy()

    def _masks(d: pd.DataFrame) -> dict[str, np.ndarray]:
        band_h = (d["odds_m5"] >= 3.0) & (d["odds_m5"] < 10.0)
        h_dr = (band_h & (d["ev_adj"] >= 1.10)).to_numpy(bool)
        k_all = (d["k_f_adj"] > 0).to_numpy(bool)
        return {
            "H_drift": h_dr,
            "H_drift_dedup": h_dr & (~k_all),
            "K_all": k_all,
            "overlap_both": h_dr & k_all,
        }

    md, mh = _masks(dev), _masks(ho)
    evc = ecfg["evaluation"]
    n_boot, seed = int(evc["n_boot"]), int(evc["seed"])
    mu_adj_all = float(k_spec.mu_adj)

    pairs = [
        ("P4_allow_overlap__H_drift__K_all", "H_drift", "K_all"),
        ("P4_causal_dedup__H_drift_dedup__K_all", "H_drift_dedup", "K_all"),
    ]

    results = {
        "git_hash": git_hash(),
        "data_version": f"common races 2022-01-01..2026-11-30 ({m['race_key'].nunique():,} races, {len(m):,} rows)",
        "seed": seed,
        "cumulative_holdout_refs_in_issue9": 2,
        "metrics": {
            "overlap_consensus": {
                "dev": subset_stats(dev, md["overlap_both"], n_boot=n_boot, seed=seed, pb=pb),
                "holdout": subset_stats(ho, mh["overlap_both"], n_boot=n_boot, seed=seed, pb=pb),
            },
            "h_drift_only_non_overlap": {
                "dev": subset_stats(dev, md["H_drift_dedup"], n_boot=n_boot, seed=seed, pb=pb),
                "holdout": subset_stats(ho, mh["H_drift_dedup"], n_boot=n_boot, seed=seed, pb=pb),
            },
            "pairs": {},
        },
    }

    for pname, la, lb in pairs:
        opt = pb.compute_optimal_weights(dev, md[la], md[lb])
        overlap_dev = int((md[la] & md[lb]).sum())
        overlap_ho = int((mh[la] & mh[lb]).sum())

        fixed_res = {"dev": {}, "holdout": {}}
        ratio_grid = [(f"{r}:1", float(r), 1.0) for r in ecfg["fixed_allocation"]["ratios_a_to_b"]]
        ratio_grid.append((f"inv_vol({opt['inv_vol_ratio_a_to_b']:.2f}:1)", opt["inv_vol_ratio_a_to_b"], 1.0))
        ratio_grid.append((f"max_sharpe({opt['max_sharpe_ratio_a_to_b']:.2f}:1)", opt["max_sharpe_ratio_a_to_b"], 1.0))
        for rlabel, wa, wb in ratio_grid:
            fixed_res["dev"][rlabel] = pb.eval_fixed_portfolio(dev, md[la], md[lb], wa, wb, unit_yen=100.0, n_boot=n_boot, seed=seed)
            fixed_res["holdout"][rlabel] = pb.eval_fixed_portfolio(ho, mh[la], mh[lb], wa, wb, unit_yen=100.0, n_boot=n_boot, seed=seed)

        shared_res = {"dev": {}, "holdout": {}}
        for a in ecfg["shared_bankroll"]["alphas_honmei"]:
            key = f"alpha={a:.2f}"
            shared_res["dev"][key] = pb.simulate_shared_bankroll(
                dev, md[la], md[lb], float(a), h_stake=h_stake, k_spec=k_spec, k_drifts=k_drifts,
                mu_adj_b=mu_adj_all, ecfg=ecfg,
            )
            shared_res["holdout"][key] = pb.simulate_shared_bankroll(
                ho, mh[la], mh[lb], float(a), h_stake=h_stake, k_spec=k_spec, k_drifts=k_drifts,
                mu_adj_b=mu_adj_all, ecfg=ecfg,
            )

        results["metrics"]["pairs"][pname] = {
            "leg_a": la,
            "leg_b": lb,
            "overlap_dev": overlap_dev,
            "overlap_holdout": overlap_ho,
            "dev_stats": opt,
            "fixed": fixed_res,
            "shared_bankroll": shared_res,
        }

    out_path = EXP_DIR / "results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved {out_path}")

    ov = results["metrics"]["overlap_consensus"]
    no = results["metrics"]["h_drift_only_non_overlap"]
    print("\n=== OVERLAP SUBSET ANALYSIS (FIXED 100 YEN) ===")
    print(f"  consensus (H_drift & K_all) | DEV: n={ov['dev']['bets']:4d} hit={ov['dev']['hit_rate']*100:4.1f}% roi={ov['dev']['roi']*100:5.1f}% [{ov['dev']['roi_ci95'][0]*100:5.1f},{ov['dev']['roi_ci95'][1]*100:5.1f}] | HO26: n={ov['holdout']['bets']:3d} hit={ov['holdout']['hit_rate']*100:4.1f}% roi={ov['holdout']['roi']*100:5.1f}%")
    print(f"  H_drift only (non-overlap)  | DEV: n={no['dev']['bets']:4d} hit={no['dev']['hit_rate']*100:4.1f}% roi={no['dev']['roi']*100:5.1f}% [{no['dev']['roi_ci95'][0]*100:5.1f},{no['dev']['roi_ci95'][1]*100:5.1f}] | HO26: n={no['holdout']['bets']:3d} hit={no['holdout']['hit_rate']*100:4.1f}% roi={no['holdout']['roi']*100:5.1f}%")

    for pname, pr in results["metrics"]["pairs"].items():
        print(f"\n=== {pname} (overlap dev={pr['overlap_dev']}, ho={pr['overlap_holdout']}, corr={pr['dev_stats']['dev_daily_corr']:.3f}) ===")
        print("  [FIXED RATIOS]")
        for rl in pr["fixed"]["dev"]:
            dv, hv = pr["fixed"]["dev"][rl], pr["fixed"]["holdout"][rl]
            print(f"    {rl:22s} | DEV: roi={dv['roi']*100:5.1f}% [{dv['roi_ci95'][0]*100:5.1f},{dv['roi_ci95'][1]*100:5.1f}] sh={dv['ann_sharpe']:.2f} p/dd={dv['profit_over_dd']:.2f} lose={dv['losing_day_rate']*100:4.1f}% m+={dv['pos_month_rate']*100:4.1f}% shareA={dv['stake_share_a']*100:4.1f}% | HO26: roi={hv['roi']*100:5.1f}% sh={hv['ann_sharpe']:.2f} p/dd={hv['profit_over_dd']:.2f} lose={hv['losing_day_rate']*100:4.1f}%")
        print("  [SHARED BANKROLL 30,000 YEN]")
        for ak in pr["shared_bankroll"]["dev"]:
            dv, hv = pr["shared_bankroll"]["dev"][ak], pr["shared_bankroll"]["holdout"][ak]
            print(f"    {ak:12s} | DEV: st={dv['stake_yen']:9,} prof={dv['profit_yen']:+9,} roi={dv['roi']*100:5.1f}% [{dv['roi_ci95'][0]*100:5.1f},{dv['roi_ci95'][1]*100:5.1f}] sh={dv['ann_sharpe']:.2f} dd%={dv['max_drawdown_pct']*100:4.1f}% def={dv['max_deficit_from_start_yen']:+7,} m+={dv['pos_month_rate']*100:4.1f}% shareA={dv['stake_share_a']*100:4.1f}% | HO26: st={hv['stake_yen']:8,} prof={hv['profit_yen']:+8,} roi={hv['roi']*100:5.1f}% sh={hv['ann_sharpe']:.2f} dd%={hv['max_drawdown_pct']*100:4.1f}% def={hv['max_deficit_from_start_yen']:+7,}")


if __name__ == "__main__":
    main()
