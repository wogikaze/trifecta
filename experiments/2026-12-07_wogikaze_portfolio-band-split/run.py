"""オッズ帯分離ポートフォリオ（3〜10倍=honmei、10倍以上=tansho_kihon+drift）と金額配分比の検証スクリプト。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import yaml
from scipy import stats as sp_stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "2026-12-07_wogikaze_honmei-drift"))

import run as DR  # noqa: E402

from trifecta import backtest as KB  # noqa: E402
from trifecta import config as C  # noqa: E402
from trifecta import paths  # noqa: E402
from trifecta import train as KT  # noqa: E402
from trifecta.honmei import dataset, policy, source, stats  # noqa: E402
from trifecta.policy import payout as PY  # noqa: E402
from trifecta.policy import wfk as K  # noqa: E402
from trifecta.policy import wfn as W  # noqa: E402

EXP_DIR = Path(__file__).resolve().parent


def git_hash() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def build_aligned_frame(hcfg: dict, kcfg: dict) -> tuple[pd.DataFrame, dict]:
    """2022-01-01〜2026-11-30 の同一レース集合に両モデルの予測・walk-forward drift を結合する。"""
    hp = pd.read_parquet(dataset.out_dir() / "backtest" / "preds.parquet")
    hp["date"] = pd.to_datetime(hp["date"])
    hp = stats._ensure_p_final(hp)
    wf, _ = DR.add_walkforward_drift(hp, [2022, 2023, 2024, 2025, 2026], edge_clip=(-1.0, 1.5), ridge_l2=1.0, use_trend=False)
    wf["race_key"] = [source.race_key16(d, r) for d, r in zip(wf["date"], wf["race_id"])]
    wf["umaban"] = wf["umaban"].astype(np.int64)

    # tansho_kihon: 2020-2026 を単一パス推論（2022-2025 は年次 naive 再学習）
    pred_all = KB.predict_rows(kcfg, "2020-01-01", "2026-11-30")
    fv_all = pl.scan_parquet(paths.PROCESSED / "derived" / "features_v1.parquet")
    nf = json.loads((C.model_dir(kcfg) / "naive_features.json").read_text(encoding="utf-8"))
    for yr in [2022, 2023, 2024, 2025]:
        nv, _ = KT.fit_naive(kcfg, yr)
        idx = pred_all["date"].dt.year == yr
        rks = pred_all.loc[idx, "race_key"].unique().tolist()
        fv = (fv_all.filter(pl.col("race_key").is_in(rks)).select("race_key", "umaban", *nf).collect()
              .with_columns(pl.col("umaban").cast(pl.Int64)).to_pandas())
        fv["s"] = nv.predict(fv[nf].to_numpy(np.float32), num_threads=4)
        fv["pn"] = fv["s"] / fv.groupby("race_key")["s"].transform("sum")
        mp = fv.set_index(["race_key", "umaban"])["pn"]
        pred_all.loc[idx, "p_naive"] = pred_all.loc[idx].set_index(["race_key", "umaban"]).index.map(mp).to_numpy()

    krows = KB.win_rows(pred_all)
    fin = (pl.read_parquet(paths.PROCESSED / "odds_final.parquet", columns=["race_key", "umaban", "win_odds"])
           .select("race_key", pl.col("umaban").cast(pl.Int64), o_fin="win_odds").to_pandas())
    krows = krows.merge(fin, on=["race_key", "umaban"], how="left")

    sp = W.WFNSpec.from_cfg(kcfg)
    spec = K.WFKSpec.from_cfg(kcfg)
    p_l, po_l, sel_l = [], [], []
    for _, g in krows.groupby("race_key", sort=False):
        s = W.select(g["o10"].to_numpy(float), g["f"].to_numpy(float), g["p_nomkt"].to_numpy(float),
                     g["p_naive"].to_numpy(float), sp, unit_cut=True)
        p_l.append(s["p"])
        po_l.append(s["p_o"])
        sel_l.append(s["sel"])
    krows["p_k"] = np.concatenate(p_l)
    krows["po_k"] = np.concatenate(po_l)
    krows["sel_wfn"] = np.concatenate(sel_l)

    # 年次 walk-forward drift（2026 は設定の drift をそのまま使用）
    dc = kcfg["policy"]["wfk"]["drift_fit"]
    ec = dc["edge_clip"]
    krows["k_f_adj"] = 0.0
    k_drifts = {}
    for yr in [2022, 2023, 2024, 2025, 2026]:
        if yr == 2026:
            d_dict = kcfg["policy"]["wfk"]["drift"]
            ds = K.DriftStake.from_dict(d_dict)
        else:
            sub = krows[krows["date"].dt.year.isin([yr - 2, yr - 1])].copy()
            edge = np.clip(np.log(sub["p_k"].to_numpy(float)) - np.log(sub["po_k"].to_numpy(float)), ec[0], ec[1])
            lo = np.log(sub["o10"].to_numpy(float))
            lr = np.log(sub["o_fin"].to_numpy(float) / sub["o10"].to_numpy(float))
            tr = sub["hit"].to_numpy(bool) & np.isfinite(lr)
            X = np.column_stack([edge[tr], lo[tr], edge[tr] * lo[tr], lo[tr] ** 2])
            mu, sd = X.mean(0), X.std(0)
            sd[sd == 0] = 1.0
            Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
            beta = np.linalg.solve(Z.T @ Z + dc["ridge_l2"] * np.diag([0.0, 1, 1, 1, 1]), Z.T @ lr[tr])
            ym = pd.Series(lr[tr]).groupby(sub.loc[tr, "date"].dt.year.to_numpy()).mean().to_dict()
            trend = (yr - (yr - 1.5)) * (ym[yr - 1] - ym[yr - 2])
            d_dict = {"mu": mu.tolist(), "sd": sd.tolist(), "beta": beta.tolist(), "edge_clip": ec, "trend": float(trend)}
            ds = K.DriftStake.from_dict(d_dict)
        k_drifts[yr] = d_dict
        ks_y = K.WFKSpec(**{**spec.__dict__, "drift": ds})
        idx = krows["date"].dt.year == yr
        f_adj = K.kelly_adj(ks_y, krows.loc[idx, "p_k"], krows.loc[idx, "po_k"], krows.loc[idx, "o10"])
        krows.loc[idx, "k_f_adj"] = np.where(krows.loc[idx, "sel_wfn"].to_numpy(), f_adj, 0.0)

    krows22 = krows[krows["date"].dt.year >= 2022]
    common = sorted(set(wf["race_key"]) & set(krows22["race_key"]))
    hs = wf[wf["race_key"].isin(common)]
    ks = krows22[krows22["race_key"].isin(common)]
    m = hs.merge(
        ks[["race_key", "umaban", "post_at", "o10", "p_k", "po_k", "sel_wfn", "k_f_adj", "pay", "hit", "pool", "k_win"]],
        on=["race_key", "umaban"], how="inner",
    )
    hc, kc, mc = hs.groupby("race_key").size(), ks.groupby("race_key").size(), m.groupby("race_key").size()
    good = mc[(mc == hc.reindex(mc.index)) & (mc == kc.reindex(mc.index))].index
    m = m[m["race_key"].isin(good)].sort_values(["post_at", "race_key", "umaban"]).reset_index(drop=True)
    # 残レース数を付与
    n_rem = KB.schedule_counts("2022-01-01", "2026-11-30")
    m = m.merge(n_rem, on="race_key", how="left")
    return m, k_drifts


def portfolio_metrics(day_st: np.ndarray, day_ret: np.ndarray, day_labels: np.ndarray, *,
                      n_bets: int, n_hits: int, start_bank: float, n_boot: int, seed: int) -> dict:
    tot_st, tot_ret = float(day_st.sum()), float(day_ret.sum())
    if tot_st <= 0 or n_bets == 0:
        return {"bets": 0, "roi": None}
    roi = tot_ret / tot_st
    pnl = day_ret - day_st
    rng = np.random.default_rng(seed)
    boots = []
    for s0 in range(0, n_boot, 500):
        mm = min(500, n_boot - s0)
        ii = rng.integers(0, len(day_st), size=(mm, len(day_st)))
        den = day_st[ii].sum(axis=1)
        boots.append(np.where(den > 0, day_ret[ii].sum(axis=1) / den, np.nan))
    boot = np.concatenate(boots)
    valid = boot[np.isfinite(boot)]
    se = float(valid.std(ddof=1))
    z = (roi - 1.0) / se if se > 0 else float("nan")
    p_gt100 = float(sp_stats.norm.sf(z)) if np.isfinite(z) else float("nan")
    ci95 = [float(np.quantile(valid, 0.025)), float(np.quantile(valid, 0.975))]

    cum = np.cumsum(pnl)
    peak = np.maximum.accumulate(np.r_[0.0, cum])[1:]
    dd_yen = float((peak - cum).max())
    min_def = float(min(0.0, cum.min()))
    bank = start_bank + cum
    peak_b = np.maximum.accumulate(np.r_[start_bank, bank])[1:]
    dd_pct = float(((peak_b - bank) / np.maximum(peak_b, 1.0)).max())

    act = day_st > 0
    lose_days = int((pnl[act] < 0).sum())
    act_days = int(act.sum())
    ann_sharpe = float(pnl.mean() / pnl.std(ddof=1) * np.sqrt(104)) if pnl.std(ddof=1) > 0 else None

    # 月次プラス率
    months = pd.Series(pnl).groupby([s[:7] for s in day_labels]).sum()
    pos_months = int((months > 0).sum())
    tot_months = int(len(months))

    # 最大連敗開催日
    best_st = cur_st = 0
    for x in pnl[act] < 0:
        if x:
            cur_st += 1
            best_st = max(best_st, cur_st)
        else:
            cur_st = 0

    return {
        "bets": int(n_bets),
        "hits": int(n_hits),
        "hit_rate": float(n_hits / n_bets),
        "stake_yen": int(round(tot_st)),
        "return_yen": int(round(tot_ret)),
        "profit_yen": int(round(tot_ret - tot_st)),
        "final_bank_yen": int(round(start_bank + tot_ret - tot_st)),
        "roi": float(roi),
        "roi_ci95": ci95,
        "p_value_gt100": p_gt100,
        "ann_sharpe": ann_sharpe,
        "profit_over_dd": float((tot_ret - tot_st) / dd_yen) if dd_yen > 0 else None,
        "max_drawdown_yen": int(round(dd_yen)),
        "max_drawdown_pct": float(dd_pct),
        "max_deficit_from_start_yen": int(round(min_def)),
        "losing_days": lose_days,
        "bet_days": act_days,
        "losing_day_rate": float(lose_days / act_days) if act_days else None,
        "max_losing_day_streak": int(best_st),
        "pos_months": pos_months,
        "tot_months": tot_months,
        "pos_month_rate": float(pos_months / tot_months) if tot_months else None,
    }


def eval_fixed_portfolio(df: pd.DataFrame, mask_a: np.ndarray, mask_b: np.ndarray, w_a: float, w_b: float, *,
                         unit_yen: float, n_boot: int, seed: int) -> dict:
    days = np.sort(df["date"].dt.strftime("%Y-%m-%d").unique())
    d_col = df["date"].dt.strftime("%Y-%m-%d").to_numpy()

    def _leg(mask: np.ndarray, unit: float) -> tuple[np.ndarray, np.ndarray, int, int]:
        if unit <= 0 or not mask.any():
            return np.zeros(len(days)), np.zeros(len(days)), 0, 0
        s = df[mask]
        st = np.full(len(s), unit)
        ret = s["pay"].to_numpy(float) * unit
        ds = pd.Series(st).groupby(d_col[mask]).sum().reindex(days, fill_value=0.0).to_numpy()
        dr = pd.Series(ret).groupby(d_col[mask]).sum().reindex(days, fill_value=0.0).to_numpy()
        return ds, dr, int(len(s)), int(s["hit"].to_numpy(bool).sum())

    sa, ra, na, ha = _leg(mask_a, w_a * unit_yen)
    sb, rb, nb, hb = _leg(mask_b, w_b * unit_yen)
    res = portfolio_metrics(sa + sb, ra + rb, days, n_bets=na + nb, n_hits=ha + hb,
                            start_bank=30000.0, n_boot=n_boot, seed=seed)
    res["stake_share_a"] = float(sa.sum() / (sa.sum() + sb.sum())) if (sa.sum() + sb.sum()) > 0 else 0.0
    res["bets_a"], res["bets_b"] = na, nb
    return res


def simulate_shared_bankroll(df: pd.DataFrame, mask_a: np.ndarray, mask_b: np.ndarray, alpha: float, *,
                             h_stake: policy.Stake, k_spec: K.WFKSpec, k_drifts: dict, mu_adj_b: float,
                             ecfg: dict) -> dict:
    """共通資金 30,000 円から発走時刻順に 10 分前 (kihon) → 6 分前 (honmei) → 発走 +12 分 (精算) を実行する。"""
    sb_cfg = ecfg["shared_bankroll"]
    ev_cfg = ecfg["evaluation"]
    start_yen = float(sb_cfg["start_yen"])
    day_limit = float(sb_cfg["day_limit_yen"])
    h_race_lim = float(sb_cfg["honmei_race_limit_yen"])
    k_race_lim = float(sb_cfg["kihon_race_limit_yen"])
    takeout = float(ev_cfg["win_takeout"])
    unit = float(h_stake.unit)

    sub = df.assign(_a=mask_a, _b=mask_b)
    sub = sub[sub["_a"] | sub["_b"]].copy()
    days = np.sort(df["date"].dt.strftime("%Y-%m-%d").unique())
    if sub.empty:
        return {"bets": 0, "roi": None}

    # レースごとのイベントリスト: (time, kind, race_key)
    race_meta = sub.groupby("race_key", sort=False).first()[["date", "post_at", "n_rem"]].reset_index()
    race_groups = {rk: g for rk, g in sub.groupby("race_key", sort=False)}
    events: list[tuple[pd.Timestamp, int, str, str]] = []
    for _, r in race_meta.iterrows():
        rk, post = r["race_key"], r["post_at"]
        g = race_groups[rk]
        if (1.0 - alpha) > 0 and g["_b"].any():
            events.append((post - pd.Timedelta(minutes=sb_cfg["kihon_min_before_post"]), 1, "kihon", rk))
        if alpha > 0 and g["_a"].any():
            events.append((post - pd.Timedelta(minutes=sb_cfg["honmei_min_before_post"]), 2, "honmei", rk))
        events.append((post + pd.Timedelta(minutes=sb_cfg["result_min_after_post"]), 0, "settle", rk))
    events.sort(key=lambda x: (x[0], x[1], x[3]))

    settled = pending = 0.0
    cur_day = None
    spent_today = 0.0
    race_bets: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}  # rk -> {leg: (umaban_idx, yen)}
    day_st_map: dict[str, float] = {}
    day_ret_map: dict[str, float] = {}
    n_bets = n_hits = bets_a = bets_b = 0
    stake_a_tot = stake_b_tot = 0.0

    k_specs_by_yr = {
        yr: K.WFKSpec(lam=k_spec.lam, unit=k_spec.unit, pace=k_spec.pace, mu_adj=mu_adj_b,
                      drift=K.DriftStake.from_dict(d_dict), race_limit=k_race_lim, day_limit=day_limit,
                      start_loss_limit=start_yen)
        for yr, d_dict in k_drifts.items()
    }

    for ts, _, kind, rk in events:
        g = race_groups[rk]
        d_str = g["date"].iloc[0].strftime("%Y-%m-%d")
        if kind != "settle" and d_str != cur_day:
            cur_day, spent_today = d_str, 0.0
        room = start_yen + settled - pending

        if kind == "kihon":
            gb = g[g["_b"]]
            yr = int(gb["date"].iloc[0].year)
            n_rem = int(gb["n_rem"].iloc[0]) if pd.notna(gb["n_rem"].iloc[0]) else 1
            room_b = (1.0 - alpha) * max(room, 0.0)
            left = max(day_limit - spent_today, 0.0)
            if room_b > 0 and left >= unit and room >= unit:
                ks_y = k_specs_by_yr[yr]
                # 割当資金 room_b に対して WFK を計算し、共有残枠 left と実 room でキャップ
                f_adj = gb["k_f_adj"].to_numpy(float)
                fac = 1.0
                expected = max(n_rem, 1) * ks_y.mu_adj * ks_y.lam * room_b
                if expected > 0:
                    fac = min(1.0, ks_y.pace * (left * (1.0 - alpha) if alpha > 0 else left) / expected)
                yen = np.floor(ks_y.lam * f_adj * room_b * fac / unit + 0.5) * unit
                for cap in (k_race_lim, left, room):
                    tot = yen.sum()
                    if tot > cap:
                        yen = np.floor(yen * (cap / tot) / unit) * unit
                tot = float(yen.sum())
                if tot > 0 and settled - pending - tot >= -start_yen:
                    race_bets.setdefault(rk, {})["kihon"] = (gb.index.to_numpy(), yen)
                    spent_today += tot
                    pending += tot
                    stake_b_tot += tot
                    bets_b += int((yen > 0).sum())

        elif kind == "honmei":
            ga = g[g["_a"]]
            left = max(day_limit - spent_today, 0.0)
            if alpha > 0 and left >= unit and room >= unit:
                # 割当比率 alpha のケリー基準（下限は初期割当 alpha * start_yen）
                ev = ga["ev"].to_numpy(float)
                od = ga["odds_m5"].to_numpy(float)
                k = np.maximum(ev - 1.0, 0.0) / (od - 1.0)
                scale = h_stake.stake_frac * max(alpha * start_yen, alpha * room)
                yen = np.where(k > 0, np.maximum(np.round(scale * k / unit) * unit, unit), 0.0)
                if yen.sum() > h_race_lim:
                    yen = np.where(yen > 0, np.maximum(np.floor(yen * h_race_lim / yen.sum() / unit) * unit, unit), 0.0)
                    for i in np.argsort(k):
                        if yen.sum() <= h_race_lim:
                            break
                        yen[i] = 0.0
                cap_now = min(left, room)
                if yen.sum() > cap_now:
                    keep = np.zeros_like(yen)
                    for i in np.argsort(-k):
                        if yen[i] <= cap_now - keep.sum():
                            keep[i] = yen[i]
                    yen = keep
                tot = float(yen.sum())
                if tot > 0 and settled - pending - tot >= -start_yen:
                    race_bets.setdefault(rk, {})["honmei"] = (ga.index.to_numpy(), yen)
                    spent_today += tot
                    pending += tot
                    stake_a_tot += tot
                    bets_a += int((yen > 0).sum())

        elif kind == "settle":
            rb = race_bets.pop(rk, None)
            if not rb:
                continue
            # 同一レース・同一馬の両脚合算で自己投票インパクトを精算
            horse_yen: dict[int, float] = {}
            leg_bets = 0
            leg_hits = 0
            for leg_idx, leg_yen in rb.values():
                for idx_i, y_i in zip(leg_idx, leg_yen):
                    if y_i > 0:
                        ii = int(idx_i)
                        horse_yen[ii] = horse_yen.get(ii, 0.0) + float(y_i)
                        leg_bets += 1
                        if bool(df.at[ii, "hit"]):
                            leg_hits += 1
            if not horse_yen:
                continue
            idxs = np.fromiter(horse_yen.keys(), dtype=np.int64)
            yens = np.fromiter(horse_yen.values(), dtype=float)
            rows_r = df.loc[idxs]
            S = float(yens.sum())
            pay = rows_r["pay"].to_numpy(float)
            pool_yen = rows_r["pool"].to_numpy(float)
            k_win = rows_r["k_win"].to_numpy(float)
            eff = PY.effective_pay(pay, yens, np.full(len(yens), S), pool_yen, k_win, np.full(len(yens), takeout))
            ret = np.floor(yens * eff / 10.0) * 10.0
            ret_tot = float(ret.sum())
            settled += ret_tot - S
            pending -= S
            n_bets += leg_bets
            n_hits += leg_hits
            day_st_map[d_str] = day_st_map.get(d_str, 0.0) + S
            day_ret_map[d_str] = day_ret_map.get(d_str, 0.0) + ret_tot

    assert abs(pending) < 1e-6, f"Unsettled pending stake: {pending}"

    day_st = np.array([day_st_map.get(d, 0.0) for d in days])
    day_ret = np.array([day_ret_map.get(d, 0.0) for d in days])
    res = portfolio_metrics(day_st, day_ret, days, n_bets=n_bets, n_hits=n_hits,
                            start_bank=start_yen, n_boot=int(ev_cfg["n_boot"]), seed=int(ev_cfg["seed"]))
    tot_ab = stake_a_tot + stake_b_tot
    res["alpha_honmei"] = float(alpha)
    res["stake_share_a"] = float(stake_a_tot / tot_ab) if tot_ab > 0 else 0.0
    res["bets_a"], res["bets_b"] = int(bets_a), int(bets_b)
    return res


def compute_optimal_weights(df_dev: pd.DataFrame, mask_a: np.ndarray, mask_b: np.ndarray) -> dict:
    """開発期間の日次損益（各 100 円/点）から逆分散比・平均分散シャープ最大比・リスクパリティ α を算出する。"""
    days = np.sort(df_dev["date"].dt.strftime("%Y-%m-%d").unique())
    d_col = df_dev["date"].dt.strftime("%Y-%m-%d").to_numpy()

    def _day_pnl(mask: np.ndarray) -> np.ndarray:
        s = df_dev[mask]
        pnl = s["pay"].to_numpy(float) * 100.0 - 100.0
        return pd.Series(pnl).groupby(d_col[mask]).sum().reindex(days, fill_value=0.0).to_numpy()

    pa, pb = _day_pnl(mask_a), _day_pnl(mask_b)
    sa, sb = float(pa.std(ddof=1)), float(pb.std(ddof=1))
    corr = float(np.corrcoef(pa, pb)[0, 1]) if sa > 0 and sb > 0 else 0.0
    # 固定ベット: 日次ボラを揃える w_a / w_b = sb / sa
    inv_vol_ratio = sb / sa if sa > 0 else 1.0
    # 平均分散最適 w* ∝ Σ^{-1} μ（非負クリップ、w_b = 1 基準に正規化）
    mu = np.array([pa.mean(), pb.mean()])
    cov = np.cov(np.vstack([pa, pb]), ddof=1)
    w_mv = np.linalg.solve(cov, mu)
    w_mv = np.maximum(w_mv, 0.0)
    mv_ratio = float(w_mv[0] / w_mv[1]) if w_mv[1] > 0 else inv_vol_ratio
    return {
        "dev_daily_std_a_100": sa,
        "dev_daily_std_b_100": sb,
        "dev_daily_mean_a_100": float(pa.mean()),
        "dev_daily_mean_b_100": float(pb.mean()),
        "dev_daily_corr": corr,
        "inv_vol_ratio_a_to_b": float(inv_vol_ratio),
        "max_sharpe_ratio_a_to_b": float(mv_ratio),
    }


def main() -> None:
    ecfg = yaml.safe_load((EXP_DIR / "config.yaml").read_text(encoding="utf-8"))
    hcfg = C.load(ROOT / ecfg["base_configs"]["honmei"])
    kcfg = C.load(ROOT / ecfg["base_configs"]["kihon"])
    h_stake = policy.Stake.from_cfg(hcfg)
    k_spec = K.WFKSpec.from_cfg(kcfg)

    m, k_drifts = build_aligned_frame(hcfg, kcfg)
    dev_a, dev_b = pd.Timestamp(ecfg["split"]["dev"][0]), pd.Timestamp(ecfg["split"]["dev"][1])
    ho_a, ho_b = pd.Timestamp(ecfg["split"]["holdout"][0]), pd.Timestamp(ecfg["split"]["holdout"][1])
    dev = m[(m["date"] >= dev_a) & (m["date"] <= dev_b)].copy()
    ho = m[(m["date"] >= ho_a) & (m["date"] <= ho_b)].copy()

    def _masks(d: pd.DataFrame) -> dict[str, np.ndarray]:
        band_h = (d["odds_m5"] >= 3.0) & (d["odds_m5"] < 10.0)
        k_dr = (d["k_f_adj"] > 0)
        return {
            "H_orig": (band_h & (d["ev"] >= 1.20)).to_numpy(bool),
            "H_drift": (band_h & (d["ev_adj"] >= 1.10)).to_numpy(bool),
            "K_10plus": (k_dr & (d["o10"] >= 10.0)).to_numpy(bool),
            "K_20plus": (k_dr & (d["o10"] >= 20.0)).to_numpy(bool),
            "K_all": k_dr.to_numpy(bool),
        }

    md, mh = _masks(dev), _masks(ho)
    evc = ecfg["evaluation"]
    n_boot, seed = int(evc["n_boot"]), int(evc["seed"])

    # 脚ごとの mu_adj を開発期間（2022-2025）のレースあたり k_f_adj 和から算出（10倍以上・20倍以上のペーシング整合用）
    dev_races = int(dev["race_key"].nunique())
    mu_adj_map = {
        "K_all": float(k_spec.mu_adj),
        "K_10plus": float(dev.loc[md["K_10plus"], "k_f_adj"].sum() / dev_races),
        "K_20plus": float(dev.loc[md["K_20plus"], "k_f_adj"].sum() / dev_races),
    }

    pairs = [
        ("P1_honmei_orig__kihon_10plus", "H_orig", "K_10plus"),
        ("P2_honmei_drift__kihon_10plus", "H_drift", "K_10plus"),
        ("P3_honmei_drift__kihon_20plus", "H_drift", "K_20plus"),
        ("P0_nosplit_honmei_orig__kihon_all", "H_orig", "K_all"),
    ]

    results = {
        "git_hash": git_hash(),
        "data_version": f"common races 2022-01-01..2026-11-30 ({m['race_key'].nunique():,} races, {len(m):,} rows)",
        "seed": seed,
        "mu_adj_by_leg": mu_adj_map,
        "metrics": {"solo": {}, "pairs": {}},
    }

    # 単独ベースライン（固定 100 円）
    for leg in ["H_orig", "H_drift", "K_10plus", "K_20plus", "K_all"]:
        zero_d, zero_h = np.zeros(len(dev), bool), np.zeros(len(ho), bool)
        results["metrics"]["solo"][leg] = {
            "dev": eval_fixed_portfolio(dev, md[leg], zero_d, 1.0, 0.0, unit_yen=100.0, n_boot=n_boot, seed=seed),
            "holdout": eval_fixed_portfolio(ho, mh[leg], zero_h, 1.0, 0.0, unit_yen=100.0, n_boot=n_boot, seed=seed),
        }

    # ペアごとの固定配分＋共有資金 3 万円変動配分
    for pname, la, lb in pairs:
        opt = compute_optimal_weights(dev, md[la], md[lb])
        overlap_dev = int((md[la] & md[lb]).sum())
        overlap_ho = int((mh[la] & mh[lb]).sum())

        fixed_res = {"dev": {}, "holdout": {}}
        ratio_grid = [(f"{r}:1", float(r), 1.0) for r in ecfg["fixed_allocation"]["ratios_a_to_b"]]
        ratio_grid.append((f"inv_vol({opt['inv_vol_ratio_a_to_b']:.2f}:1)", opt["inv_vol_ratio_a_to_b"], 1.0))
        ratio_grid.append((f"max_sharpe({opt['max_sharpe_ratio_a_to_b']:.2f}:1)", opt["max_sharpe_ratio_a_to_b"], 1.0))
        for rlabel, wa, wb in ratio_grid:
            fixed_res["dev"][rlabel] = eval_fixed_portfolio(dev, md[la], md[lb], wa, wb, unit_yen=100.0, n_boot=n_boot, seed=seed)
            fixed_res["holdout"][rlabel] = eval_fixed_portfolio(ho, mh[la], mh[lb], wa, wb, unit_yen=100.0, n_boot=n_boot, seed=seed)

        shared_res = {"dev": {}, "holdout": {}}
        for a in ecfg["shared_bankroll"]["alphas_honmei"]:
            key = f"alpha={a:.2f}"
            shared_res["dev"][key] = simulate_shared_bankroll(
                dev, md[la], md[lb], float(a), h_stake=h_stake, k_spec=k_spec, k_drifts=k_drifts,
                mu_adj_b=mu_adj_map[lb], ecfg=ecfg,
            )
            shared_res["holdout"][key] = simulate_shared_bankroll(
                ho, mh[la], mh[lb], float(a), h_stake=h_stake, k_spec=k_spec, k_drifts=k_drifts,
                mu_adj_b=mu_adj_map[lb], ecfg=ecfg,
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

    # サマリ出力
    print("\n=== SOLO LEGS (FIXED 100 YEN) ===")
    for leg, d in results["metrics"]["solo"].items():
        dv, hv = d["dev"], d["holdout"]
        print(f"  {leg:10s} | DEV: n={dv['bets']:4d} roi={dv['roi']*100:5.1f}% [{dv['roi_ci95'][0]*100:5.1f},{dv['roi_ci95'][1]*100:5.1f}] sh={dv['ann_sharpe']:.2f} dd={dv['max_drawdown_yen']:6,} lose={dv['losing_day_rate']*100:4.1f}% m+={dv['pos_month_rate']*100:4.1f}% | HO26: n={hv['bets']:4d} roi={hv['roi']*100:5.1f}% sh={hv['ann_sharpe']:.2f} dd={hv['max_drawdown_yen']:6,}")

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
