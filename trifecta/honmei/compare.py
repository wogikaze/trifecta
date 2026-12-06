"""単勝本命モデル（honmei）と単勝基本モデル（tansho_kihon）の同条件比較。

同一期間・同一レース集合で以下を算出する:
- 勝率予測精度（LogLoss・Brier・ECE、10 分前 / 6 分前 / 確定市場との ΔLogLoss）
- 均等 100 円ベットでの回収率・開催日 95% CI・p 値・最大 DD・最大連敗
- 各モデル固有の変動ベット（開始資金 3 万円）での成績
- 購入対象の重複率（Jaccard・重複/単独の回収率）と開催日別損益の相関係数
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from .. import backtest as KB
from .. import evaluate as E
from ..policy import wfk as K
from ..policy import wfn as W
from . import backtest as HB
from . import dataset, policy, source, stats


def _kihon_rows(kihon_cfg: dict, date_from: str, date_to: str, model_dir: Path | None = None,
                fit_naive_by_year: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """tansho_kihon の全頭予測（p, p_o）・WFN 選定・WFK 変動ベット結果を返す。"""
    from .. import train as KT

    if fit_naive_by_year:
        y0, y1 = pd.Timestamp(date_from).year, pd.Timestamp(date_to).year
        parts = []
        for yr in range(y0, y1 + 1):
            a = max(pd.Timestamp(date_from), pd.Timestamp(f"{yr}-01-01")).strftime("%Y-%m-%d")
            b = min(pd.Timestamp(date_to), pd.Timestamp(f"{yr}-12-31")).strftime("%Y-%m-%d")
            if a > b:
                continue
            nv, _ = KT.fit_naive(kihon_cfg, yr)
            parts.append(KB.predict_rows(kihon_cfg, a, b, model_dir=model_dir, naive=nv))
        pred = pd.concat(parts, ignore_index=True)
    else:
        pred = KB.predict_rows(kihon_cfg, date_from, date_to, model_dir=model_dir)
    rows = KB.win_rows(pred)
    sp = W.WFNSpec.from_cfg(kihon_cfg)
    p_list, po_list, sel_list, ev_list, st_list = [], [], [], [], []
    for _, g in rows.groupby("race_key", sort=False):
        s = W.select(g["o10"].to_numpy(float), g["f"].to_numpy(float), g["p_nomkt"].to_numpy(float),
                     g["p_naive"].to_numpy(float), sp, unit_cut=True)
        p_list.append(s["p"])
        po_list.append(s["p_o"])
        sel_list.append(s["sel"])
        ev_list.append(s["ev"])
        st_list.append(s["stake_wfn"])
    rows["p_kihon"] = np.concatenate(p_list)
    rows["p_10"] = np.concatenate(po_list)
    rows["sel_kihon"] = np.concatenate(sel_list)
    rows["ev_kihon"] = np.concatenate(ev_list)
    rows["stake_wfn"] = np.concatenate(st_list)
    sel = rows[rows["sel_kihon"]].copy()
    bc = kihon_cfg["backtest"]
    spec = K.WFKSpec.from_cfg(kihon_cfg)
    wfk_df, wfk_info = KB.simulate_wfk(sel.rename(columns={"p_kihon": "p", "p_10": "p_o"}), spec,
                                       bc["decision_min_before_post"], bc["result_min_after_post"],
                                       KB.schedule_counts(date_from, date_to), bc["win_takeout"])
    return rows, wfk_df, wfk_info


def _flat_metrics(df: pd.DataFrame, sel_col: str, all_days: np.ndarray, n_boot: int, seed: int) -> dict:
    sub = df[df[sel_col]].copy()
    if sub.empty:
        return {"bets": 0, "hits": 0, "roi": None}
    sub["sel"] = True
    return stats.betting_metrics(sub, all_days=all_days, n_boot=n_boot, seed=seed)


def _daily_corr(day_a: pd.Series, day_b: pd.Series) -> dict:
    if len(day_a) < 3 or day_a.std() == 0 or day_b.std() == 0:
        return {"pearson": None, "pearson_p": None, "spearman": None, "spearman_p": None, "n_days": int(len(day_a))}
    r_p, p_p = sp_stats.pearsonr(day_a, day_b)
    r_s, p_s = sp_stats.spearmanr(day_a, day_b)
    return {"pearson": float(r_p), "pearson_p": float(p_p), "spearman": float(r_s), "spearman_p": float(p_s), "n_days": int(len(day_a))}


def compare_with_kihon(honmei_cfg: dict, kihon_cfg: dict, date_from: str, date_to: str,
                       preds_path: Path | None = None, kihon_model_dir: Path | None = None,
                       fit_naive_by_year: bool = False) -> dict:
    """honmei と tansho_kihon を [date_from, date_to]（両端含む）の同一レース集合で比較する。"""
    hp = pd.read_parquet(preds_path or (dataset.out_dir() / "backtest" / "preds.parquet"))
    hp["date"] = pd.to_datetime(hp["date"])
    hp = hp[(hp["date"] >= pd.Timestamp(date_from)) & (hp["date"] <= pd.Timestamp(date_to))].copy()
    hp = stats._ensure_p_final(hp)
    hp["race_key"] = [source.race_key16(d, r) for d, r in zip(hp["date"], hp["race_id"])]
    hp["umaban"] = hp["umaban"].astype(np.int64)

    krows, kwfk, kwfk_info = _kihon_rows(kihon_cfg, date_from, date_to, model_dir=kihon_model_dir,
                                         fit_naive_by_year=fit_naive_by_year)
    common_races = sorted(set(hp["race_key"]) & set(krows["race_key"]))
    h_sub = hp[hp["race_key"].isin(common_races)].copy()
    k_sub = krows[krows["race_key"].isin(common_races)].copy()
    m = h_sub.merge(k_sub[["race_key", "umaban", "o10", "p_10", "p_kihon", "sel_kihon", "ev_kihon", "pay", "hit"]],
                    on=["race_key", "umaban"], how="inner")
    # 両モデルで頭数が完全にそろうレースだけを比較対象にする
    h_cnt = h_sub.groupby("race_key").size()
    k_cnt = k_sub.groupby("race_key").size()
    m_cnt = m.groupby("race_key").size()
    good_races = m_cnt[(m_cnt == h_cnt.reindex(m_cnt.index)) & (m_cnt == k_cnt.reindex(m_cnt.index))].index
    m = m[m["race_key"].isin(good_races)].sort_values(["date", "race_key", "umaban"]).reset_index(drop=True)

    bc = honmei_cfg["backtest"]
    n_boot, seed = int(bc.get("n_boot", 10000)), int(bc.get("seed", 0))
    m["_day"] = m["date"].dt.strftime("%Y-%m-%d")
    all_days = np.unique(m["_day"].to_numpy())

    # 1. 勝率予測精度（同一レース集合）
    prob = {
        "n_races": int(m["race_key"].nunique()),
        "n_days": int(len(all_days)),
        "n_horses": int(len(m)),
        "honmei": E.summary(m, "p", y="win", race="race_key", bins=10),
        "kihon": E.summary(m, "p_kihon", y="win", race="race_key", bins=10),
        "m5": E.summary(m, "p_m5", y="win", race="race_key", bins=10),
        "m10": E.summary(m, "p_10", y="win", race="race_key", bins=10),
        "final": E.summary(m, "p_final", y="win", race="race_key", bins=10),
        "honmei_vs_kihon": E.delta_logloss(m, "p", "p_kihon", y="win", race="race_key", cluster="_day", n_boot=n_boot, seed=seed),
        "honmei_vs_m5": E.delta_logloss(m, "p", "p_m5", y="win", race="race_key", cluster="_day", n_boot=n_boot, seed=seed + 1),
        "kihon_vs_m10": E.delta_logloss(m, "p_kihon", "p_10", y="win", race="race_key", cluster="_day", n_boot=n_boot, seed=seed + 2),
        "honmei_vs_final": E.delta_logloss(m, "p", "p_final", y="win", race="race_key", cluster="_day", n_boot=n_boot, seed=seed + 3),
        "kihon_vs_final": E.delta_logloss(m, "p_kihon", "p_final", y="win", race="race_key", cluster="_day", n_boot=n_boot, seed=seed + 4),
    }

    # 2. 均等 100 円ベット（同一レース集合・同一精算）
    m["sel_both"] = m["sel"] & m["sel_kihon"]
    m["sel_honmei_only"] = m["sel"] & ~m["sel_kihon"]
    m["sel_kihon_only"] = ~m["sel"] & m["sel_kihon"]
    flat = {
        "honmei": _flat_metrics(m, "sel", all_days, n_boot, seed + 10),
        "kihon": _flat_metrics(m, "sel_kihon", all_days, n_boot, seed + 11),
        "both": _flat_metrics(m, "sel_both", all_days, n_boot, seed + 12),
        "honmei_only": _flat_metrics(m, "sel_honmei_only", all_days, n_boot, seed + 13),
        "kihon_only": _flat_metrics(m, "sel_kihon_only", all_days, n_boot, seed + 14),
    }

    # 併用ポートフォリオ（両モデルとも 1 点 100 円ずつ、重複馬は 200 円）
    comb_rows = pd.concat([m[m["sel"]], m[m["sel_kihon"]]], ignore_index=True)
    comb_rows["sel"] = True
    flat["combined_100each"] = stats.betting_metrics(comb_rows, all_days=all_days, n_boot=n_boot, seed=seed + 15)

    # 重複率
    n_h, n_k, n_b = int(m["sel"].sum()), int(m["sel_kihon"].sum()), int(m["sel_both"].sum())
    union = n_h + n_k - n_b
    overlap = {
        "honmei_bets": n_h,
        "kihon_bets": n_k,
        "both_bets": n_b,
        "honmei_only": n_h - n_b,
        "kihon_only": n_k - n_b,
        "jaccard": float(n_b / union) if union else 0.0,
        "overlap_of_honmei": float(n_b / n_h) if n_h else 0.0,
        "overlap_of_kihon": float(n_b / n_k) if n_k else 0.0,
    }

    # 3. 固有の変動ベット（同期間の開始資金 3 万円）
    h_stake = policy.Stake.from_cfg(honmei_cfg)
    h_var = HB.simulate_stakes(m[m["sel"]], h_stake, float(bc["win_takeout"]))
    k_var = kwfk[kwfk["race_key"].isin(good_races)].copy()
    k_var["win"] = k_var["hit"].astype(int)
    k_var["odds_m5"] = k_var["o10"]
    var = {
        "honmei": stats.betting_metrics(h_var, stake_col="yen", ret_col="ret_yen", all_days=all_days,
                                        n_boot=n_boot, seed=seed + 20, start_bank=float(honmei_cfg["limits"]["start_loss_yen"])),
        "kihon_wfk": stats.betting_metrics(k_var, stake_col="stake_wfk", ret_col="ret_wfk", all_days=all_days,
                                           n_boot=n_boot, seed=seed + 21, start_bank=float(kihon_cfg["limits"]["start_loss_yen"])),
        "kihon_wfk_info": kwfk_info,
    }

    # 4. 開催日別損益の相関係数
    def _day_pnl(sub_df: pd.DataFrame, st_col: str | None = None, ret_col: str | None = None) -> pd.Series:
        if sub_df.empty:
            return pd.Series(0.0, index=all_days)
        if st_col is None:
            pnl = np.where(sub_df["win"] == 1, sub_df["win_odds"] * 100.0, 0.0) - 100.0
        else:
            pnl = sub_df[ret_col].fillna(0.0).to_numpy(float) - sub_df[st_col].fillna(0.0).to_numpy(float)
        d = pd.to_datetime(sub_df["date"]).dt.strftime("%Y-%m-%d")
        return pd.Series(pnl).groupby(d.to_numpy()).sum().reindex(all_days, fill_value=0.0)

    corr = {
        "flat_daily_pnl": _daily_corr(_day_pnl(m[m["sel"]]), _day_pnl(m[m["sel_kihon"]])),
        "variable_daily_pnl": _daily_corr(_day_pnl(h_var, "yen", "ret_yen"), _day_pnl(k_var, "stake_wfk", "ret_wfk")),
    }
    return {"period": [date_from, date_to], "prob": prob, "flat": flat, "variable": var, "overlap": overlap, "corr": corr}
