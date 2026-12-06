"""単勝本命モデルの過去の検証（ウォークフォワード）。

期間ごとに「その期間の始まりより前」のレースだけで種 4 本を学び直し、期間のレースを 6 分前の単勝オッズで判定する
（policy.select。当日と同じ関数）。払い戻しは確定単勝オッズ。期間は configs/honmei.yaml の backtest.periods。

出力（<PROCESSED>/derived/honmei/backtest/）:
    preds.parquet   全頭の f・p・見込み・買う印・金額（1 点 100 円のときの払い戻しと、資金に連動した金額）
    summary.json    期間・年ごとの点数・的中・回収率（1 点 100 円）・上位の的中を除いた回収率・資金の推移
学んだモデルは <MODELS>/honmei_bt/<期間の始まり>/ に残し、同じ期間はやり直さない（--retrain で作り直す）。
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .. import paths
from ..policy.payout import effective_pay
from . import dataset, policy, stats
from .model import Honmei, add_p_final, starts_of, train


def _periods(cfg: dict, start: str | None, end: str | None) -> list[tuple[str, str]]:
    ps = [(str(a), str(b)) for a, b in cfg["backtest"]["periods"]]
    return [(a, b) for a, b in ps if (start is None or a >= start) and (end is None or b <= end)]


def score_period(feat: pd.DataFrame, model: Honmei, pol: policy.Policy) -> pd.DataFrame:
    """6 分前と確定のオッズがそろい、勝ち馬が 1 頭のレースだけ。"""
    p = feat.sort_values(["race_id", "umaban"], kind="stable").copy()
    ok = p[["win_odds", "odds_m5"]].notna().all(axis=1) & (p["win_odds"] > 0)
    p = p[ok.groupby(p["race_id"]).transform("all") & (p.groupby("race_id")["win"].transform("sum") == 1)].reset_index(drop=True)
    p["f"] = model.predict_f(p)
    rows = []
    for (a, b) in zip(starts_of(p["race_id"]), list(starts_of(p["race_id"])[1:]) + [len(p)]):
        s = policy.select(p["f"].to_numpy()[a:b], p["odds_m5"].to_numpy()[a:b], pol)
        rows.append(pd.DataFrame({k: v for k, v in s.items()}))
    s = pd.concat(rows, ignore_index=True)
    for c in ["p_m5", "p", "ev", "sel"]:
        p[c] = s[c].to_numpy()
    return p


def simulate_stakes(bets: pd.DataFrame, stake: policy.Stake, takeout: float) -> pd.DataFrame:
    """発走順に資金を動かして金額を決める（1 開催日の上限・1 レースの上限込み）。払い戻しは自分の票を足したオッズ（payout.effective_pay）。"""
    b = bets.sort_values(["date", "start", "race_id", "umaban"], kind="stable").copy()
    pnl, yen_all, ret_all = 0.0, np.zeros(len(b)), np.zeros(len(b))
    spent, day = 0.0, None
    for _, idx in b.groupby(["date", "start", "race_id"], sort=False).indices.items():
        d = b["date"].iloc[idx[0]]
        if d != day:
            day, spent = d, 0.0
        room = stake.start_loss_limit + pnl
        yen = stake.race_stakes(b["ev"].to_numpy()[idx], b["odds_m5"].to_numpy()[idx], room=room, spent_today=spent)
        pay = np.where(b["win"].to_numpy()[idx] == 1, b["win_odds"].to_numpy()[idx], 0.0)
        eff = effective_pay(pay, yen, yen.sum(), b["pool_final"].to_numpy()[idx] * 100, 1, takeout)
        ret = np.floor(yen * eff / 10) * 10
        yen_all[idx], ret_all[idx] = yen, ret
        spent += yen.sum()
        pnl += ret.sum() - yen.sum()
    b["yen"], b["ret_yen"] = yen_all, ret_all
    return b


def _summary(g: pd.DataFrame) -> dict:
    ret = np.where(g["win"] == 1, g["win_odds"], 0.0)
    top = np.sort(ret)[::-1]
    n = len(g)
    return {"bets": n, "hits": int((ret > 0).sum()), "roi": float(ret.mean()) if n else None,
            "roi_wo_top20": float(top[20:].sum() / max(n - 20, 1)) if n > 20 else None,
            "mean_odds_m5": float(g["odds_m5"].mean()) if n else None,
            "yen": int(g["yen"].sum()) if "yen" in g else None, "ret_yen": int(g["ret_yen"].sum()) if "ret_yen" in g else None}


def run(cfg: dict, start: str | None = None, end: str | None = None, retrain: bool = False, log=print) -> dict:
    d = dataset.out_dir()
    feat = dataset.with_odds(pd.read_pickle(d / "features.pkl"), pd.read_pickle(d / "odds_win.pkl"),
                             pd.read_pickle(d / "odds_quinella.pkl"))
    win = pd.read_pickle(d / "odds_win.pkl")[["race_id", "umaban", "pool_final"]]
    feat = feat.merge(win, on=["race_id", "umaban"], how="left")
    info = pd.read_pickle(d / "race_info.pkl")[["race_id", "start"]]
    feat = feat.merge(info, on="race_id", how="left")
    pol, stake = policy.Policy.from_cfg(cfg), policy.Stake.from_cfg(cfg)
    out = []
    for a, b in _periods(cfg, start, end):
        mdir = paths.MODELS / "honmei_bt" / a.replace("-", "")
        if retrain or not (mdir / "meta.json").exists():
            train(feat, cfg, a, mdir, log=log, retrain=retrain)
        te = feat[(feat["date"] >= a) & (feat["date"] < b)]
        p = score_period(te, Honmei(mdir), pol)
        p["period"] = f"{a}〜{b}"
        out.append(p)
        bt = p[p["sel"]]
        r = np.where(bt["win"] == 1, bt["win_odds"], 0.0)
        log(f"{a}〜{b}: {len(bt):,} 点、的中 {int((r > 0).sum())}、回収率 {r.mean() * 100:.1f}%")
    p = pd.concat(out, ignore_index=True)
    p = add_p_final(p)
    bets = simulate_stakes(p[p["sel"]], stake, float(cfg["backtest"]["win_takeout"]))
    p = p.merge(bets[["race_id", "umaban", "yen", "ret_yen"]], on=["race_id", "umaban"], how="left")
    bd = dataset.out_dir() / "backtest"
    bd.mkdir(exist_ok=True)
    keep = ["date", "start", "race_id", "umaban", "period", "win", "win_odds", "odds_m5", "pool_final", "f", "p_m5", "p_final", "p", "ev", "sel", "yen", "ret_yen"]
    p[keep].to_parquet(bd / "preds.parquet", index=False)
    eval_res = stats.evaluate_preds(p[keep], cfg, simulate_fn=simulate_stakes)
    summary = {"all": _summary(bets),
               "by_period": {k: _summary(g) for k, g in bets.groupby("period")},
               "by_year": {str(k): _summary(g) for k, g in bets.groupby(bets["date"].dt.year)},
               "stats": eval_res}
    (bd / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def evaluate(cfg: dict, preds_path=None) -> dict:
    """既存の preds.parquet から再学習なしで統計評価を実行する。"""
    p = pd.read_parquet(preds_path or (dataset.out_dir() / "backtest" / "preds.parquet"))
    return stats.evaluate_preds(p, cfg, simulate_fn=simulate_stakes)


def report(summary: dict) -> str:
    if "stats" in summary:
        return stats.format_report(summary["stats"])
    lines = ["| 区分 | 点数 | 的中 | 回収率 | 上位 20 除く | 平均オッズ | 金額 | 払い戻し |", "|---|---:|---:|---:|---:|---:|---:|---:|"]

    def row(name: str, s: dict) -> str:
        pct = lambda x: f"{x * 100:.1f}%" if x is not None else "-"  # noqa: E731
        return (f"| {name} | {s['bets']:,} | {s['hits']:,} | {pct(s['roi'])} | {pct(s['roi_wo_top20'])} | "
                f"{s['mean_odds_m5']:.1f} | {s['yen']:,} | {s['ret_yen']:,} |")
    for k, s in summary["by_year"].items():
        lines.append(row(k, s))
    lines.append(row("合計", summary["all"]))
    return "\n".join(lines)
