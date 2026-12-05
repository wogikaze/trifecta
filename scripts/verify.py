"""バックテスト、モデル比較、当日推論の整合性検証、年次キャリブレーションを実行する CLI。

    uv run python scripts/verify.py backtest 2026-01-01 2026-11-08        # バックテスト: WFN・WFK の回収率を算出（控除率と自己投票インパクト込み）
    uv run python scripts/verify.py compare-models <比較対象モデルディレクトリ> 2026-01-01 2026-11-08
                                                                         # 2 モデル間の f・p_nomkt・p_naive および選定買い目の差分を比較
    uv run python scripts/verify.py live 20261129 [--retro]              # 当日推論（台帳の preds）とオフライン再計算の予測差分を比較
    uv run python scripts/verify.py calibrate 2027                       # 2027 年用の mu_adj とオッズ下落モデル（drift）を推定

結果は標準出力へ JSON 形式で出力する。--out を指定するとファイルにも保存する。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from trifecta import backtest as BT
from trifecta import config as C
from trifecta import paths
from trifecta.policy import wfn as W


def _dump(obj, out: str | None) -> None:
    s = json.dumps(obj, ensure_ascii=False, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    print(s)
    if out:
        Path(out).write_text(s + "\n", encoding="utf-8")


def cmd_backtest(a, cfg):
    res = BT.run(cfg, a.date_from, a.date_to)
    bets = res.pop("_bets")
    if a.bets:
        bets.to_csv(a.bets, index=False)
    _dump(res, a.out)


def cmd_compare(a, cfg):
    mine = BT.predict_rows(cfg, a.date_from, a.date_to)
    ref = BT.predict_rows(cfg, a.date_from, a.date_to, model_dir=Path(a.other))
    j = mine.merge(ref, on=["race_key", "umaban"], suffixes=("", "_ref"), validate="1:1")
    out = {"n_rows": int(len(j))}
    for c in ("f", "p_nomkt", "p_naive"):
        d = (j[c] - j[f"{c}_ref"]).abs()
        out[c] = {"max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()), "corr": float(np.corrcoef(j[c], j[f"{c}_ref"])[0, 1])}
    sp = W.WFNSpec.from_cfg(cfg)
    rows = BT.win_rows(mine)
    s1 = BT.select_all(rows, sp)
    rows_ref = BT.win_rows(ref)
    s2 = BT.select_all(rows_ref, sp)
    k1 = set(zip(s1["race_key"], s1["umaban"]))
    k2 = set(zip(s2["race_key"], s2["umaban"]))
    out["wfn_selected"] = {"mine": len(k1), "other": len(k2), "both": len(k1 & k2)}
    _dump(out, a.out)


def cmd_live(a, cfg):
    root = paths.STATE / ("ledger_retro" if a.retro else "ledger") / a.date / "preds"
    fs = sorted(root.glob("*.parquet"))
    if not fs:
        raise SystemExit(f"{root} に preds ファイルが見つかりません")
    live = pl.concat([pl.read_parquet(f).select("race_key", pl.col("umaban").cast(pl.Int64), "f", "p_nomkt", "p_naive")
                      for f in fs]).to_pandas()
    d = f"{a.date[:4]}-{a.date[4:6]}-{a.date[6:]}"
    post = BT.predict_rows(cfg, d, d)
    j = live.merge(post, on=["race_key", "umaban"], suffixes=("_live", "_post"), how="inner")
    # p_* は対象馬の集合内で合計 1 に正規化してから比較する（当日推論は判断時刻の出走馬、事後計算は実際の出走馬）
    for c in ("p_nomkt", "p_naive"):
        for s in ("_live", "_post"):
            j[c + s] = j[c + s] / j.groupby("race_key")[c + s].transform("sum")
    out = {"date": a.date, "n_live_rows": int(len(live)), "n_matched": int(len(j)), "n_races": int(j["race_key"].nunique())}
    for c in ("f", "p_nomkt", "p_naive"):
        x = (j[f"{c}_live"] - j[f"{c}_post"]).abs()
        out[c] = {"max_abs_diff": float(x.max()), "mean_abs_diff": float(x.mean()),
                  "worst": j.loc[x.idxmax(), ["race_key", "umaban"]].astype(str).to_dict() if len(x) else None}
    _dump(out, a.out)


def cmd_calibrate(a, cfg):
    """対象年 year 用のパラメータを算出する。mu_adj は year - 1 年の候補から、drift は year - 2 および year - 1 年の勝ち馬から推定する。"""
    y = int(a.year)
    _dump({"for_year": y, "mu_adj": BT.calibrate_mu_adj(cfg, y - 1), "drift": BT.calibrate_drift(cfg, y)}, a.out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--out")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("backtest")
    s.add_argument("date_from")
    s.add_argument("date_to")
    s.add_argument("--bets", help="買い目一覧を CSV ファイルへ出力する")
    s = sub.add_parser("compare-models")
    s.add_argument("other")
    s.add_argument("date_from")
    s.add_argument("date_to")
    s = sub.add_parser("live")
    s.add_argument("date")
    s.add_argument("--retro", action="store_true")
    s = sub.add_parser("calibrate")
    s.add_argument("year")
    a = ap.parse_args()
    cfg = C.load(a.config)
    {"backtest": cmd_backtest, "compare-models": cmd_compare, "live": cmd_live, "calibrate": cmd_calibrate}[a.cmd](a, cfg)


if __name__ == "__main__":
    main()
