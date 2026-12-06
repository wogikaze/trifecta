"""単勝本命モデル（configs/honmei.yaml、説明は docs/honmei.md）。

    uv run python scripts/honmei.py build [--end YYYY-MM-DD]          # 生データから学習用の表を作る（<PROCESSED>/derived/honmei/）
    uv run python scripts/honmei.py train [--end YYYY-MM-DD]          # 当日用のモデルを学ぶ（end より前の全レース、既定は全部）
    uv run python scripts/honmei.py backtest [--from D] [--to D]      # ウォークフォワードの過去の検証（backtest.periods）
    uv run python scripts/honmei.py evaluate [--preds PATH]           # 既存の preds.parquet から再学習なしで統計評価を算出
    uv run python scripts/honmei.py compare --from D --to D         # 単勝基本モデル（tansho_kihon）と同条件比較
    uv run python scripts/honmei.py decide 20261206                    # 開催当日の判定（発走 5 分 45 秒前、判定台帳へ書く。投票はしない）
    uv run python scripts/honmei.py decide 20261129 --retro            # 記録済みの開催日をやり直す（検証用の台帳へ）

投票は scripts/vote.py --config configs/honmei.yaml（判定台帳の HONMEI の買い目を、この設定の金額と上限で買う）。
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trifecta import config as C  # noqa: E402
from trifecta import paths  # noqa: E402

DEFAULT = paths.ROOT / "configs" / "honmei.yaml"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT))
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("build")
    s.add_argument("--end", help="この日より前のレースだけで作る（既定は全部）")
    s.add_argument("--only-features", action="store_true", help="前に作った成績・調教・オッズの表から特徴量だけ作り直す")
    s.add_argument("--keep-odds", action="store_true", help="時系列オッズの表がもうあれば作り直さない")
    s = sub.add_parser("train")
    s.add_argument("--end", help="この日より前のレースで学ぶ（既定は表の最後の日の翌日）")
    s = sub.add_parser("backtest")
    s.add_argument("--from", dest="start")
    s.add_argument("--to", dest="end")
    s.add_argument("--retrain", action="store_true")
    s = sub.add_parser("evaluate")
    s.add_argument("--preds", help="評価する preds.parquet のパス（既定は backtest/preds.parquet）")
    s.add_argument("--out", help="評価結果 JSON の保存先")
    s = sub.add_parser("compare")
    s.add_argument("--from", dest="start", required=True)
    s.add_argument("--to", dest="end", required=True)
    s.add_argument("--kihon-config", default=str(paths.ROOT / "configs" / "tansho_kihon.yaml"))
    s.add_argument("--preds", help="honmei の preds.parquet のパス")
    s.add_argument("--fit-naive-by-year", action="store_true", help="複数年比較時に naive モデルを年ごとに再学習する")
    s.add_argument("--out", help="比較結果 JSON の保存先")
    s = sub.add_parser("decide")
    s.add_argument("date")
    s.add_argument("--retro", action="store_true")
    s.add_argument("--races", help="やり直すレース（race_key をカンマ区切り）")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("honmei").info
    cfg = C.load(a.config)

    if a.cmd == "build":
        from trifecta.honmei import dataset
        dataset.build(cfg, end=a.end, only_features=a.only_features, keep_odds=a.keep_odds)
    elif a.cmd == "train":
        import pandas as pd

        from trifecta.honmei import dataset, model
        d = dataset.out_dir()
        feat = dataset.with_odds(pd.read_pickle(d / "features.pkl"), pd.read_pickle(d / "odds_win.pkl"),
                                 pd.read_pickle(d / "odds_quinella.pkl"))
        end = a.end or str((feat["date"].max() + pd.Timedelta(days=1)).date())
        meta = model.train(feat, cfg, end, C.model_dir(cfg), log=log)
        log(f"当日用のモデル: {meta['rows']:,} 行・{meta['races']:,} レース（〜{meta['last_date']}）→ {C.model_dir(cfg)}")
    elif a.cmd == "backtest":
        from trifecta.honmei import backtest
        print(backtest.report(backtest.run(cfg, a.start, a.end, a.retrain, log=log)))
    elif a.cmd == "evaluate":
        import json

        from trifecta.honmei import backtest, stats
        res = backtest.evaluate(cfg, a.preds)
        if a.out:
            Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(stats.format_report(res))
    elif a.cmd == "compare":
        import json

        from trifecta.honmei import compare
        kcfg = C.load(a.kihon_config)
        res = compare.compare_with_kihon(cfg, kcfg, a.start, a.end, preds_path=Path(a.preds) if a.preds else None,
                                         fit_naive_by_year=a.fit_naive_by_year)
        if a.out:
            Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=1))
    elif a.cmd == "decide":
        from trifecta.honmei import live
        live.main(cfg, a.date, retro=a.retro, races=a.races.split(",") if a.races else None, log=log)


if __name__ == "__main__":
    main()
