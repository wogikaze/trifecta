"""組の確率の部品（F）と 馬連P・枠連振替・枠連P（configs/pairs.yaml、説明は docs/pairs.md）。

先に単勝本命モデルの表と過去の検証を作っておく（scripts/honmei.py build → backtest）。勝率はその予想を使う。

    uv run python scripts/pairs.py build                 # 6 分前の馬連・枠連オッズと払い戻し（<PROCESSED>/derived/pairs/）
    uv run python scripts/pairs.py topk [--retrain]      # 2・3 着以内のモデルを 1 年ずつ学び、予想する（数時間）
    uv run python scripts/pairs.py backtest              # λ・混ぜる重みを選ぶ期間で決め、買い目と回収率・組の精度を出す

実投票には使わない（記録だけ）。
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trifecta import config as C  # noqa: E402
from trifecta import paths  # noqa: E402

DEFAULT = paths.ROOT / "configs" / "pairs.yaml"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT))
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("build")
    s.add_argument("--from-year", type=int, default=2014)
    s = sub.add_parser("topk")
    s.add_argument("--retrain", action="store_true")
    sub.add_parser("backtest")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("pairs").info
    cfg = C.load(a.config)

    if a.cmd == "build":
        from trifecta.pairs import data
        data.build(from_year=a.from_year)
    elif a.cmd == "topk":
        from trifecta.pairs import topk
        topk.run(cfg, retrain=a.retrain)
    elif a.cmd == "backtest":
        from trifecta.pairs import backtest
        s = backtest.run(cfg, log_fn=log)
        print(backtest.report(s))
        print(json.dumps(s["accuracy"]["by_year"], ensure_ascii=False))


if __name__ == "__main__":
    main()
