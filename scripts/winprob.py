"""勝率モデルの改善の物差しと、足す列（補正の 37 列・競馬の外の 27 列）の検証（configs/winprob.yaml、説明は docs/winprob.md）。

先に単勝本命モデルの表を作っておく（scripts/honmei.py build）。

    uv run python scripts/winprob.py extra                # 足す列を作る（<PROCESSED>/derived/winprob/extra.parquet）
    uv run python scripts/winprob.py leakcheck            # 今日の結果を壊しても、今日の行の足す列が変わらないか
    uv run python scripts/winprob.py run [--only base,corr]   # 版ごとにウォークフォワードで学び、物差しで並べる（数時間）
    uv run python scripts/winprob.py report               # 保存した予想から表だけ作り直す
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trifecta import config as C  # noqa: E402
from trifecta import paths  # noqa: E402

DEFAULT = paths.ROOT / "configs" / "winprob.yaml"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("extra")
    s = sub.add_parser("leakcheck")
    s.add_argument("--from", dest="start", default="2017-01-01")
    s.add_argument("--to", dest="end", default="2019-01-01")
    s = sub.add_parser("run")
    s.add_argument("--only")
    sub.add_parser("report")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("winprob").info
    cfg = C.load(a.config)

    from trifecta.winprob import evaluate
    if a.cmd == "extra":
        evaluate.build_extra()
    elif a.cmd == "leakcheck":
        from trifecta.winprob import leak
        ok = leak.check(a.start, a.end, log_fn=log)
        sys.exit(0 if ok else 1)
    elif a.cmd == "run":
        print(evaluate.report(evaluate.run(cfg, a.only.split(",") if a.only else None, log_fn=log)))
    elif a.cmd == "report":
        print(evaluate.report(evaluate.summarize(cfg)))


if __name__ == "__main__":
    main()
