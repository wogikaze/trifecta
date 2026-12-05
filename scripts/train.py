"""単勝基本モデル（residual、nomkt、naive）を学習する。

    uv run python scripts/train.py                     # 全工程を実行（frame -> residual -> nomkt -> naive -> meta）
    uv run python scripts/train.py --steps residual    # 指定工程のみ実行（学習済み seed はスキップ）
    uv run python scripts/train.py --force             # 既存のモデルを含めて最初から再学習
"""
from __future__ import annotations

import argparse

from trifecta import config as C
from trifecta import train as T

STEPS = ("frame", "residual", "nomkt", "naive", "meta")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    T.run(C.load(a.config), a.steps, a.force)


if __name__ == "__main__":
    main()
