"""JRA-VAN の生データ（Windows 側の取得の出力）から processed の parquet を作る。

    uv run python scripts/build_dataset.py                      # 単勝基本モデルに要るテーブル（既定）
    uv run python scripts/build_dataset.py --tables all         # 全テーブル（確定の馬連〜3連単も）
    uv run python scripts/build_dataset.py --tables races entries --years 2024

差分更新: 生ファイルの大きさと更新時刻が前回と同じなら読み直さない。--force で全部読み直す。
--years は読み直す生ファイル（RACE/<年>.txt、SLOP/<年>.txt、0B41/<年>/、0B42/<年>/）を絞る。
生データは TRIFECTA_RAW、出力は TRIFECTA_PROCESSED、仕様書の CSV は TRIFECTA_JV_SPEC（scripts/jv_spec.py で作る）。
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from trifecta import paths
from trifecta.jvdata.build import TABLES, Paths, run

# 単勝基本モデルに要るテーブル（学習・当日の判断・検証）
TANSHO_TABLES = ["races", "entries", "payouts", "odds_final", "horses", "training_slope", "training_wood",
                 "odds_ts_win", "odds_ts_quinella_snap"]


def parse_years(s: str | None) -> set[int] | None:
    if not s:
        return None
    out: set[int] = set()
    for part in s.split(","):
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", nargs="+", default=TANSHO_TABLES, choices=["all", *TABLES])
    ap.add_argument("--years", help="例: 2024 / 2020-2024 / 2019,2024")
    ap.add_argument("--raw", type=Path, default=paths.RAW)
    ap.add_argument("--out", type=Path, default=paths.PROCESSED)
    ap.add_argument("--spec", type=Path, default=paths.SPEC)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--force", action="store_true", help="変更がなくても読み直す")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if not args.spec.exists():
        ap.error(f"仕様書の CSV がない: {args.spec}（scripts/jv_spec.py で SDK の xlsx から作る）")
    tables = list(TABLES) if "all" in args.tables else args.tables
    run(Paths(raw=args.raw, out=args.out, spec=args.spec), tables, parse_years(args.years), args.jobs, args.force)


if __name__ == "__main__":
    main()
