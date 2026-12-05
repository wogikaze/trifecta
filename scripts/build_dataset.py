"""JRA-VAN の生データ（Windows 側で取得したテキスト）から前処理済み Parquet データセットを生成する。

    uv run python scripts/build_dataset.py                      # 単勝基本モデルに必要なテーブルのみ生成（既定）
    uv run python scripts/build_dataset.py --tables all         # 全テーブルを生成（馬連〜3連単の確定オッズを含む）
    uv run python scripts/build_dataset.py --tables races entries --years 2024

差分更新に対応しており、生ファイルのサイズと更新時刻が前回と同じ場合は再読み込みをスキップする（--force で全件再構築）。
--years を指定すると読み込み対象の生ファイル（RACE/<年>.txt、SLOP/<年>.txt、0B41/<年>/、0B42/<年>/）を絞り込める。
入出力パスは環境変数 TRIFECTA_RAW、TRIFECTA_PROCESSED、TRIFECTA_JV_SPEC（scripts/jv_spec.py で生成）で指定する。
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from trifecta import paths
from trifecta.jvdata.build import TABLES, Paths, run

# 単勝基本モデルで使用するテーブル（学習、当日推論、バックテスト）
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
    ap.add_argument("--force", action="store_true", help="ファイルに変更がなくても全件再構築する")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if not args.spec.exists():
        ap.error(f"仕様書 CSV が見つかりません: {args.spec}（scripts/jv_spec.py で SDK の xlsx から生成してください）")
    tables = list(TABLES) if "all" in args.tables else args.tables
    run(Paths(raw=args.raw, out=args.out, spec=args.spec), tables, parse_years(args.years), args.jobs, args.force)


if __name__ == "__main__":
    main()
