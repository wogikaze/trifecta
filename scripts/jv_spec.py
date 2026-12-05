"""JRA-VAN SDK の仕様書（JV-Data<版>.xlsx の「フォーマット」シート）から、レコードレイアウト定義用 CSV を生成する。

    uv run --extra spec python scripts/jv_spec.py <SDK の JV-Data4901.xlsx>     # TRIFECTA_JV_SPEC（既定: data/spec/）へ出力

仕様書は JRA-VAN の著作物であるためリポジトリに含めない。各自 JRA-VAN Data Lab. 会員ページから SDK を取得すること。
空行を除外して CSV に変換する。生成されるレイアウトは 38 種で、仕様書バージョン 4.9.0.1 にて動作確認済み。
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from trifecta import paths
from trifecta.jvdata.layout import load_layouts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xlsx", type=Path)
    ap.add_argument("--out", type=Path, default=paths.SPEC)
    a = ap.parse_args()
    import pandas as pd

    df = pd.read_excel(a.xlsx, sheet_name="フォーマット", header=None, dtype=str).fillna("")
    rows = [r for r in df.values.tolist() if any(v.strip() for v in r)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    layouts = load_layouts(a.out)
    print(f"{a.out}: {len(rows)} 行、レイアウト {len(layouts)} 種（{', '.join(sorted(layouts))}）")


if __name__ == "__main__":
    main()
