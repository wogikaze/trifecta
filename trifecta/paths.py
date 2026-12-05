"""データ、学習済みモデル、台帳などの保存先パス定義。環境変数で上書き可能（既定はリポジトリ直下の data/ および models/）。

- TRIFECTA_PROCESSED: build_dataset で生成する JRA-VAN の Parquet ディレクトリ。派生テーブルは <PROCESSED>/derived/ に保存する。
- TRIFECTA_RAW: Windows 側で JV-Link から取得した生データのディレクトリ。
- TRIFECTA_MODELS: 学習済みモデルの保存先（models/<モデル名>/）。
- TRIFECTA_STATE: 当日推論の判定台帳、投票台帳、作業用ディレクトリの保存先。
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = Path(os.environ.get("TRIFECTA_PROCESSED", ROOT / "data" / "processed" / "jra-van"))
RAW = Path(os.environ.get("TRIFECTA_RAW", ROOT / "data" / "raw" / "jra-van"))
MODELS = Path(os.environ.get("TRIFECTA_MODELS", ROOT / "models"))
STATE = Path(os.environ.get("TRIFECTA_STATE", ROOT / "data" / "state"))
SPEC = Path(os.environ.get("TRIFECTA_JV_SPEC", ROOT / "data" / "spec" / "JV-Data仕様書__フォーマット.csv"))
