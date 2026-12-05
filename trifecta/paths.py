"""データ・モデル・台帳の置き場所。環境変数で変える（既定はリポジトリの data/ と models/）。

- TRIFECTA_PROCESSED: JRA-VAN の parquet（build_dataset が作る）。派生の表は <PROCESSED>/derived/ に書く。
- TRIFECTA_RAW: JV-Link が書いた生データ（Windows 側の取得の出力）。
- TRIFECTA_MODELS: 学習したモデル（models/<モデル名>/）。
- TRIFECTA_STATE: 当日の判断の台帳・投票の台帳・作業用のディレクトリ。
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
