"""モデル設定ファイル（configs/<モデル名>.yaml）を読み込む。"""
from __future__ import annotations

from pathlib import Path

import yaml

from trifecta import paths

DEFAULT = paths.ROOT / "configs" / "tansho_kihon.yaml"


def load(path: Path | str | None = None) -> dict:
    p = Path(path) if path else DEFAULT
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    cfg["_path"] = str(p)
    return cfg


def model_dir(cfg: dict) -> Path:
    return paths.MODELS / cfg["name"]
