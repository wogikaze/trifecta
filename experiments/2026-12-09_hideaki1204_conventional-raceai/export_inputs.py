"""許可済み入力のローカル受け渡し用コピーを作成する。公開送信は行わない。"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--scope", choices=["prediction", "refit", "all"], default="prediction")
    args = parser.parse_args()
    source = args.input_root.resolve(strict=True)
    target = args.output_dir.resolve()
    if target.exists() or target.is_relative_to(source) or source.is_relative_to(target):
        parser.error("Use a new separate directory")
    here = Path(__file__).resolve().parent
    names = {
        "prediction": ["prediction_input_contract.json"],
        "refit": ["refit_input_contract.json"],
        "all": [
            "input_contract.json",
            "smoke_bundle_contract.json",
            "market_input_contract.json",
            "prediction_input_contract.json",
            "refit_input_contract.json",
        ],
    }[args.scope]
    files = {}
    for name in names:
        for row in json.loads((here / name).read_text(encoding="utf8"))["inputs"]:
            rel = Path(row["path"].replace(chr(92), "/"))
            path = (source / rel).resolve()
            if rel.is_absolute() or ".." in rel.parts or not path.is_relative_to(source):
                raise ValueError("Unsafe input path")
            if rel in files and files[rel] != row["sha256"]:
                raise ValueError("Conflicting input hashes")
            files[rel] = row["sha256"]

    def check(path, expected):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected.lower():
                raise ValueError(f"Hash mismatch: {path}")

    for rel, expected in files.items():
        check(source / rel, expected)
    target.mkdir(parents=True, exist_ok=False)
    for rel, expected in files.items():
        path = target / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / rel, path)
        check(path, expected)
    print(json.dumps({"files": len(files), "bytes": sum((target / rel).stat().st_size for rel in files)}))


if __name__ == "__main__":
    main()
