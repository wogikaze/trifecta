"""独立した一時環境で固定モデルを実行する。"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    source = args.input_root.resolve(strict=True)
    features = args.features.resolve(strict=True)
    output = args.output.resolve()
    if not features.is_file() or output.exists() or output.is_relative_to(source):
        parser.error("Output must be a new file outside the input root")
    contract = here / "prediction_input_contract.json"

    def verify(root):
        subprocess.run([sys.executable, str(here / "verify_inputs.py"), "--input-root", str(root), "--contract", contract.name], check=True)

    verify(source)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for item in json.loads(contract.read_text(encoding="utf8"))["inputs"]:
            rel = Path(item["path"])
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / rel, target)
        verify(root)
        for folder in ("raceai_system", "research"):
            for code in (here / folder).rglob("*.py"):
                target = root / code.relative_to(here)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(code, target)
        worker = root / "research/active/conventional_candidate_pool_v1/forward_bundle_v1/score_prepared.py"
        result = root / "predictions.json"
        env = dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1")
        subprocess.run(
            [sys.executable, str(worker), str(features), str(here / "feature_schema.json"), str(result)], cwd=root, env=env, check=True
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            stream.write(result.read_bytes())


if __name__ == "__main__":
    main()
