"""独立した一時環境で固定モデルを実行する。"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from verify_inputs import verify


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-contract", type=Path, help="Locally generated trusted trained_model_contract.json")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    source = args.input_root.resolve(strict=True)
    features = args.features.resolve(strict=True)
    output = args.output.resolve()
    if not features.is_file() or output.exists() or output.is_relative_to(source):
        parser.error("Output must be a new file outside the input root")
    frozen = json.loads((here / "prediction_input_contract.json").read_text(encoding="utf8"))
    contract = json.loads(args.model_contract.read_text(encoding="utf8")) if args.model_contract else frozen
    expected = {x["path"] for x in frozen["inputs"]}
    paths = [x["path"] for x in contract["inputs"]]
    if set(paths) != expected or len(paths) != len(expected):
        raise ValueError("Trained model contract does not match expected artifact paths")
    if verify(source, contract):
        raise ValueError("Model input verification failed")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for item in contract["inputs"]:
            rel = Path(item["path"])
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / rel, target)
        if verify(root, contract):
            raise ValueError("Copied model input verification failed")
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
