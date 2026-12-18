"""Replay saved OOF evaluation in an isolated workspace."""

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
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["replay", "smoke"], default="replay")
    args = parser.parse_args()
    source = args.input_root.resolve(strict=True)
    output = args.output.resolve()
    if output.exists() or output.is_relative_to(source):
        parser.error("output must be new and outside input root")
    here = Path(__file__).resolve().parent
    contracts = (
        ["market_input_contract.json"]
        if args.mode == "replay"
        else ["input_contract.json", "smoke_bundle_contract.json"]
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for contract in contracts:
            subprocess.run(
                [
                    sys.executable,
                    str(here / "verify_inputs.py"),
                    "--input-root",
                    str(source),
                    "--contract",
                    contract,
                ],
                check=True,
            )
            for entry in json.loads((here / contract).read_text())["inputs"]:
                rel = Path(entry["path"])
                dst = root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / rel, dst)
            subprocess.run(
                [
                    sys.executable,
                    str(here / "verify_inputs.py"),
                    "--input-root",
                    str(root),
                    "--contract",
                    contract,
                ],
                check=True,
            )
        for folder in ("raceai_system", "research"):
            for code in (here / folder).rglob("*.py"):
                dst = root / code.relative_to(here)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(code, dst)
        if args.mode == "replay":
            rel = Path("research/active/weekend_20261121_integration_v1/aggregate.py")
            extra = []
            result = "aggregation_metrics.json"
        else:
            rel = Path(
                "research/active/conventional_candidate_pool_v1/forward_bundle_v1/input_adapter.py"
            )
            extra = ["smoke"]
            result = "smoke_result.json"
        env = dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1")
        subprocess.run(
            [sys.executable, str(root / rel), *extra], cwd=root, env=env, check=True
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            stream.write((root / rel.parent / result).read_bytes())


if __name__ == "__main__":
    main()
