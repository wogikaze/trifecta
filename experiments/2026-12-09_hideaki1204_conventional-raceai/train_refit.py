"""固定された加工済み入力から隔離環境で再学習する。"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from verify_inputs import verify


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--mode", choices=["check", "pilot", "full"], default="check")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    source = args.input_root.resolve(strict=True)
    target = args.output_dir.resolve()
    if (
        target.exists()
        or target.is_relative_to(source)
        or source.is_relative_to(target)
        or target.is_relative_to(here)
        or here.is_relative_to(target)
    ):
        parser.error("Output must be a new separate directory")
    subprocess.run(
        [sys.executable, str(here / "export_inputs.py"), "--input-root", str(source), "--output-dir", str(target), "--scope", "refit"],
        check=True,
    )
    for folder in ("raceai_system", "research"):
        for code in (here / folder).rglob("*.py"):
            dst = target / code.relative_to(here)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(code, dst)
    env = dict(os.environ, PYTHONPATH=str(target), PYTHONDONTWRITEBYTECODE="1")
    recipe = target / "research/active/conventional_candidate_pool_v1"
    worker = recipe / "independent_refit_v1/run.py"
    # 既存入力のメタデータと実際の学習モジュールを検査する。学習はまだ行わない。
    subprocess.run([sys.executable, str(worker), "--check"], cwd=target, env=env, check=True)
    if args.mode == "check":
        return
    subprocess.run([sys.executable, str(worker)] + (["--pilot"] if args.mode == "pilot" else []), cwd=target, env=env, check=True)
    reference = json.loads((here / "refit_reference.json").read_text(encoding="utf8"))
    first = recipe / "independent_refit_v1/base_01.parquet"
    with first.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {
        "mode": args.mode,
        "fold1_sha256": digest,
        "fold1_exact_match": digest == reference["fold1_reference_sha256"],
        "scope": reference["scope"],
    }
    if args.mode == "pilot":
        (target / "refit_validation.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        print(json.dumps(report))
        return
    metrics = json.loads((recipe / "independent_refit_v1/metrics.json").read_text(encoding="utf8"))
    if metrics["status"] != "HISTORICAL_REFIT_COMPLETE":
        raise ValueError("Historical refit incomplete")
    report["historical_pool_all"] = metrics["candidate"]
    report["reference_pool_all"] = reference["historical_pool_all"]
    report["metric_delta"] = {key: metrics["candidate"][key] - reference["historical_pool_all"][key] for key in ("top1", "nll", "brier")}
    (target / "refit_validation.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    subprocess.run([sys.executable, str(recipe / "forward_bundle_v1/export_bundle.py")], cwd=target, env=env, check=True)
    manifest = recipe / "forward_bundle_v1/manifest.json"
    m = json.loads(manifest.read_text(encoding="utf8"))
    if m["status"] != "FROZEN_EXPORT_COMPLETE_NOT_ENROLLED":
        raise ValueError("Export incomplete")

    bindings = {manifest.relative_to(target).as_posix(): hashlib.sha256(manifest.read_bytes()).hexdigest()}
    for record in m["models"].values():
        for key in ("model", "encoding", "state"):
            if key in record:
                binding = record[key]
                bindings[binding["path"].replace(chr(92), "/")] = binding["sha256"]
    contract = {
        "scope": "fresh historical pool_all model export, not prospective certified",
        "inputs": [{"path": p, "sha256": h} for p, h in sorted(bindings.items())],
    }
    frozen = json.loads((here / "prediction_input_contract.json").read_text(encoding="utf8"))
    if set(bindings) != {x["path"] for x in frozen["inputs"]} or verify(target, contract):
        raise ValueError("Exported model contract mismatch")
    (target / "trained_model_contract.json").write_text(json.dumps(contract, indent=2), encoding="utf8")
    print("REFIT_AND_EXPORT_COMPLETE", manifest)


if __name__ == "__main__":
    main()
