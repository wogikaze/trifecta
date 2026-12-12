import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_contract_paths():
    for path in ROOT.glob("*contract.json"):
        for entry in json.loads(path.read_text())["inputs"]:
            rel = Path(entry["path"].replace(chr(92), "/"))
            assert not rel.is_absolute()
            assert ".." not in rel.parts
            assert len(bytes.fromhex(entry["sha256"])) == 32


def test_missing_inputs_fail(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "verify_inputs.py"), "--input-root", str(tmp_path)],
        capture_output=True,
    )
    assert result.returncode == 1


def test_output_overwrite_refused(tmp_path):
    target = tmp_path / "existing.json"
    target.write_text("sentinel")
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "run.py"),
            "--input-root",
            str(tmp_path),
            "--output",
            str(target),
        ],
        capture_output=True,
    )
    assert result.returncode != 0
    assert target.read_text() == "sentinel"


def test_prediction_missing_inputs_fail(tmp_path):
    features = tmp_path / "features.parquet"
    features.write_bytes(b"dummy")
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    output = tmp_path / "predictions.json"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "predict_offline.py"),
            "--input-root",
            str(inputs),
            "--features",
            str(features),
            "--output",
            str(output),
        ],
        capture_output=True,
    )
    assert result.returncode != 0
    assert not output.exists()


def test_export_missing_inputs_no_copy(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    output = tmp_path / "model"
    result = subprocess.run(
        [sys.executable, str(ROOT / "export_inputs.py"), "--input-root", str(inputs), "--output-dir", str(output)], capture_output=True
    )
    assert result.returncode != 0
    assert not output.exists()


def test_refit_missing_inputs_fails_without_output(tmp_path):
    source = tmp_path / "inputs"
    source.mkdir()
    output = tmp_path / "refit"
    result = subprocess.run(
        [sys.executable, str(ROOT / "train_refit.py"), "--input-root", str(source), "--output-dir", str(output), "--mode", "check"],
        capture_output=True,
    )
    assert result.returncode != 0
    assert not output.exists()


def test_refit_contract_excludes_old_models_and_production_pointers():
    paths = {x["path"] for x in json.loads((ROOT / "refit_input_contract.json").read_text())["inputs"]}
    assert len(paths) == 14
    assert all(not p.endswith((".joblib", ".pt", ".txt")) for p in paths)
    assert all(not p.endswith(("active_bundle.json", "prediction_win_active.json", "operational_heads_active.json")) for p in paths)
    assert "models/research_baseline79/oof.parquet" not in paths


def test_prediction_rejects_incompatible_custom_contract(tmp_path):
    source = tmp_path / "inputs"
    source.mkdir()
    features = tmp_path / "features.parquet"
    features.write_bytes(b"dummy")
    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps({"inputs": [{"path": "other.joblib", "sha256": "0" * 64}]}))
    output = tmp_path / "predictions.json"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "predict_offline.py"),
            "--input-root",
            str(source),
            "--features",
            str(features),
            "--output",
            str(output),
            "--model-contract",
            str(contract),
        ],
        capture_output=True,
    )
    assert result.returncode != 0
    assert not output.exists()
