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
