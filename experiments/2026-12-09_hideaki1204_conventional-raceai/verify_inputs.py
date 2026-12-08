import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Read-only verification of frozen external inputs"
    )
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument(
        "--contract",
        choices=[
            "input_contract.json",
            "market_input_contract.json",
            "smoke_bundle_contract.json",
            "prediction_input_contract.json",
        ],
        default="input_contract.json",
    )
    args = parser.parse_args()
    root = args.input_root.resolve(strict=True)
    contract = json.loads(
        Path(__file__).with_name(args.contract).read_text(encoding="utf8")
    )
    counts = {"match": 0, "missing": 0, "mismatch": 0}
    for entry in contract["inputs"]:
        path = (root / entry["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Input path escapes root")
        if not path.is_file():
            status = "missing"
        else:
            with path.open("rb") as stream:
                status = (
                    "match"
                    if hashlib.file_digest(stream, "sha256").hexdigest().lower()
                    == entry["sha256"].lower()
                    else "mismatch"
                )
        counts[status] += 1
        if status != "match":
            print(status, entry["path"])
    print(json.dumps(counts))
    return int(bool(counts["missing"] or counts["mismatch"]))


if __name__ == "__main__":
    raise SystemExit(main())
