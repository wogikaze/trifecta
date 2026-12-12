"""加工済み発走前特徴量から固定モデルの確率を出力する。"""

import json
import sys
from pathlib import Path

import input_adapter as adapter
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits


def main():
    features, schema, output = map(Path, sys.argv[1:])
    a = pd.read_parquet(features)
    expected = {c["name"]: c["dtype"] for c in json.loads(schema.read_text(encoding="utf8"))["columns"]}
    if a.columns.duplicated().any() or set(a.columns) != set(expected):
        raise ValueError("Feature schema mismatch")
    if any(str(a[c].dtype) != dtype for c, dtype in expected.items()):
        raise ValueError("Feature dtype mismatch")
    a = a[list(expected)]
    adapter.check_targets(a)
    if a[adapter.K + ["race_date", "num"]].isna().any().any():
        raise ValueError("Missing race or runner identifier")
    if a.duplicated(["race_id", "umaban"]).any() or a.duplicated(["race_id", "horse_id"]).any():
        raise ValueError("Duplicate runner")
    if not a.num.eq(pd.to_numeric(a.umaban, errors="raise")).all() or not a.num.gt(0).all():
        raise ValueError("Invalid horse number")
    if not a.groupby("race_id").size().ge(2).all():
        raise ValueError("Incomplete field")
    bundle = adapter.x.read(adapter.D / "manifest.json")
    state = adapter.x.read(adapter.x.verify(bundle["models"]["crossed_context"]["state"]))
    if not a.race_date.gt(pd.Timestamp(bundle["cutoff"])).all() or not a.race_date.gt(pd.Timestamp(state["asof"])).all():
        raise ValueError("Race date must follow the frozen model and state")
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        p = adapter.scores(a, bundle, state)
    if (
        not np.isfinite(p.pool_all).all()
        or not p.pool_all.gt(0).all()
        or not p.groupby("race_id").pool_all.sum().sub(1).abs().le(1e-10).all()
    ):
        raise ValueError("Invalid probability distribution")
    rows = p[adapter.K + ["race_date", "pool_all"]].rename(columns={"pool_all": "win_probability"})
    result = {
        "status": "OFFLINE_UNCERTIFIED",
        "model": "pool_all",
        "model_cutoff": bundle["cutoff"],
        "hierarchy_asof": state["asof"],
        "prospective_certified": False,
        "market_adjusted": False,
        "predictions": json.loads(rows.to_json(orient="records", date_format="iso")),
    }
    with output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
