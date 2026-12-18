"""Frozen corrected P1 inference. No database, collection, or betting side effects."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..artifact_lock import sha256_file
from ..sklearn_compat import install_sklearn_pickle_compat


def bound_path(root, binding):
    path = (root / binding["path"]).resolve()
    if not path.is_relative_to(root.resolve()) or path.is_relative_to(
        (root / "archive").resolve()
    ):
        raise ValueError("Archive/external model dependency forbidden")
    if sha256_file(path) != binding["sha256"]:
        raise ValueError("Model/input binding changed: " + str(path))
    return path


def load_model(root: Path, manifest: dict):
    if manifest.get("scope") != "JRA_FLAT_WIN":
        raise ValueError("Unsupported recovery prediction scope")
    path = bound_path(root, manifest["model"])
    contract = json.loads(
        bound_path(root, manifest["feature_contract"]).read_text(encoding="utf-8")
    )
    install_sklearn_pickle_compat()
    bundle = joblib.load(path)
    if bundle["columns"] != contract["feature_columns"] or len(bundle["columns"]) != 79:
        raise ValueError("Model feature order mismatch")
    if (
        bundle["categorical_columns"] != contract["categorical_columns"]
        or bundle["input_semantics_version"] != contract["input_semantics_version"]
    ):
        raise ValueError("Model input semantics mismatch")
    return bundle, contract


def encode_features(frame, bundle):
    result = frame[bundle["columns"]].copy()
    for name in bundle["columns"]:
        if name in bundle["categorical_columns"]:
            result[name] = (
                result[name]
                .fillna("")
                .astype(str)
                .map(bundle["encoding"][name])
                .fillna(-1)
                .astype("int32")
            )
        else:
            result[name] = pd.to_numeric(result[name], errors="raise").astype("float32")
    if np.isinf(result.to_numpy(float)).any():
        raise ValueError("Infinite model input")
    return result


def predict_win(features, bundle):
    matrix = encode_features(features, bundle)
    raw = bundle["model"].predict_proba(matrix)[:, 1]
    if not (np.isfinite(raw).all() and (raw > 0).all() and (raw < 1).all()):
        raise ValueError("Invalid raw WIN probabilities; no uniform fallback")
    sums = (
        pd.Series(raw)
        .groupby(features.race_id.to_numpy(), sort=False)
        .transform("sum")
        .to_numpy()
    )
    out = features[["race_id", "umaban", "horse_id"]].copy()
    out["prob_win"] = raw / sums
    if out.groupby("race_id").prob_win.sum().sub(1).abs().max() > 1e-12:
        raise ValueError("WIN probabilities are not normalized")
    out["win_rank"] = (
        out.groupby("race_id")
        .prob_win.rank(method="first", ascending=False)
        .astype(int)
    )
    heads = bundle.get("operational_heads")
    if heads:
        if (
            "track_type" not in features
            or not features.track_type.astype(str).str.startswith("FLAT_").all()
        ):
            raise ValueError("Operational heads are qualified for JRA flat races only")
        for target, estimator in heads["models"].items():
            values = estimator.predict_proba(matrix)[:, 1]
            if (
                not np.isfinite(values).all()
                or (values <= 0).any()
                or (values >= 1).any()
            ):
                raise ValueError("Invalid operational probability: " + target)
            if target in ("second", "third"):
                totals = (
                    pd.Series(values)
                    .groupby(features.race_id.to_numpy(), sort=False)
                    .transform("sum")
                    .to_numpy()
                )
                values = values / totals
            out["prob_" + target] = values
        from ..modeling import _normalize_place_probabilities

        out["prob_place"] = _normalize_place_probabilities(
            out, out.prob_place
        ).to_numpy()
        if "prob_longshot_place" in out:
            out["prob_longshot_place"] = np.minimum(
                out.prob_longshot_place, out.prob_place
            )
        for target in heads["models"]:
            name = "longshot" if target == "longshot_place" else target
            out[name + "_rank"] = (
                out.groupby("race_id")["prob_" + target]
                .rank(method="first", ascending=False)
                .astype(int)
            )
    return out


def load_operational_heads(root, manifest, binding=None):
    pointer = root / "models/operational_heads_active.json"
    if binding is None:
        if not pointer.exists():
            raise ValueError("Compatible operational heads have not been configured")
        binding = json.loads(pointer.read_text(encoding="utf-8"))
    qualified = json.loads(bound_path(root, binding).read_text(encoding="utf-8"))
    if (
        qualified.get("status") != "OFFLINE_FUNCTIONAL_GATES_PASS"
        or qualified.get("scope") != "JRA_FLAT_ORDER_TOP3"
    ):
        raise ValueError("Operational model qualification missing")
    if (
        qualified["base_model_sha256"] != manifest["model"]["sha256"]
        or qualified["feature_contract_sha256"]
        != manifest["feature_contract"]["sha256"]
    ):
        raise ValueError("Operational/WIN feature or model contract mismatch")
    models = joblib.load(bound_path(root, qualified["artifact"]))
    if not {"second", "third", "place"}.issubset(models["models"]) or not set(
        models["models"]
    ).issubset({"second", "third", "place", "longshot_place"}):
        raise ValueError("Operational model heads are incomplete")
    return models, binding


def frame_sha(frame):
    values = frame.astype(object).where(frame.notna(), None).to_dict("records")

    def encode(value):
        if isinstance(value, (pd.Timestamp, np.datetime64)):
            return pd.Timestamp(value).isoformat()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError("Unsupported frame value: " + type(value).__name__)

    return (
        hashlib.sha256(
            json.dumps(
                values,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
                default=encode,
            ).encode("utf-8")
        )
        .hexdigest()
        .upper()
    )
