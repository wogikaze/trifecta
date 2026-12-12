from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .sklearn_compat import install_sklearn_pickle_compat

warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
warnings.filterwarnings(
    "ignore", message="Could not find the number of physical cores.*"
)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings(
    "ignore", message="Downcasting object dtype arrays on .fillna.*"
)

_MODEL_CACHE: dict[tuple[str, int], object] = {}

install_sklearn_pickle_compat()


def validate_feature_schema(df: pd.DataFrame, manifest: dict) -> list[str]:
    expected = list(manifest.get("feature_columns") or [])
    contract = dict(manifest.get("feature_schema_contract") or {})
    if not contract or not bool(contract.get("strict")):
        return [column for column in expected if column not in df.columns]
    contract_names = list(contract.get("feature_names") or [])
    if contract_names != expected or int(contract.get("feature_count") or -1) != len(
        expected
    ):
        raise RuntimeError("model feature schema contract is internally inconsistent")
    numeric = set(contract.get("numeric_names") or [])
    categorical = set(contract.get("categorical_names") or [])
    if numeric.intersection(categorical) or numeric.union(categorical) != set(expected):
        raise RuntimeError("model feature dtype contract is internally inconsistent")
    forbidden = sorted(
        set(expected).intersection(contract.get("forbidden_features") or [])
    )
    if forbidden:
        raise RuntimeError(f"forbidden features present in model schema: {forbidden}")
    missing = [column for column in expected if column not in df.columns]
    if missing:
        raise RuntimeError(f"live feature schema is missing trained columns: {missing}")
    dtype_contract = dict(contract.get("dtypes") or {})
    if dtype_contract and set(dtype_contract) != set(expected):
        raise RuntimeError("model feature dtype contract is internally inconsistent")
    invalid_numeric: list[str] = []
    for column in sorted(numeric):
        source = df[column]
        converted = pd.to_numeric(source, errors="coerce")
        if bool((source.notna() & converted.isna()).any()):
            invalid_numeric.append(column)
    if invalid_numeric:
        raise RuntimeError(
            f"live numeric features contain non-numeric values: {invalid_numeric}"
        )
    training_missing_rate = dict(contract.get("training_missing_rate") or {})
    unexpectedly_empty = [
        column
        for column in expected
        if column in training_missing_rate
        and float(training_missing_rate[column]) <= 0.05
        and len(df) > 0
        and bool(df[column].isna().all())
    ]
    if unexpectedly_empty:
        raise RuntimeError(
            f"live feature schema has all-missing trained fields: {unexpectedly_empty}"
        )
    return []


def _order_artifacts_exist(order_path: Path, order_manifest: dict) -> bool:
    best = order_manifest.get("best_candidate") or {}
    required = [order_manifest.get("preprocessor_path")]
    if str(best.get("position_algorithm") or "lgbm") == "ranker":
        required.append(order_manifest.get("ranker_model_path"))
    else:
        required.extend(
            [
                order_manifest.get("second_model_path"),
                order_manifest.get("third_model_path"),
            ]
        )
    return all(
        value and (order_path.parent / str(value)).exists() for value in required
    )


def _attach_existing_order_model(path: Path, manifest: dict) -> None:
    current = manifest.get("order_model") or {}
    if current.get("enabled", False):
        current_path = path.parent / str(current.get("path") or "")
        try:
            current_manifest = json.loads(current_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest["order_model"] = {
                **current,
                "enabled": False,
                "disabled_reason": "order_manifest_unavailable",
            }
            return
        if not _order_artifacts_exist(current_path, current_manifest):
            manifest["order_model"] = {
                **current,
                "enabled": False,
                "disabled_reason": "order_artifact_unavailable",
            }
            return
        trained_tag = str(current_manifest.get("base_manifest_run_tag") or "")
        active_tag = str(manifest.get("run_tag") or "")
        if not trained_tag or trained_tag != active_tag:
            manifest["order_model"] = {
                **current,
                "enabled": False,
                "disabled_reason": "base_manifest_run_tag_mismatch",
                "trained_base_manifest_run_tag": trained_tag,
                "active_base_manifest_run_tag": active_tag,
            }
        return

    order_path = path.parent / "order" / "order_manifest.json"
    if not order_path.exists():
        return
    try:
        order_manifest = json.loads(order_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return

    trained_tag = str(order_manifest.get("base_manifest_run_tag") or "")
    active_tag = str(manifest.get("run_tag") or "")
    if not trained_tag or trained_tag != active_tag:
        manifest["order_model"] = {
            "enabled": False,
            "disabled_reason": "base_manifest_run_tag_mismatch",
            "trained_base_manifest_run_tag": trained_tag,
            "active_base_manifest_run_tag": active_tag,
        }
        return

    if not _order_artifacts_exist(order_path, order_manifest):
        return
    oof_name = str(order_manifest.get("order_oof_predictions_path") or "")
    oof_path = order_path.parent / oof_name if oof_name else None
    best = order_manifest.get("best_candidate") or {}
    manifest["order_model"] = {
        "enabled": True,
        "path": order_path.relative_to(path.parent).as_posix(),
        "version": str(order_manifest.get("version") or "position_rank_stack_v1"),
        "best_candidate": str(best.get("name") or "existing_order_model"),
        "test_metrics": order_manifest.get("best_test") or {},
        "paired_bootstrap_test": order_manifest.get("paired_bootstrap_test") or {},
        "oof_predictions_path": (
            oof_path.relative_to(path.parent).as_posix()
            if oof_path is not None and oof_path.exists()
            else ""
        ),
        "oof_rows": int(order_manifest.get("order_oof_rows") or 0),
        "oof_races": int(order_manifest.get("order_oof_races") or 0),
        "attached_from_existing_artifact": True,
        "trained_base_manifest_run_tag": trained_tag,
        "active_base_manifest_run_tag": active_tag,
    }


def _validate_frozen_order_model(path: Path, manifest: dict) -> None:
    current = dict(manifest.get("order_model") or {})
    if not bool(current.get("enabled")) or not str(current.get("path") or ""):
        raise RuntimeError("frozen manifest has no enabled order model")
    order_path = path.parent / str(current["path"])
    try:
        order_manifest = json.loads(order_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError("frozen order manifest is unavailable") from exc
    if not _order_artifacts_exist(order_path, order_manifest):
        raise RuntimeError("frozen order artifact is unavailable")
    trained_tag = str(order_manifest.get("base_manifest_run_tag") or "")
    active_tag = str(manifest.get("run_tag") or "")
    if not trained_tag or trained_tag != active_tag:
        raise RuntimeError("frozen order generation differs from horse model")


def load_manifest(path: str | Path) -> dict:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    if bool(manifest.get("forward_frozen")):
        _validate_frozen_order_model(path, manifest)
    else:
        _attach_existing_order_model(path, manifest)
    manifest["_path"] = str(path)
    manifest["_base_dir"] = str(path.parent)
    return manifest


def _segment_mask(df: pd.DataFrame, segment_type: str, segment_value: str) -> pd.Series:
    if segment_type == "global":
        return pd.Series(True, index=df.index)
    column = {
        "circuit": "circuit",
        "surface": "track_type",
        "condition": "track_condition",
        "distance": "distance_bin",
        "venue": "venue_code",
        "season": "season",
    }.get(segment_type)
    if not column or column not in df.columns:
        return pd.Series(False, index=df.index)
    return df[column].astype(str) == str(segment_value)


def _force_cpu_prediction(model) -> None:
    step = model.named_steps.get("model") if hasattr(model, "named_steps") else model
    if hasattr(step, "set_params"):
        try:
            step.set_params(device_type="cpu")
        except Exception:
            pass
        try:
            step.set_params(device="cpu")
        except Exception:
            pass
    booster = getattr(step, "booster_", None)
    if booster is not None and hasattr(booster, "params"):
        try:
            booster.params["device_type"] = "cpu"
        except Exception:
            pass
        try:
            booster.params["device"] = "cpu"
        except Exception:
            pass


def _load_cached_model(path: Path):
    key = (str(path.resolve()), path.stat().st_mtime_ns)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = joblib.load(path)
        if len(_MODEL_CACHE) > 160:
            oldest = next(iter(_MODEL_CACHE))
            _MODEL_CACHE.pop(oldest, None)
    return _MODEL_CACHE[key]


def _calibrate_probability(proba: np.ndarray, spec: dict) -> np.ndarray:
    calibration = spec.get("calibration") or {}
    clipped = np.clip(np.asarray(proba, dtype=float), 1e-6, 1.0 - 1e-6)
    if calibration.get("method") != "platt":
        return clipped
    logits = np.log(clipped / (1.0 - clipped))
    linear = float(calibration.get("coef", 1.0)) * logits + float(
        calibration.get("intercept", 0.0)
    )
    return np.clip(1.0 / (1.0 + np.exp(-linear)), 1e-6, 1.0 - 1e-6)


def _normalize_place_probabilities(
    result: pd.DataFrame, values: pd.Series
) -> pd.Series:
    source = (
        pd.to_numeric(values, errors="coerce").fillna(0.0).clip(0.0, 1.0).to_numpy()
    )
    normalized = np.zeros(len(result), dtype=float)
    for positions in result.groupby("race_id", sort=False).indices.values():
        positions = np.asarray(positions, dtype=int)
        probability = source[positions]
        target = float(min(3, len(positions)))
        active = np.ones(len(positions), dtype=bool)
        remaining = target
        projected = np.zeros(len(positions), dtype=float)
        while active.any() and remaining > 1e-12:
            active_values = probability[active]
            if active_values.sum() <= 0:
                projected[active] = remaining / active.sum()
                break
            scaled = active_values * remaining / active_values.sum()
            capped = scaled >= 1.0
            active_positions = np.flatnonzero(active)
            if not capped.any():
                projected[active_positions] = scaled
                break
            projected[active_positions[capped]] = 1.0
            active[active_positions[capped]] = False
            remaining -= float(capped.sum())
        normalized[positions] = np.clip(projected, 0.0, 1.0)
    return pd.Series(normalized, index=result.index)


def predict_with_manifest(
    df: pd.DataFrame, manifest: dict | str | Path
) -> pd.DataFrame:
    if not isinstance(manifest, dict):
        manifest = load_manifest(manifest)

    result = df.copy()
    feature_cols = manifest["feature_columns"]
    missing = validate_feature_schema(result, manifest)
    for column in missing:
        if column not in result.columns:
            result[column] = np.nan
    for column in manifest.get("numeric_columns", []):
        if column in result.columns:
            result[column] = pd.to_numeric(result[column], errors="coerce")
    for column in manifest.get("categorical_columns", []):
        if column in result.columns:
            result[column] = result[column].fillna("").astype(str)

    targets = sorted(
        {
            str(spec.get("target", ""))
            for spec in manifest["models"]
            if spec.get("target")
        }
    )
    accum = {target: np.zeros(len(result), dtype=float) for target in targets}
    weights = {target: np.zeros(len(result), dtype=float) for target in targets}
    base_outputs: dict[str, np.ndarray] = {}
    target_output_keys: dict[str, list[str]] = {target: [] for target in targets}

    base_dir = Path(manifest["_base_dir"])
    for position, spec in enumerate(manifest["models"]):
        target = spec["target"]
        output_key = str(spec.get("stack_feature") or f"base_model_{position:03d}")
        if output_key not in base_outputs:
            base_outputs[output_key] = np.full(len(result), np.nan, dtype=float)
        target_output_keys[target].append(output_key)
        mask = _segment_mask(result, spec["segment_type"], spec["segment_value"])
        if not mask.any():
            continue
        model_path = base_dir / spec["path"]
        model = _load_cached_model(model_path)
        _force_cpu_prediction(model)
        proba = model.predict_proba(result.loc[mask, feature_cols])[:, 1]
        proba = _calibrate_probability(proba, spec)
        weight = float(spec.get("weight", 1.0))
        idx = np.flatnonzero(mask.to_numpy())
        base_outputs[output_key][idx] = proba
        accum[target][idx] += proba * weight
        weights[target][idx] += weight

    stacking_targets = (manifest.get("stacking") or {}).get("targets") or {}
    for target in targets:
        keys = list(dict.fromkeys(target_output_keys[target]))
        matrix = (
            np.column_stack([base_outputs[key] for key in keys])
            if keys
            else np.empty((len(result), 0))
        )
        available = np.isfinite(matrix)
        model_counts = (
            available.sum(axis=1) if keys else np.zeros(len(result), dtype=int)
        )
        base_sum = (
            np.where(available, matrix, 0.0).sum(axis=1)
            if keys
            else np.zeros(len(result))
        )
        base_mean = np.divide(
            base_sum,
            model_counts,
            out=np.zeros(len(result), dtype=float),
            where=model_counts > 0,
        )
        centered = (
            np.where(available, matrix - base_mean[:, None], 0.0)
            if keys
            else np.empty((len(result), 0))
        )
        variance = np.divide(
            np.square(centered).sum(axis=1) if keys else np.zeros(len(result)),
            model_counts,
            out=np.zeros(len(result), dtype=float),
            where=model_counts > 0,
        )
        stack_spec = stacking_targets.get(target)
        if stack_spec:
            stack_features = list(stack_spec.get("feature_keys") or keys)
            stack_frame = pd.DataFrame(
                {
                    key: base_outputs.get(
                        key, np.full(len(result), np.nan, dtype=float)
                    )
                    for key in stack_features
                },
                index=result.index,
            )
            stack_model = _load_cached_model(base_dir / stack_spec["path"])
            _force_cpu_prediction(stack_model)
            raw = stack_model.predict_proba(stack_frame[stack_features])[:, 1]
            raw = _calibrate_probability(raw, stack_spec)
        else:
            raw = np.divide(
                accum[target],
                weights[target],
                out=base_mean.copy(),
                where=weights[target] > 0,
            )
        result[f"prob_{target}_raw"] = raw
        result[f"prob_{target}_std"] = np.sqrt(np.maximum(variance, 0.0))
        result[f"ensemble_models_{target}"] = model_counts

    if "win" not in targets or "place" not in targets:
        raise RuntimeError("manifest must contain win and place targets")

    result["prob_win"] = result["prob_win_raw"]
    win_sum = result.groupby("race_id")["prob_win"].transform("sum")
    fallback = 1.0 / result.groupby("race_id")["race_id"].transform("size")
    result["prob_win"] = np.where(win_sum > 0, result["prob_win"] / win_sum, fallback)

    result["prob_place"] = _normalize_place_probabilities(
        result,
        np.maximum(result["prob_place_raw"], result["prob_win"]),
    )

    result["win_rank_model"] = result.groupby("race_id")["prob_win"].rank(
        ascending=False, method="first"
    )
    result["place_rank_model"] = result.groupby("race_id")["prob_place"].rank(
        ascending=False, method="first"
    )
    if "longshot_place" in targets:
        result["prob_longshot_place"] = result["prob_longshot_place_raw"].clip(0.0, 1.0)
        result["longshot_rank_model"] = result.groupby("race_id")[
            "prob_longshot_place"
        ].rank(
            ascending=False,
            method="first",
        )
    else:
        result["prob_longshot_place"] = 0.0
        result["longshot_rank_model"] = result.groupby("race_id")["prob_place"].rank(
            ascending=True,
            method="first",
        )
    order_spec = manifest.get("order_model") or {}
    if order_spec.get("enabled", False):
        from .order_models import apply_order_model

        result = apply_order_model(result, manifest)
    result["expected_win_return"] = result["prob_win"] * result.get("odds", np.nan)
    return result
