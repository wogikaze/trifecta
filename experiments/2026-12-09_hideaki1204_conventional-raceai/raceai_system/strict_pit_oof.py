from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression

from .modeling import _normalize_place_probabilities
from .stacking import _pipeline as stacking_pipeline
from .train import (
    TARGET_LABELS,
    _apply_calibration,
    add_longshot_label,
)
from .train import (
    _pipeline as base_pipeline,
)

SCHEMA_VERSION = "raceai_strict_pit_upstream_oof_v1r2"
PREDICTION_START = "2023-10-17"
PREDICTION_END_EXCLUSIVE = "2026-08-22"
PREDICTION_BLOCK_DATES = 183
CALIBRATION_BLOCK_DATES = 90
META_BLOCK_DATES = 90
MIN_TRAIN_DATES = 3650
MIN_TRAIN_RACES = 300_000
MIN_CALIBRATION_DATES = 60
MIN_CALIBRATION_RACES = 3_000
MIN_META_DATES = 60
MIN_META_RACES = 3_000
MIN_MODEL_TRAIN_ROWS = 200
FIXED_STACKER_ALGORITHM = "logistic"
RANDOM_STATE = 42
TARGETS = ("win", "place", "longshot_place")
STANDARD_FEATURE_COUNT = 149
STANDARD_NUMERIC_COUNT = 138
STANDARD_CATEGORICAL_COUNT = 11
SEGMENT_MIN_TRAIN_ROWS = {
    "global": 200,
    "circuit": 200,
    "surface": 3_000,
    "condition": 3_000,
    "distance": 3_000,
    "venue": 3_000,
    "season": 3_000,
}
FROZEN_MALFORMED_ENTRY_RACE_IDS = ("202604020110", "202607020610")

# The frozen feature builder is date-atomic for entity/context cumulative rates,
# but these horse rolling fields historically used row-wise shift(1).  Broadcast
# the first value available at the start of each horse/date to every same-day row.
HORSE_DATE_ATOMIC_FEATURES = {
    "horse_avg_time_5",
    "horse_avg_last3f_5",
    "horse_avg_odds_5",
    "horse_last_odds",
    "horse_avg_popularity_5",
    "horse_last_popularity",
    "horse_market_win_proxy_5",
    "horse_avg_distance_5",
    "horse_finish_pct_5",
    "horse_time_per_100m_5",
    "horse_last3f_rank_pct_5",
    "horse_early_position_pct_5",
    "horse_finish_gain_5",
    "horse_race_lap_first3f_5",
    "horse_race_lap_last3f_5",
    "horse_race_lap_pace_balance_5",
    "horse_avg_margin_to_previous_5",
    "horse_weight_history_count",
    "horse_last_weight",
    "horse_mean_weight_5",
    "horse_last_margin_to_previous",
    "horse_weight_std_5",
    "horse_last_weight_change",
    "horse_last_weight_vs_mean_5",
    "horse_finish_pct_last",
    "distance_change",
    "surface_switch",
    "horse_days_since",
}
FIELD_RANK_SPECS = {
    "horse_last_weight_field_rank": ("horse_last_weight", False),
    "horse_mean_weight_5_field_rank": ("horse_mean_weight_5", False),
    "horse_win_rate_5_field_rank": ("horse_win_rate_5", False),
    "horse_place_rate_5_field_rank": ("horse_place_rate_5", False),
    "horse_avg_finish_5_field_rank": ("horse_avg_finish_5", True),
    "horse_finish_pct_5_field_rank": ("horse_finish_pct_5", True),
    "horse_time_per_100m_5_field_rank": ("horse_time_per_100m_5", True),
    "horse_last3f_rank_pct_5_field_rank": ("horse_last3f_rank_pct_5", True),
    "horse_early_position_pct_5_field_rank": ("horse_early_position_pct_5", True),
    "horse_avg_margin_to_previous_5_field_rank": (
        "horse_avg_margin_to_previous_5",
        True,
    ),
    "horse_market_win_proxy_5_field_rank": ("horse_market_win_proxy_5", False),
    "horse_avg_popularity_5_field_rank": ("horse_avg_popularity_5", True),
}


@dataclass(frozen=True)
class StrictPITConfig:
    prediction_start: str = PREDICTION_START
    prediction_end_exclusive: str = PREDICTION_END_EXCLUSIVE
    prediction_block_dates: int = PREDICTION_BLOCK_DATES
    calibration_block_dates: int = CALIBRATION_BLOCK_DATES
    meta_block_dates: int = META_BLOCK_DATES
    min_train_dates: int = MIN_TRAIN_DATES
    min_train_races: int = MIN_TRAIN_RACES
    min_calibration_dates: int = MIN_CALIBRATION_DATES
    min_calibration_races: int = MIN_CALIBRATION_RACES
    min_meta_dates: int = MIN_META_DATES
    min_meta_races: int = MIN_META_RACES
    min_model_train_rows: int = MIN_MODEL_TRAIN_ROWS
    fixed_stacker_algorithm: str = FIXED_STACKER_ALGORITHM
    random_state: int = RANDOM_STATE


@dataclass(frozen=True)
class FoldWindow:
    outer_fold: int
    train_start_date: str
    train_end_date: str
    calibration_start_date: str
    calibration_end_date: str
    meta_train_start_date: str
    meta_train_end_date: str
    prediction_start_date: str
    prediction_end_date: str
    train_dates: int
    calibration_dates: int
    meta_train_dates: int
    prediction_dates: int


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def freeze_preflight(run_dir: Path, payload: dict[str, Any]) -> Path:
    """Create deterministic preflight evidence once, or verify it on resume."""
    path = run_dir / "strict_pit_preflight.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != payload:
            raise RuntimeError("strict-PIT preflight changed; resume is forbidden")
    else:
        atomic_json(path, payload)
    return path


def validate_protected_snapshot(
    snapshot_path: Path, contract: dict[str, Any]
) -> dict[str, int]:
    """Reject empty, partial, or wrong-source protected snapshots before training."""
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    source_path = Path(str(contract.get("source_path") or ""))
    if not source_path.is_file() or sha256_file(source_path) != contract.get(
        "source_sha256"
    ):
        raise RuntimeError("protected inventory source differs from preregistration")
    expected_relative = str(contract.get("source_relative_path") or "").replace(
        "\\", "/"
    )
    actual_relative = str(snapshot.get("source_inventory") or "").replace("\\", "/")
    if not expected_relative or actual_relative != expected_relative:
        raise RuntimeError("protected snapshot source inventory mismatch")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    source_models = source.get("model_files")
    source_extra = source.get("extra_immutable_files")
    captured_models = snapshot.get("model_files")
    captured_extra = snapshot.get("extra_immutable_files")
    if not all(
        isinstance(value, dict)
        for value in [source_models, source_extra, captured_models, captured_extra]
    ):
        raise RuntimeError("protected snapshot sections are missing or invalid")
    if len(source_models) != int(contract.get("source_model_files", -1)) or len(
        source_extra
    ) != int(contract.get("source_extra_immutable_files", -1)):
        raise RuntimeError(
            "protected inventory source counts differ from preregistration"
        )
    if not source_models or not source_extra:
        raise RuntimeError("protected inventory source cannot be empty")
    if set(captured_models) != set(source_models):
        raise RuntimeError(
            "protected snapshot does not exactly cover source model files"
        )
    if not set(source_extra).issubset(captured_extra):
        raise RuntimeError("protected snapshot omits source immutable files")
    required = set(contract.get("required_model_paths") or [])
    if not required or not required.issubset(captured_models):
        raise RuntimeError("protected snapshot omits required production artifacts")
    if not str(snapshot.get("scope") or "").strip():
        raise RuntimeError("protected snapshot scope is missing")
    if snapshot.get("volatile_runtime_registry_policy") != (
        "excluded from immutable comparison; research run must not write it"
    ):
        raise RuntimeError("protected snapshot volatile registry policy mismatch")
    return {
        "model_files": len(captured_models),
        "extra_immutable_files": len(captured_extra),
        "required_model_paths": len(required),
    }


def exclude_frozen_malformed_entries(
    frame: pd.DataFrame, source_name: str
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Exclude exactly two frozen blank placeholder rows, rejecting any drift."""
    normalized_race = frame["race_id"].fillna("").astype(str).str.strip()
    normalized_umaban = (
        frame["umaban"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )
    invalid_tokens = {"", "nan", "<NA>", "None"}
    invalid = normalized_race.isin(invalid_tokens) | normalized_umaban.isin(
        invalid_tokens
    )
    expected = normalized_race.isin(FROZEN_MALFORMED_ENTRY_RACE_IDS) & (
        normalized_umaban == ""
    )
    actual_pairs = sorted(
        (str(race_id), str(umaban))
        for race_id, umaban in zip(
            normalized_race.loc[invalid], normalized_umaban.loc[invalid]
        )
    )
    expected_pairs = sorted(
        (race_id, "") for race_id in FROZEN_MALFORMED_ENTRY_RACE_IDS
    )
    if actual_pairs != expected_pairs or not invalid.equals(expected):
        raise RuntimeError(
            f"{source_name} malformed Strict-PIT keys differ from frozen exclusion: {actual_pairs}"
        )
    if "horse_key" in frame:
        horse_key = frame.loc[expected, "horse_key"].fillna("").astype(str).str.strip()
        if (~horse_key.isin(invalid_tokens)).any():
            raise RuntimeError(
                f"{source_name} frozen malformed rows unexpectedly contain horse identity"
            )
    cleaned = frame.loc[~expected].copy().reset_index(drop=True)
    cleaned["race_id"] = normalized_race.loc[~expected].to_numpy()
    cleaned["umaban"] = normalized_umaban.loc[~expected].to_numpy()
    return cleaned, {
        "policy": "exclude_exact_blank_placeholder_rows_before_all_modeling",
        "source": source_name,
        "original_rows": int(len(frame)),
        "excluded_rows": int(expected.sum()),
        "excluded_race_ids": list(FROZEN_MALFORMED_ENTRY_RACE_IDS),
        "remaining_rows": int(len(cleaned)),
        "performance_results_used": False,
    }


def canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest().upper()


def identity_evidence(
    frame: pd.DataFrame, mask: pd.Series | None = None
) -> dict[str, Any]:
    selected = frame if mask is None else frame.loc[mask]
    keys = selected[["race_id", "umaban", "race_date"]].copy()
    keys["race_id"] = keys["race_id"].astype(str)
    keys["umaban"] = keys["umaban"].astype(str).str.replace(r"\.0$", "", regex=True)
    keys["race_date"] = pd.to_datetime(
        keys["race_date"], errors="coerce"
    ).dt.normalize()
    keys = keys.sort_values(["race_date", "race_id", "umaban"], kind="stable")
    digest = hashlib.sha256()
    for row in keys.itertuples(index=False):
        digest.update(
            f"{row.race_id}|{row.umaban}|{_date_string(row.race_date)}\n".encode(
                "utf-8"
            )
        )
    return {
        "rows": int(len(keys)),
        "races": int(keys["race_id"].nunique()),
        "date_min": _date_string(keys["race_date"].min()) if len(keys) else None,
        "date_max": _date_string(keys["race_date"].max()) if len(keys) else None,
        "entry_date_sha256": digest.hexdigest().upper(),
    }


def value_evidence(frame: pd.DataFrame, columns: list[str]) -> dict[str, Any]:
    selected = frame[["race_id", "umaban", "race_date", *columns]].copy()
    selected = selected.sort_values(["race_date", "race_id", "umaban"], kind="stable")
    payload = selected.to_csv(
        index=False, na_rep="<NA>", float_format="%.17g", lineterminator="\n"
    )
    return {
        "rows": int(len(selected)),
        "columns": columns,
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest().upper(),
    }


def vector_sha256(values: pd.Series | np.ndarray) -> str:
    array = np.asarray(values)
    return hashlib.sha256(array.tobytes(order="C")).hexdigest().upper()


def validate_standard_feature_contract(
    frame: pd.DataFrame,
    legacy_manifest: dict[str, Any],
) -> tuple[list[str], list[str], list[str]]:
    features = list(legacy_manifest.get("feature_columns") or [])
    numeric = list(legacy_manifest.get("numeric_columns") or [])
    categorical = list(legacy_manifest.get("categorical_columns") or [])
    if (
        len(features) != STANDARD_FEATURE_COUNT
        or len(numeric) != STANDARD_NUMERIC_COUNT
        or len(categorical) != STANDARD_CATEGORICAL_COUNT
        or features != numeric + categorical
        or len(features) != len(set(features))
    ):
        raise RuntimeError(
            "frozen Standard feature contract drift: "
            f"features={len(features)} numeric={len(numeric)} categorical={len(categorical)}"
        )
    missing = [column for column in features if column not in frame.columns]
    if missing:
        raise RuntimeError(f"frozen Standard features missing from Dataset: {missing}")
    return features, numeric, categorical


def enforce_date_atomic_historical_features(frame: pd.DataFrame) -> dict[str, Any]:
    required = {"horse_key", "race_date", "race_id", "umaban"}
    if not required.issubset(frame.columns):
        raise RuntimeError(
            f"date-atomic remediation columns missing: {sorted(required - set(frame.columns))}"
        )
    ordered = frame.sort_values(["race_date", "race_id", "umaban"], kind="stable")
    horse_key = ordered["horse_key"].fillna("").astype(str)
    valid_key = ~horse_key.isin({"", "nan", "<NA>", "None"})
    ordered["__date_atomic_horse_key__"] = horse_key.where(
        valid_key,
        "__unknown__"
        + ordered["race_id"].astype(str)
        + "_"
        + ordered["umaban"].astype(str),
    )
    group = ordered.groupby(
        ["__date_atomic_horse_key__", "race_date"], sort=False, dropna=False
    )
    group_size = group["race_id"].transform("size")
    affected = group_size > 1
    affected_rows = int(affected.sum())
    affected_groups = int(
        ordered.loc[affected, ["__date_atomic_horse_key__", "race_date"]]
        .drop_duplicates()
        .shape[0]
    )
    repaired_columns: list[str] = []
    affected_frame = ordered.loc[affected]
    first_rows = affected_frame.drop_duplicates(
        ["__date_atomic_horse_key__", "race_date"], keep="first"
    ).set_index(["__date_atomic_horse_key__", "race_date"])
    affected_index = pd.MultiIndex.from_frame(
        affected_frame[["__date_atomic_horse_key__", "race_date"]]
    )
    for column in sorted(HORSE_DATE_ATOMIC_FEATURES.intersection(frame.columns)):
        ordered.loc[affected, column] = (
            first_rows[column].reindex(affected_index).to_numpy()
        )
        repaired_columns.append(column)
    frame.loc[ordered.index, repaired_columns] = ordered[repaired_columns]

    for output, (source, ascending) in FIELD_RANK_SPECS.items():
        if output in frame.columns and source in frame.columns:
            frame[output] = frame.groupby("race_id")[source].rank(
                method="average", ascending=ascending, pct=True
            )
    if {
        "pace_front_runner_count",
        "pace_known_runner_ratio",
        "pace_pressure",
        "pace_closer_fit",
    }.intersection(frame.columns):
        early = pd.to_numeric(frame["horse_early_position_pct_5"], errors="coerce")
        known = early.notna()
        known_count = known.groupby(frame["race_id"]).transform("sum")
        if "pace_front_runner_count" in frame.columns:
            front = (early <= 0.25) & known
            frame["pace_front_runner_count"] = (
                front.groupby(frame["race_id"])
                .transform("sum")
                .where(known_count > 0, np.nan)
            )
        if "pace_known_runner_ratio" in frame.columns:
            frame["pace_known_runner_ratio"] = known.groupby(
                frame["race_id"]
            ).transform("mean")
        if "pace_pressure" in frame.columns or "pace_closer_fit" in frame.columns:
            pressure = (
                (1.0 - early).clip(0.0, 1.0).groupby(frame["race_id"]).transform("mean")
            )
            if "pace_pressure" in frame.columns:
                frame["pace_pressure"] = pressure
            if "pace_closer_fit" in frame.columns:
                frame["pace_closer_fit"] = pressure * pd.to_numeric(
                    frame["horse_finish_gain_5"], errors="coerce"
                )

    residual_differences = 0
    if affected_rows:
        check = ordered.loc[
            affected, ["__date_atomic_horse_key__", "race_date", *repaired_columns]
        ]
        residual_differences = int(
            sum(
                check.groupby(["__date_atomic_horse_key__", "race_date"], dropna=False)[
                    column
                ]
                .nunique(dropna=False)
                .gt(1)
                .sum()
                for column in repaired_columns
            )
        )
    if residual_differences:
        raise RuntimeError(
            f"date-atomic remediation left {residual_differences} same-day differences"
        )
    affected_values = ordered.loc[
        affected, ["race_id", "umaban", "race_date", *repaired_columns]
    ]
    return {
        "method": "broadcast_first_value_at_horse_date_start_then_recompute_race_local_transforms",
        "affected_rows": affected_rows,
        "affected_horse_date_groups": affected_groups,
        "repaired_columns": repaired_columns,
        "residual_same_day_feature_differences": residual_differences,
        "affected_value_evidence": value_evidence(affected_values, repaired_columns),
    }


def validate_key_integrity(frame: pd.DataFrame, source: pd.DataFrame) -> dict[str, Any]:
    for name, data in (("dataset", frame), ("source_oof", source)):
        key_text = data[["race_id", "umaban"]].fillna("").astype(str)
        invalid = key_text.isin({"", "nan", "<NA>", "None"}).any(axis=1)
        if invalid.any():
            raise RuntimeError(f"{name} has null race_id/umaban keys")
        duplicates = int(data.duplicated(["race_id", "umaban"]).sum())
        if duplicates:
            raise RuntimeError(f"{name} has {duplicates} duplicate race_id/umaban keys")
    race_dates = frame.groupby("race_id", dropna=False)["race_date"].nunique(
        dropna=False
    )
    bad_races = int((race_dates != 1).sum())
    if bad_races:
        raise RuntimeError(
            f"Dataset has {bad_races} races mapped to other than one race_date"
        )
    dataset_keys = pd.MultiIndex.from_frame(frame[["race_id", "umaban"]])
    source_keys = pd.MultiIndex.from_frame(source[["race_id", "umaban"]])
    matched = dataset_keys.isin(source_keys)
    matched_count = int(matched.sum())
    if matched_count != len(source) or not source_keys.isin(dataset_keys).all():
        raise RuntimeError(
            f"source OOF membership mismatch: source={len(source)} matched={matched_count}"
        )
    return {
        "dataset_rows": int(len(frame)),
        "dataset_races": int(frame["race_id"].nunique()),
        "source_rows": int(len(source)),
        "source_races": int(source["race_id"].nunique()),
        "matched_source_rows": matched_count,
        "duplicate_keys": 0,
        "null_keys": 0,
        "multi_date_races": 0,
    }


def _date_string(value: Any) -> str:
    return pd.Timestamp(value).date().isoformat()


def build_fold_windows(
    all_dates: pd.Index,
    target_dates: pd.Index,
    config: StrictPITConfig,
) -> list[FoldWindow]:
    all_dates = (
        pd.DatetimeIndex(pd.to_datetime(all_dates)).normalize().unique().sort_values()
    )
    target_dates = (
        pd.DatetimeIndex(pd.to_datetime(target_dates))
        .normalize()
        .unique()
        .sort_values()
    )
    start = pd.Timestamp(config.prediction_start)
    end = pd.Timestamp(config.prediction_end_exclusive)
    target_dates = target_dates[(target_dates >= start) & (target_dates < end)]
    if target_dates.empty:
        raise RuntimeError("strict-PIT target date universe is empty")

    folds: list[FoldWindow] = []
    for fold_id, offset in enumerate(
        range(0, len(target_dates), config.prediction_block_dates)
    ):
        prediction = target_dates[offset : offset + config.prediction_block_dates]
        prediction_start = prediction[0]
        history = all_dates[all_dates < prediction_start]
        required = config.calibration_block_dates + config.meta_block_dates
        if len(history) <= required:
            raise RuntimeError(f"fold {fold_id} has insufficient history dates")
        meta = history[-config.meta_block_dates :]
        calibration = history[-required : -config.meta_block_dates]
        train = history[:-required]
        window = FoldWindow(
            outer_fold=fold_id,
            train_start_date=_date_string(train[0]),
            train_end_date=_date_string(train[-1]),
            calibration_start_date=_date_string(calibration[0]),
            calibration_end_date=_date_string(calibration[-1]),
            meta_train_start_date=_date_string(meta[0]),
            meta_train_end_date=_date_string(meta[-1]),
            prediction_start_date=_date_string(prediction[0]),
            prediction_end_date=_date_string(prediction[-1]),
            train_dates=len(train),
            calibration_dates=len(calibration),
            meta_train_dates=len(meta),
            prediction_dates=len(prediction),
        )
        validate_window(window, config)
        folds.append(window)
    return folds


def validate_window(window: FoldWindow, config: StrictPITConfig) -> None:
    train_end = pd.Timestamp(window.train_end_date)
    calibration_start = pd.Timestamp(window.calibration_start_date)
    calibration_end = pd.Timestamp(window.calibration_end_date)
    meta_start = pd.Timestamp(window.meta_train_start_date)
    meta_end = pd.Timestamp(window.meta_train_end_date)
    prediction_start = pd.Timestamp(window.prediction_start_date)
    if not (
        train_end
        < calibration_start
        <= calibration_end
        < meta_start
        <= meta_end
        < prediction_start
    ):
        raise RuntimeError(f"non-causal strict-PIT fold window: {window}")
    if window.train_dates < config.min_train_dates:
        raise RuntimeError(f"fold {window.outer_fold} violates min_train_dates")
    if window.calibration_dates < config.min_calibration_dates:
        raise RuntimeError(f"fold {window.outer_fold} violates min_calibration_dates")
    if window.meta_train_dates < config.min_meta_dates:
        raise RuntimeError(f"fold {window.outer_fold} violates min_meta_dates")


def partition_masks(frame: pd.DataFrame, window: FoldWindow) -> dict[str, pd.Series]:
    date = pd.to_datetime(frame["race_date"], errors="coerce").dt.normalize()
    return {
        "train": (date >= pd.Timestamp(window.train_start_date))
        & (date <= pd.Timestamp(window.train_end_date)),
        "calibration": (date >= pd.Timestamp(window.calibration_start_date))
        & (date <= pd.Timestamp(window.calibration_end_date)),
        "meta": (date >= pd.Timestamp(window.meta_train_start_date))
        & (date <= pd.Timestamp(window.meta_train_end_date)),
        "prediction": (date >= pd.Timestamp(window.prediction_start_date))
        & (date <= pd.Timestamp(window.prediction_end_date)),
    }


def _race_count(frame: pd.DataFrame, mask: pd.Series) -> int:
    return int(frame.loc[mask, "race_id"].astype(str).nunique())


def validate_partition_counts(
    frame: pd.DataFrame,
    masks: dict[str, pd.Series],
    config: StrictPITConfig,
) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for name, mask in masks.items():
        result[name] = {"rows": int(mask.sum()), "races": _race_count(frame, mask)}
    if result["train"]["races"] < config.min_train_races:
        raise RuntimeError("strict-PIT train race warmup threshold is not met")
    if result["calibration"]["races"] < config.min_calibration_races:
        raise RuntimeError("strict-PIT calibration race threshold is not met")
    if result["meta"]["races"] < config.min_meta_races:
        raise RuntimeError("strict-PIT meta race threshold is not met")
    if result["prediction"]["races"] < 1:
        raise RuntimeError("strict-PIT prediction fold has no races")
    return result


def _segment_column(segment_type: str) -> str | None:
    return {
        "circuit": "circuit",
        "surface": "track_type",
        "condition": "track_condition",
        "distance": "distance_bin",
        "venue": "venue_code",
        "season": "season",
    }.get(segment_type)


def spec_mask(frame: pd.DataFrame, spec: dict[str, Any]) -> pd.Series:
    segment_type = str(spec.get("segment_type") or "global")
    if segment_type == "global":
        return pd.Series(True, index=frame.index)
    column = _segment_column(segment_type)
    if not column or column not in frame.columns:
        return pd.Series(False, index=frame.index)
    return frame[column].fillna("").astype(str) == str(spec.get("segment_value") or "")


def spec_min_train_rows(spec: dict[str, Any]) -> int:
    segment_type = str(spec.get("segment_type") or "global")
    if segment_type not in SEGMENT_MIN_TRAIN_ROWS:
        raise RuntimeError(f"unknown frozen segment type: {segment_type}")
    return SEGMENT_MIN_TRAIN_ROWS[segment_type]


def fit_platt(raw_probability: np.ndarray, labels: pd.Series) -> dict[str, Any]:
    probability = np.clip(np.asarray(raw_probability, dtype=float), 1e-6, 1.0 - 1e-6)
    y = pd.to_numeric(labels, errors="coerce").astype(int).to_numpy()
    if len(y) < 100 or len(np.unique(y)) < 2:
        return {
            "method": "identity",
            "coef": 1.0,
            "intercept": 0.0,
            "rows": int(len(y)),
        }
    logits = np.log(probability / (1.0 - probability)).reshape(-1, 1)
    model = LogisticRegression(C=10.0, solver="lbfgs", max_iter=500)
    model.fit(logits, y)
    return {
        "method": "platt",
        "coef": float(model.coef_[0, 0]),
        "intercept": float(model.intercept_[0]),
        "rows": int(len(y)),
        "positive_rows": int(y.sum()),
    }


def _fit_base_model(
    frame: pd.DataFrame,
    feature_names: list[str],
    numeric: list[str],
    categorical: list[str],
    spec: dict[str, Any],
    train_mask: pd.Series,
    device: str,
    random_state: int,
    sample_weight: pd.Series,
) -> tuple[Any, str]:
    target = str(spec["target"])
    algorithm = str(spec["algorithm"])
    y_column = TARGET_LABELS[target]
    actual_device = device if algorithm in {"lgbm", "xgb"} else "cpu"
    model = base_pipeline(algorithm, numeric, categorical, random_state, device=device)
    fit_kwargs = {"model__sample_weight": sample_weight.astype(float).to_numpy()}
    try:
        model.fit(
            frame.loc[train_mask, feature_names],
            frame.loc[train_mask, y_column].astype(int),
            **fit_kwargs,
        )
    except Exception:
        if device != "gpu" or algorithm not in {"lgbm", "xgb"}:
            raise
        actual_device = "cpu_fallback"
        model = base_pipeline(
            algorithm, numeric, categorical, random_state, device="cpu"
        )
        model.fit(
            frame.loc[train_mask, feature_names],
            frame.loc[train_mask, y_column].astype(int),
            **fit_kwargs,
        )
    return model, actual_device


def _target_weights(frame: pd.DataFrame, target: str, mask: pd.Series) -> pd.Series:
    selected = frame.loc[mask]
    weights = pd.Series(1.0, index=selected.index, dtype=float)
    if target == "longshot_place":
        positive = selected[TARGET_LABELS[target]].astype(int) > 0
        weights.loc[positive] = 2.5
    return weights


def _predict_model(
    model: Any, frame: pd.DataFrame, features: list[str], mask: pd.Series
) -> np.ndarray:
    if not mask.any():
        return np.empty(0, dtype=float)
    return np.asarray(model.predict_proba(frame.loc[mask, features])[:, 1], dtype=float)


def _run_base_specs(
    frame: pd.DataFrame,
    masks: dict[str, pd.Series],
    feature_names: list[str],
    numeric: list[str],
    categorical: list[str],
    legacy_specs: list[dict[str, Any]],
    fold_dir: Path,
    device: str,
    config: StrictPITConfig,
    status_path: Path,
    dataset_sha256: str = "TEST_DATASET",
    feature_contract_sha256: str = "TEST_FEATURE_CONTRACT",
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    meta_outputs = pd.DataFrame(index=frame.index[masks["meta"]])
    prediction_outputs = pd.DataFrame(index=frame.index[masks["prediction"]])
    model_records: list[dict[str, Any]] = []
    model_dir = fold_dir / "base_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    cached_segment_key: tuple[str, str] | None = None
    cached_segment_mask: pd.Series | None = None
    cached_row_evidence: dict[str, dict[str, Any]] | None = None

    for position, source_spec in enumerate(legacy_specs):
        spec = dict(source_spec)
        target = str(spec["target"])
        key = str(spec.get("stack_feature") or f"base_model_{position:03d}")
        segment_key = (
            str(spec.get("segment_type") or "global"),
            str(spec.get("segment_value") or ""),
        )
        if segment_key != cached_segment_key or cached_segment_mask is None:
            cached_segment_mask = spec_mask(frame, spec)
            cached_segment_key = segment_key
            cached_row_evidence = None
        segment = cached_segment_mask
        local = {name: mask & segment for name, mask in masks.items()}
        y_column = TARGET_LABELS[target]
        min_train_rows = spec_min_train_rows(spec)
        if cached_row_evidence is None:
            cached_row_evidence = {
                name: identity_evidence(frame, mask) for name, mask in local.items()
            }
        row_evidence = cached_row_evidence
        record: dict[str, Any] = {
            "position": position,
            "stack_feature": key,
            "target": target,
            "algorithm": str(spec["algorithm"]),
            "segment_type": str(spec["segment_type"]),
            "segment_value": str(spec["segment_value"]),
            "train_rows": int(local["train"].sum()),
            "calibration_rows": int(local["calibration"].sum()),
            "meta_rows": int(local["meta"].sum()),
            "prediction_rows": int(local["prediction"].sum()),
            "minimum_train_rows": min_train_rows,
            "actual_row_evidence": row_evidence,
            "status": "pending",
        }
        atomic_json(
            status_path,
            {
                "updated_at": now_iso(),
                "stage": "base_models",
                "outer_fold": int(fold_dir.name.split("_")[-1]),
                "model_position": position,
                "model_count": len(legacy_specs),
                "target": target,
                "segment": f"{spec['segment_type']}={spec['segment_value']}",
            },
        )
        print(
            f"[strict-pit] fold={int(fold_dir.name.split('_')[-1])} "
            f"base={position + 1}/{len(legacy_specs)} target={target} "
            f"segment={spec['segment_type']}:{spec['segment_value']}",
            flush=True,
        )
        train_labels = frame.loc[local["train"], y_column].astype(int)
        if (
            int(local["train"].sum()) < min_train_rows
            or train_labels.nunique() < 2
            or not local["prediction"].any()
        ):
            record["status"] = "not_applicable_or_insufficient_history"
            meta_outputs[key] = np.nan
            prediction_outputs[key] = np.nan
            model_records.append(record)
            continue

        weights = _target_weights(frame, target, local["train"])
        record["fit_payload_evidence"] = {
            "dataset_sha256": dataset_sha256,
            "feature_contract_sha256": feature_contract_sha256,
            "rows": row_evidence["train"],
            "label_sha256": vector_sha256(train_labels.to_numpy(dtype=np.int64)),
            "sample_weight_sha256": vector_sha256(weights.to_numpy(dtype=np.float64)),
        }
        record["fit_payload_evidence"]["sha256"] = canonical_sha256(
            record["fit_payload_evidence"]
        )
        model, actual_device = _fit_base_model(
            frame,
            feature_names,
            numeric,
            categorical,
            spec,
            local["train"],
            device,
            config.random_state,
            weights,
        )
        model_path = (
            model_dir / f"{position:03d}_{target}_{spec['segment_type']}.joblib"
        )
        joblib.dump(model, model_path)
        calibration_raw = _predict_model(
            model, frame, feature_names, local["calibration"]
        )
        calibration = fit_platt(
            calibration_raw, frame.loc[local["calibration"], y_column]
        )
        meta_raw = _predict_model(model, frame, feature_names, local["meta"])
        prediction_raw = _predict_model(
            model, frame, feature_names, local["prediction"]
        )
        meta_outputs[key] = np.nan
        prediction_outputs[key] = np.nan
        meta_outputs.loc[frame.index[local["meta"]], key] = _apply_calibration(
            meta_raw, calibration
        )
        prediction_outputs.loc[frame.index[local["prediction"]], key] = (
            _apply_calibration(prediction_raw, calibration)
        )
        record.update(
            {
                "status": "fitted",
                "device": actual_device,
                "model_path": model_path.relative_to(fold_dir).as_posix(),
                "model_sha256": sha256_file(model_path),
                "calibration": calibration,
                "calibration_fit_evidence": row_evidence["calibration"],
                "meta_score_evidence": row_evidence["meta"],
                "prediction_score_evidence": row_evidence["prediction"],
                "base_model_run_id": f"fold{int(fold_dir.name.split('_')[-1]):03d}_base{position:03d}",
                "calibrator_run_id": f"fold{int(fold_dir.name.split('_')[-1]):03d}_cal{position:03d}",
            }
        )
        model_records.append(record)
        print(
            f"[strict-pit] fold={int(fold_dir.name.split('_')[-1])} "
            f"base={position + 1}/{len(legacy_specs)} status={record['status']} "
            f"device={record.get('device', 'none')}",
            flush=True,
        )
        del model, calibration_raw, meta_raw, prediction_raw
        if position % 12 == 11:
            gc.collect()
    return meta_outputs, prediction_outputs, model_records


def _fit_stackers(
    frame: pd.DataFrame,
    masks: dict[str, pd.Series],
    meta_outputs: pd.DataFrame,
    prediction_outputs: pd.DataFrame,
    legacy_specs: list[dict[str, Any]],
    fold_dir: Path,
    config: StrictPITConfig,
    matrix_manifest: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    output = frame.loc[masks["prediction"], ["race_id", "umaban", "race_date"]].copy()
    stacker_records: list[dict[str, Any]] = []
    model_dir = fold_dir / "stackers"
    model_dir.mkdir(parents=True, exist_ok=True)
    meta_evidence = identity_evidence(frame, masks["meta"])
    prediction_evidence = identity_evidence(frame, masks["prediction"])
    for target_index, target in enumerate(TARGETS):
        keys = [
            str(spec.get("stack_feature"))
            for spec in legacy_specs
            if str(spec.get("target")) == target
        ]
        if not keys:
            raise RuntimeError(f"no frozen base specifications for {target}")
        labels = frame.loc[masks["meta"], TARGET_LABELS[target]].astype(int)
        if labels.nunique() < 2:
            raise RuntimeError(f"meta block has one class for {target}")
        stacker = stacking_pipeline(
            config.fixed_stacker_algorithm, config.random_state + target_index
        )
        stacker.fit(meta_outputs[keys], labels)
        model_path = model_dir / f"stack_{target}.joblib"
        joblib.dump(stacker, model_path)
        probability = stacker.predict_proba(prediction_outputs[keys])[:, 1]
        if not np.isfinite(probability).all():
            raise RuntimeError(f"non-finite strict-PIT stacker output for {target}")
        output[f"prob_{target}"] = np.clip(probability, 1e-6, 1.0 - 1e-6)
        stacker_records.append(
            {
                "target": target,
                "algorithm": config.fixed_stacker_algorithm,
                "selection_method": "fixed_before_training_for_methodological_simplicity_and_stability",
                "selection_used_legacy_performance": False,
                "feature_keys": keys,
                "meta_rows": int(len(labels)),
                "meta_races": int(frame.loc[masks["meta"], "race_id"].nunique()),
                "actual_meta_fit_evidence": meta_evidence,
                "actual_prediction_score_evidence": prediction_evidence,
                "input_matrix_manifest": matrix_manifest or {},
                "model_path": model_path.relative_to(fold_dir).as_posix(),
                "model_sha256": sha256_file(model_path),
                "stacker_run_id": f"fold{int(fold_dir.name.split('_')[-1]):03d}_stack_{target}",
            }
        )

    win_sum = output.groupby("race_id")["prob_win"].transform("sum")
    fallback = 1.0 / output.groupby("race_id")["race_id"].transform("size")
    output["prob_win"] = np.where(win_sum > 0, output["prob_win"] / win_sum, fallback)
    output["prob_place"] = _normalize_place_probabilities(
        output,
        pd.Series(
            np.maximum(
                output["prob_place"].to_numpy(dtype=float),
                output["prob_win"].to_numpy(dtype=float),
            ),
            index=output.index,
        ),
    )
    output["prob_longshot_place"] = output["prob_longshot_place"].clip(0.0, 1.0)
    output["win_rank_model"] = output.groupby("race_id")["prob_win"].rank(
        ascending=False, method="first"
    )
    output["place_rank_model"] = output.groupby("race_id")["prob_place"].rank(
        ascending=False, method="first"
    )
    output["longshot_rank_model"] = output.groupby("race_id")[
        "prob_longshot_place"
    ].rank(ascending=False, method="first")
    probability_columns = ["prob_win", "prob_place", "prob_longshot_place"]
    if not np.isfinite(output[probability_columns].to_numpy(dtype=float)).all():
        raise RuntimeError(
            "strict-PIT normalized probabilities contain non-finite values"
        )
    return output, stacker_records


def _partition_identity(frame: pd.DataFrame, mask: pd.Series) -> dict[str, Any]:
    return identity_evidence(frame, mask)


def run_fold(
    frame: pd.DataFrame,
    window: FoldWindow,
    feature_names: list[str],
    numeric: list[str],
    categorical: list[str],
    legacy_specs: list[dict[str, Any]],
    run_dir: Path,
    device: str,
    config: StrictPITConfig,
    run_binding_sha256: str,
    preregistration_sha256: str,
    dataset_sha256: str,
    feature_contract_sha256: str,
) -> tuple[Path, Path]:
    fold_dir = run_dir / f"fold_{window.outer_fold:03d}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    completed = fold_dir / "complete.json"
    oof_path = fold_dir / "strict_pit_oof.parquet"
    lineage_path = fold_dir / "strict_pit_lineage.parquet"
    if completed.exists() and oof_path.exists() and lineage_path.exists():
        marker = json.loads(completed.read_text(encoding="utf-8"))
        required_hashes = {
            "oof_sha256": sha256_file(oof_path),
            "lineage_sha256": sha256_file(lineage_path),
            "run_binding_sha256": run_binding_sha256,
            "preregistration_sha256": preregistration_sha256,
            "window_sha256": canonical_sha256(asdict(window)),
        }
        manifest_files = {
            "partition_manifest_sha256": fold_dir / "partition_manifest.json",
            "base_model_manifest_sha256": fold_dir / "base_model_manifest.json",
            "calibration_manifest_sha256": fold_dir / "calibration_manifest.json",
            "stacker_manifest_sha256": fold_dir / "stacker_manifest.json",
            "base_matrix_manifest_sha256": fold_dir / "base_matrix_manifest.json",
            "meta_matrix_sha256": fold_dir / "base_meta_outputs.parquet",
            "prediction_matrix_sha256": fold_dir / "base_prediction_outputs.parquet",
        }
        required_hashes.update(
            {
                name: sha256_file(path)
                for name, path in manifest_files.items()
                if path.exists()
            }
        )
        if len(required_hashes) == 12 and all(
            marker.get(name) == value for name, value in required_hashes.items()
        ):
            base_records = json.loads(
                (fold_dir / "base_model_manifest.json").read_text(encoding="utf-8")
            )
            stacker_records = json.loads(
                (fold_dir / "stacker_manifest.json").read_text(encoding="utf-8")
            )
            for record in [*base_records, *stacker_records]:
                if record.get("status") not in {None, "fitted"}:
                    continue
                model_relative = record.get("model_path")
                if not model_relative:
                    if record.get("status") == "fitted" or "stacker_run_id" in record:
                        raise RuntimeError(
                            f"completed fold model path is missing: {fold_dir}"
                        )
                    continue
                model_path = fold_dir / str(model_relative)
                if not model_path.exists() or record.get("model_sha256") != sha256_file(
                    model_path
                ):
                    raise RuntimeError(
                        f"completed fold model artifact drift: {model_path}"
                    )
            return oof_path, lineage_path
        raise RuntimeError(f"completed fold binding/hash drift: {fold_dir}")

    masks = partition_masks(frame, window)
    masks["prediction"] &= frame["__strict_target__"].astype(bool)
    counts = validate_partition_counts(frame, masks, config)
    partition_manifest = {
        name: _partition_identity(frame, mask) for name, mask in masks.items()
    }
    atomic_json(fold_dir / "partition_manifest.json", partition_manifest)

    meta_outputs, prediction_outputs, base_records = _run_base_specs(
        frame,
        masks,
        feature_names,
        numeric,
        categorical,
        legacy_specs,
        fold_dir,
        device,
        config,
        run_dir / "status.json",
        dataset_sha256,
        feature_contract_sha256,
    )
    atomic_json(fold_dir / "base_model_manifest.json", base_records)
    meta_matrix_path = fold_dir / "base_meta_outputs.parquet"
    prediction_matrix_path = fold_dir / "base_prediction_outputs.parquet"
    meta_matrix = frame.loc[masks["meta"], ["race_id", "umaban", "race_date"]].join(
        meta_outputs
    )
    prediction_matrix = frame.loc[
        masks["prediction"], ["race_id", "umaban", "race_date"]
    ].join(prediction_outputs)
    meta_matrix.to_parquet(meta_matrix_path, index=False)
    prediction_matrix.to_parquet(prediction_matrix_path, index=False)
    matrix_manifest = {
        "feature_columns": list(meta_outputs.columns),
        "meta": {
            "path": meta_matrix_path.name,
            "sha256": sha256_file(meta_matrix_path),
            "row_evidence": partition_manifest["meta"],
        },
        "prediction": {
            "path": prediction_matrix_path.name,
            "sha256": sha256_file(prediction_matrix_path),
            "row_evidence": partition_manifest["prediction"],
        },
    }
    atomic_json(fold_dir / "base_matrix_manifest.json", matrix_manifest)
    atomic_json(
        fold_dir / "calibration_manifest.json",
        [
            {
                "position": record["position"],
                "target": record["target"],
                "segment_type": record["segment_type"],
                "segment_value": record["segment_value"],
                "status": record["status"],
                "calibrator_run_id": record.get("calibrator_run_id"),
                "calibration": record.get("calibration"),
                "actual_base_train_evidence": record["actual_row_evidence"]["train"],
                "actual_calibration_fit_evidence": record["actual_row_evidence"][
                    "calibration"
                ],
                "actual_meta_score_evidence": record["actual_row_evidence"]["meta"],
                "actual_prediction_score_evidence": record["actual_row_evidence"][
                    "prediction"
                ],
            }
            for record in base_records
        ],
    )
    oof, stacker_records = _fit_stackers(
        frame,
        masks,
        meta_outputs,
        prediction_outputs,
        legacy_specs,
        fold_dir,
        config,
        matrix_manifest,
    )
    atomic_json(fold_dir / "stacker_manifest.json", stacker_records)
    oof["outer_fold"] = window.outer_fold
    oof.to_parquet(oof_path, index=False)

    prediction_races = oof[["race_id", "race_date"]].drop_duplicates("race_id").copy()
    lineage = prediction_races.assign(
        outer_fold=window.outer_fold,
        train_start_date=window.train_start_date,
        train_end_date=window.train_end_date,
        calibration_start_date=window.calibration_start_date,
        calibration_end_date=window.calibration_end_date,
        meta_train_start_date=window.meta_train_start_date,
        meta_train_end_date=window.meta_train_end_date,
        prediction_date=lambda x: pd.to_datetime(x["race_date"]).dt.date.astype(str),
        base_model_run_id=f"fold{window.outer_fold:03d}_base_manifest",
        calibrator_run_id=f"fold{window.outer_fold:03d}_calibration_manifest",
        stacker_run_id=f"fold{window.outer_fold:03d}_fixed_logistic",
        base_train_entry_hash=partition_manifest["train"]["entry_date_sha256"],
        calibration_entry_hash=partition_manifest["calibration"]["entry_date_sha256"],
        meta_train_entry_hash=partition_manifest["meta"]["entry_date_sha256"],
        prediction_entry_hash=partition_manifest["prediction"]["entry_date_sha256"],
    ).drop(columns=["race_date"])
    lineage.to_parquet(lineage_path, index=False)
    completion_payload = {
        "completed_at": now_iso(),
        "window": asdict(window),
        "window_sha256": canonical_sha256(asdict(window)),
        "run_binding_sha256": run_binding_sha256,
        "preregistration_sha256": preregistration_sha256,
        "partition_counts": counts,
        "oof_sha256": sha256_file(oof_path),
        "lineage_sha256": sha256_file(lineage_path),
        "partition_manifest_sha256": sha256_file(fold_dir / "partition_manifest.json"),
        "base_model_manifest_sha256": sha256_file(
            fold_dir / "base_model_manifest.json"
        ),
        "calibration_manifest_sha256": sha256_file(
            fold_dir / "calibration_manifest.json"
        ),
        "stacker_manifest_sha256": sha256_file(fold_dir / "stacker_manifest.json"),
        "base_matrix_manifest_sha256": sha256_file(
            fold_dir / "base_matrix_manifest.json"
        ),
        "meta_matrix_sha256": sha256_file(meta_matrix_path),
        "prediction_matrix_sha256": sha256_file(prediction_matrix_path),
    }
    atomic_json(completed, completion_payload)
    return oof_path, lineage_path


def load_training_data(
    dataset_path: Path,
    legacy_manifest: dict[str, Any],
) -> tuple[
    pd.DataFrame, list[str], list[str], list[str], dict[str, Any], dict[str, Any]
]:
    features = list(legacy_manifest.get("feature_columns") or [])
    auxiliary = {
        "race_id",
        "umaban",
        "race_date",
        "horse_key",
        "is_win",
        "is_place",
        "popularity",
        "circuit",
        "track_type",
        "track_condition",
        "distance_bin",
        "venue_code",
        "season",
    }
    requested = list(dict.fromkeys(features + sorted(auxiliary)))
    available = set(pd.read_csv(dataset_path, nrows=0).columns)
    missing = [column for column in requested if column not in available]
    if missing:
        raise RuntimeError(f"strict-PIT Dataset is missing required columns: {missing}")
    frame = pd.read_csv(
        dataset_path,
        usecols=requested,
        dtype={
            "race_id": "string[pyarrow]",
            "umaban": "string[pyarrow]",
            "venue_code": "string[pyarrow]",
            "horse_key": "string[pyarrow]",
        },
        dtype_backend="pyarrow",
        low_memory=False,
    )
    frame, sanitation = exclude_frozen_malformed_entries(frame, "dataset")
    frame["race_date"] = pd.to_datetime(
        frame["race_date"], errors="coerce"
    ).dt.normalize()
    if frame["race_date"].isna().any():
        raise RuntimeError(
            f"Dataset has {int(frame['race_date'].isna().sum())} null race_date rows"
        )
    if frame[["is_win", "is_place"]].isna().any().any():
        raise RuntimeError("Dataset has null target labels required by Strict-PIT")
    features, numeric, categorical = validate_standard_feature_contract(
        frame, legacy_manifest
    )
    remediation = enforce_date_atomic_historical_features(frame)
    frame, _ = add_longshot_label(frame)
    for column in categorical:
        frame[column] = frame[column].fillna("").astype("string[pyarrow]")
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(np.float32)
    keep = list(
        dict.fromkeys(
            [
                "race_id",
                "umaban",
                "race_date",
                "horse_key",
                "is_win",
                "is_place",
                "is_longshot_place",
            ]
            + sorted(
                auxiliary
                - {
                    "race_id",
                    "umaban",
                    "race_date",
                    "horse_key",
                    "is_win",
                    "is_place",
                    "popularity",
                }
            )
            + features
        )
    )
    frame = frame[keep]
    return frame, features, numeric, categorical, remediation, sanitation


def load_target_frame(source_oof_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    source = pd.read_csv(
        source_oof_path,
        usecols=["race_id", "umaban"],
        dtype={"race_id": str, "umaban": str},
        low_memory=False,
    )
    return exclude_frozen_malformed_entries(source, "source_oof")


def build_run_binding(
    dataset_path: Path,
    source_oof_path: Path,
    legacy_manifest_path: Path,
    run_dir: Path,
    preregistration_sha256: str,
    features: list[str],
    numeric: list[str],
    categorical: list[str],
) -> tuple[dict[str, Any], str]:
    root = legacy_manifest_path.resolve().parents[2]
    code_paths = {
        "strict_pit_oof": Path(__file__).resolve(),
        "strict_pit_audit": Path(__file__).with_name("strict_pit_audit.py").resolve(),
        "strict_pit_preregistration": Path(__file__)
        .with_name("strict_pit_preregistration.py")
        .resolve(),
        "train": root / "raceai_system/train.py",
        "stacking": root / "raceai_system/stacking.py",
        "dataset": root / "raceai_system/dataset.py",
        "order_models": root / "raceai_system/order_models.py",
        "fast_dataset": root / "raceai_system/fast_dataset.py",
        "modeling": root / "raceai_system/modeling.py",
    }
    research_assets = {
        name: run_dir / name
        for name in [
            "upstream_feature_inventory.csv",
            "standard_feature_inventory.csv",
            "upstream_artifact_manifest.json",
            "strict_pit_fold_manifest.json",
            "strict_pit_preregistration.lock.json",
            "strict_pit_preflight.json",
            "protected_artifacts_before.json",
        ]
    }
    binding = {
        "schema_version": "raceai_strict_pit_run_binding_v3",
        "inputs": {
            "dataset": {
                "path": str(dataset_path.resolve()),
                "sha256": sha256_file(dataset_path),
            },
            "source_oof": {
                "path": str(source_oof_path.resolve()),
                "sha256": sha256_file(source_oof_path),
            },
            "legacy_manifest": {
                "path": str(legacy_manifest_path.resolve()),
                "sha256": sha256_file(legacy_manifest_path),
            },
            "preregistration_sha256": preregistration_sha256,
        },
        "code": {
            name: {"path": str(path), "sha256": sha256_file(path)}
            for name, path in code_paths.items()
        },
        "research_assets": {
            name: {"path": str(path.resolve()), "sha256": sha256_file(path)}
            for name, path in research_assets.items()
        },
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "feature_contract": {
            "features": features,
            "numeric": numeric,
            "categorical": categorical,
            "sha256": canonical_sha256(
                {"features": features, "numeric": numeric, "categorical": categorical}
            ),
        },
    }
    binding_path = run_dir / "run_binding.json"
    if binding_path.exists():
        existing = json.loads(binding_path.read_text(encoding="utf-8"))
        if existing != binding:
            raise RuntimeError("strict-PIT run binding changed; resume is forbidden")
    else:
        atomic_json(binding_path, binding)
    return binding, sha256_file(binding_path)


def run_generation(
    dataset_path: Path,
    source_oof_path: Path,
    legacy_manifest_path: Path,
    run_dir: Path,
    device: str,
    config: StrictPITConfig,
) -> dict[str, Any]:
    prereg_path = run_dir / "strict_pit_preregistration.json"
    prereg_lock_path = run_dir / "strict_pit_preregistration.lock.json"
    if not prereg_path.exists():
        raise RuntimeError(
            "strict-PIT preregistration must be frozen before generation"
        )
    if not prereg_lock_path.exists():
        raise RuntimeError("strict-PIT preregistration lock is missing")
    if not (run_dir / "protected_artifacts_before.json").exists():
        raise RuntimeError(
            "protected artifact snapshot must be frozen before generation"
        )
    prereg_lock = json.loads(prereg_lock_path.read_text(encoding="utf-8"))
    if prereg_lock.get("sha256") != sha256_file(prereg_path):
        raise RuntimeError("strict-PIT preregistration changed after freezing")
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    if prereg.get("config") != asdict(config):
        raise RuntimeError(
            "runtime strict-PIT config differs from frozen preregistration"
        )
    validate_protected_snapshot(
        run_dir / "protected_artifacts_before.json",
        prereg.get("protected_artifact_contract") or {},
    )

    frozen = prereg.get("frozen_inputs") or {}
    actual_frozen = {
        "dataset_sha256": sha256_file(dataset_path),
        "source_oof_sha256": sha256_file(source_oof_path),
        "standard_manifest_sha256": sha256_file(legacy_manifest_path),
    }
    for name, actual in actual_frozen.items():
        if frozen.get(name) != actual:
            raise RuntimeError(f"frozen Strict-PIT input mismatch for {name}: {actual}")

    legacy_manifest = json.loads(legacy_manifest_path.read_text(encoding="utf-8"))
    legacy_specs = list(legacy_manifest.get("models") or [])
    if len(legacy_specs) != 129:
        raise RuntimeError(
            f"expected 129 frozen base model specifications, got {len(legacy_specs)}"
        )
    if frozen.get("standard_model_spec_sha256") != canonical_sha256(legacy_specs):
        raise RuntimeError("frozen Standard model specifications changed")

    atomic_json(
        run_dir / "status.json",
        {"updated_at": now_iso(), "stage": "loading_restricted_dataset_columns"},
    )
    print("[strict-pit] loading full frozen dataset", flush=True)
    frame, features, numeric, categorical, remediation, dataset_sanitation = (
        load_training_data(dataset_path, legacy_manifest)
    )
    feature_contract_sha256 = canonical_sha256(
        {"features": features, "numeric": numeric, "categorical": categorical}
    )
    if frozen.get("standard_feature_contract_sha256") != feature_contract_sha256:
        raise RuntimeError("frozen Standard feature contract changed")
    source, source_sanitation = load_target_frame(source_oof_path)
    preflight = validate_key_integrity(frame, source)
    inventory_path = run_dir / "standard_feature_inventory.csv"
    if not inventory_path.exists():
        raise RuntimeError("upstream feature inventory is missing")
    inventory = pd.read_csv(inventory_path)
    if set(inventory.get("category", pd.Series(dtype=str)).astype(str)) - {
        "A",
        "B",
        "E",
    }:
        raise RuntimeError(
            "Standard feature inventory contains unknown/upstream category"
        )
    standard_inventory = inventory
    if list(standard_inventory["column"]) != features:
        raise RuntimeError("Standard 149 feature lineage is incomplete")
    preflight_payload = {
        "schema_version": "raceai_strict_pit_preflight_v2",
        "key_integrity": preflight,
        "input_sanitation": {
            "dataset": dataset_sanitation,
            "source_oof": source_sanitation,
        },
        "date_atomic_historical_remediation": remediation,
        "feature_contract": {
            "features": len(features),
            "numeric": len(numeric),
            "categorical": len(categorical),
            "sha256": canonical_sha256(
                {"features": features, "numeric": numeric, "categorical": categorical}
            ),
        },
        "feature_lineage": {
            "standard_features": int(len(standard_inventory)),
            "unknown_features": 0,
            "categories": standard_inventory["category"]
            .value_counts()
            .sort_index()
            .to_dict(),
        },
    }
    freeze_preflight(run_dir, preflight_payload)

    source_key_index = pd.MultiIndex.from_frame(source[["race_id", "umaban"]])
    frame_keys = pd.MultiIndex.from_frame(frame[["race_id", "umaban"]])
    frame["__strict_target__"] = frame_keys.isin(source_key_index)
    if int(frame["__strict_target__"].sum()) != len(source):
        raise RuntimeError("source OOF target membership changed after preflight")
    target_dates = frame.loc[frame["__strict_target__"], "race_date"].dropna().unique()
    del frame_keys, source_key_index, source
    gc.collect()
    windows = build_fold_windows(
        frame["race_date"].dropna().unique(), target_dates, config
    )
    frozen_folds = prereg.get("folds") or []
    if frozen_folds != [asdict(window) for window in windows]:
        raise RuntimeError("computed folds differ from frozen preregistration")

    run_binding, run_binding_sha256 = build_run_binding(
        dataset_path,
        source_oof_path,
        legacy_manifest_path,
        run_dir,
        str(prereg_lock["sha256"]),
        features,
        numeric,
        categorical,
    )

    fold_oof: list[Path] = []
    fold_lineage: list[Path] = []
    for window in windows:
        print(
            f"[strict-pit] outer_fold={window.outer_fold + 1}/{len(windows)} "
            f"prediction={window.prediction_start_date}..{window.prediction_end_date}",
            flush=True,
        )
        atomic_json(
            run_dir / "status.json",
            {
                "updated_at": now_iso(),
                "stage": "outer_fold",
                "outer_fold": window.outer_fold,
                "fold_count": len(windows),
                "prediction_start": window.prediction_start_date,
                "prediction_end": window.prediction_end_date,
            },
        )
        oof_path, lineage_path = run_fold(
            frame,
            window,
            features,
            numeric,
            categorical,
            legacy_specs,
            run_dir,
            device,
            config,
            run_binding_sha256,
            str(prereg_lock["sha256"]),
            str(run_binding["inputs"]["dataset"]["sha256"]),
            str(run_binding["feature_contract"]["sha256"]),
        )
        fold_oof.append(oof_path)
        fold_lineage.append(lineage_path)

    atomic_json(
        run_dir / "status.json", {"updated_at": now_iso(), "stage": "finalizing_oof"}
    )
    oof = pd.concat([pd.read_parquet(path) for path in fold_oof], ignore_index=True)
    oof = oof.sort_values(["race_date", "race_id", "umaban"]).reset_index(drop=True)
    duplicate_rows = int(oof.duplicated(["race_id", "umaban"]).sum())
    if duplicate_rows:
        raise RuntimeError(
            f"strict-PIT OOF contains {duplicate_rows} duplicate entries"
        )
    if len(oof) != int(preflight["source_rows"]):
        raise RuntimeError(
            f"strict-PIT final OOF row coverage mismatch: {len(oof)} != {preflight['source_rows']}"
        )
    probability_columns = ["prob_win", "prob_place", "prob_longshot_place"]
    if not np.isfinite(oof[probability_columns].to_numpy(dtype=float)).all():
        raise RuntimeError("strict-PIT final OOF contains non-finite probabilities")
    if (
        ((oof[probability_columns] < 0.0) | (oof[probability_columns] > 1.0))
        .any()
        .any()
    ):
        raise RuntimeError("strict-PIT final OOF contains out-of-range probabilities")
    race_sizes = oof.groupby("race_id")["race_id"].transform("size").astype(float)
    win_sums = oof.groupby("race_id")["prob_win"].transform("sum")
    place_sums = oof.groupby("race_id")["prob_place"].transform("sum")
    if not np.isclose(win_sums.to_numpy(dtype=float), 1.0, atol=1e-6).all():
        raise RuntimeError(
            "strict-PIT final OOF has invalid per-race win probability sums"
        )
    if not np.isclose(
        place_sums.to_numpy(dtype=float),
        np.minimum(3.0, race_sizes.to_numpy(dtype=float)),
        atol=1e-6,
    ).all():
        raise RuntimeError(
            "strict-PIT final OOF has invalid per-race place probability sums"
        )
    final_oof_path = run_dir / "strict_pit_oof.parquet"
    oof.to_parquet(final_oof_path, index=False)
    lineage = pd.concat(
        [pd.read_parquet(path) for path in fold_lineage], ignore_index=True
    )
    lineage = lineage.sort_values(["prediction_date", "race_id"]).reset_index(drop=True)
    final_lineage_path = run_dir / "strict_pit_lineage.parquet"
    lineage.to_parquet(final_lineage_path, index=False)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at": now_iso(),
        "status": "AWAITING_INDEPENDENT_LEAKAGE_AUDIT",
        "config": asdict(config),
        "dataset": {
            "path": str(dataset_path.resolve()),
            "sha256": sha256_file(dataset_path),
        },
        "legacy_source_oof": {
            "path": str(source_oof_path.resolve()),
            "sha256": sha256_file(source_oof_path),
        },
        "legacy_manifest": {
            "path": str(legacy_manifest_path.resolve()),
            "sha256": sha256_file(legacy_manifest_path),
        },
        "rows": int(len(oof)),
        "races": int(oof["race_id"].nunique()),
        "date_min": _date_string(oof["race_date"].min()),
        "date_max": _date_string(oof["race_date"].max()),
        "outer_folds": len(windows),
        "feature_count": len(features),
        "feature_contract_sha256": canonical_sha256(
            {"features": features, "numeric": numeric, "categorical": categorical}
        ),
        "base_model_specs": len(legacy_specs),
        "fixed_stacker": config.fixed_stacker_algorithm,
        "oof_path": final_oof_path.name,
        "oof_sha256": sha256_file(final_oof_path),
        "lineage_path": final_lineage_path.name,
        "lineage_sha256": sha256_file(final_lineage_path),
        "run_binding_sha256": run_binding_sha256,
        "preflight_sha256": sha256_file(run_dir / "strict_pit_preflight.json"),
        "production_connection": 0,
    }
    atomic_json(run_dir / "strict_pit_oof_manifest.json", manifest)
    atomic_json(
        run_dir / "status.json", {"updated_at": now_iso(), "stage": manifest["status"]}
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--source-oof", required=True)
    parser.add_argument("--legacy-manifest", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    args = parser.parse_args()
    result = run_generation(
        Path(args.dataset),
        Path(args.source_oof),
        Path(args.legacy_manifest),
        Path(args.run_dir),
        args.device,
        StrictPITConfig(),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
