from __future__ import annotations

import argparse
import importlib.metadata
import json
import os  # noqa: F401
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from .artifact_lock import (
    build_artifact_metadata,
    freeze_artifact_file,
    freeze_dataset_snapshot,
    publish_json_if_newer,
    repository_root,
    write_immutable_json,
)
from .dataset import CURRENT_RACE_WEIGHT_FEATURES, feature_columns, load_features
from .modeling import _normalize_place_probabilities
from .stacking import stacking_feature_name, train_stacking_target

warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
warnings.filterwarnings(
    "ignore", message="Could not find the number of physical cores.*"
)

try:
    from lightgbm import LGBMClassifier
except Exception:  # pragma: no cover
    LGBMClassifier = None

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover
    XGBClassifier = None


TARGET_LABELS = {
    "win": "is_win",
    "place": "is_place",
    "longshot_place": "is_longshot_place",
}


def train_corrected_models(
    root: str | Path, output_dir: str | Path, *, rebuild_win=False
) -> Path:
    """Rebuild auxiliary operational heads on the adopted, result-free 79 features."""
    from .artifact_lock import sha256_file, workspace_job_lock
    from .offline_helpers import save_json, utc_now
    from .research_inputs.predict79 import bound_path, encode_features, load_model
    from .utils import require_operation_approval

    require_operation_approval(root, operation="operations")
    root = Path(root).resolve()
    output = Path(output_dir).resolve()
    if not output.is_relative_to(root / "models/challengers"):
        raise ValueError("Keep rebuilt models isolated under models/challengers")
    source = root / "models/challengers/p1_win_recovery_v1/manifest.json"
    manifest = json.loads(source.read_text(encoding="utf-8"))
    base, contract = load_model(root, manifest)
    feature_path = root / "data/features/jra79/features.parquet"
    status = {
        "state": "TRAINING",
        "started_at_utc": utc_now().isoformat(),
        "automatic_promotion": False,
        "new_research": False,
    }
    with workspace_job_lock(root, "corrected_operational_training", timeout_seconds=0):
        if output.exists():
            raise ValueError(
                "Preserve existing training output; choose a new run directory"
            )
        output.mkdir(parents=True)
        save_json(output / "status.json", status)
        try:
            features = pd.read_parquet(feature_path)
            raw = pd.read_parquet(bound_path(root, manifest["base_history"]))
            training_sources = [
                {
                    "path": str(feature_path.relative_to(root)),
                    "sha256": sha256_file(feature_path),
                }
            ]
            if rebuild_win:
                feature_parts = [features]
                result_parts = [raw]
                today = pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y%m%d")
                from .research_inputs.predict79 import frame_sha

                for state_path in sorted(
                    (root / "data/collector/win_recovery").glob("day_*.json")
                ):
                    state = json.loads(state_path.read_text(encoding="utf-8"))
                    if state["date"] >= today:
                        continue
                    for receipt in state.get("live", []):
                        binding = receipt.get("feature_file")
                        result_binding = state.get("result_files", {}).get(
                            receipt["race_id"]
                        )
                        if (
                            not receipt.get("valid_prestart")
                            or not binding
                            or not result_binding
                        ):
                            continue
                        frame = pd.read_parquet(bound_path(root, binding))
                        if frame_sha(frame) != receipt["features_sha256"]:
                            raise ValueError("Committed training features changed")
                        feature_parts.append(frame)
                        result_parts.append(
                            pd.read_parquet(bound_path(root, result_binding))
                        )
                        training_sources.append(binding)
                features = pd.concat(feature_parts, ignore_index=True, sort=False)
                raw = pd.concat(result_parts, ignore_index=True, sort=False)
                if (
                    features.duplicated(["race_id", "umaban", "horse_id"]).any()
                    or raw.duplicated(["race_id", "umaban", "horse_id"]).any()
                ):
                    raise ValueError("Repeated operational training identity")
            keys = ["race_id", "umaban", "horse_id"]
            labels = features[keys + ["race_date"]].merge(
                raw[keys + ["finish_position", "popularity", "race_kind"]],
                on=keys,
                how="left",
                validate="one_to_one",
            )
            keep = labels.race_kind.eq("FLAT") & labels.finish_position.notna()
            features = features.loc[keep].reset_index(drop=True)
            labels = labels.loc[keep].reset_index(drop=True)
            matrix = encode_features(features, base)
            dates = pd.to_datetime(labels.race_date).dt.normalize()
            unique = sorted(dates.unique())
            if len(unique) < 20 or dates.max() >= pd.Timestamp.now().normalize():
                raise ValueError("Insufficient or unfinished training dates")
            cutoff = pd.Timestamp(unique[int(len(unique) * 0.8)])
            earlier = dates.lt(cutoff)
            later = ~earlier  # noqa: F841
            params = dict(
                json.loads(
                    (
                        root / "models/research_baseline79/model_manifest.json"
                    ).read_text()
                )["parameters"]
            )
            models = {}
            validation = {}
            challenger_win = None
            for target in (("win",) if rebuild_win else ()) + (
                "second",
                "third",
                "place",
            ):
                valid = pd.Series(True, index=labels.index)
                if target == "win":
                    y = labels.finish_position.eq(1)
                elif target == "second":
                    y = labels.finish_position.eq(2)
                elif target == "third":
                    y = labels.finish_position.eq(3)
                else:
                    y = labels.finish_position.le(3)
                    if target == "longshot_place":
                        popularity = pd.to_numeric(labels.popularity, errors="coerce")
                        valid = popularity.notna()
                        y = y & popularity.ge(8)
                observed_dates = sorted(dates.loc[valid].unique())
                if len(observed_dates) < 20:
                    raise ValueError("Insufficient observed race days for " + target)
                target_cutoff = pd.Timestamp(
                    observed_dates[int(len(observed_dates) * 0.8)]
                )
                train = dates.lt(target_cutoff) & valid
                test = dates.ge(target_cutoff) & valid
                if (
                    train.sum() < 1000
                    or test.sum() < 1000
                    or y.loc[train].nunique() != 2
                    or y.loc[test].nunique() != 2
                ):
                    raise ValueError("Incomplete observed labels for " + target)
                estimator = LGBMClassifier(**params)
                estimator.fit(matrix.loc[train], y.loc[train].astype(int))
                p = estimator.predict_proba(matrix.loc[test])[:, 1]
                if not np.isfinite(p).all() or (p <= 0).any() or (p >= 1).any():
                    raise ValueError("Invalid validation probabilities: " + target)
                reference = np.full(test.sum(), float(y.loc[train].mean()))
                measured = {
                    "log_loss": float(log_loss(y.loc[test], p)),
                    "brier": float(brier_score_loss(y.loc[test], p)),
                }
                constant = {
                    "log_loss": float(log_loss(y.loc[test], reference)),
                    "brier": float(brier_score_loss(y.loc[test], reference)),
                }
                if any(measured[k] > constant[k] + 1e-10 for k in measured):
                    raise ValueError("Temporal non-regression failed: " + target)
                validation[target] = {
                    "measured": measured,
                    "constant_prior": constant,
                    "rows": int(test.sum()),
                    "cutoff": str(target_cutoff.date()),
                    "observed_label_rows": int(valid.sum()),
                    "observed_race_days": len(observed_dates),
                }
                status.update(target=target, validation=validation)
                save_json(output / "status.json", status)
                final = LGBMClassifier(**params)
                final.fit(matrix.loc[valid], y.loc[valid].astype(int))
                if target == "win":
                    challenger_win = final
                else:
                    models[target] = final
            artifact = output / "heads.joblib"
            joblib.dump(
                {
                    "models": models,
                    "columns": base["columns"],
                    "challenger_win": challenger_win,
                },
                artifact,
            )
            result = {
                "version": "corrected79_operational_heads_v1",
                "scope": "JRA_FLAT_ORDER_TOP3",
                "status": "OFFLINE_FUNCTIONAL_GATES_PASS",
                "artifact": {
                    "path": str(artifact.relative_to(root)),
                    "sha256": sha256_file(artifact),
                },
                "base_model_sha256": manifest["model"]["sha256"],
                "feature_contract_sha256": manifest["feature_contract"]["sha256"],
                "features_sha256": sha256_file(feature_path),
                "validation_role": "REUSED_HISTORICAL_DEVELOPMENT",
                "training_feature_sources": training_sources,
                "challenger_win_rebuilt": rebuild_win,
                "validation_cutoff": str(cutoff.date()),
                "validation": validation,
                "parameters": params,
                "place_definition": "finish_position <= 3; not a payout guarantee",
                "longshot_definition": "top3 and observed final popularity >= 8; missing popularity excluded",
                "unavailable_targets": {
                    "longshot_place": "Prior fixed-parameter rebuild failed temporal non-regression; no proxy, old model fallback or automatic retry"
                },
                "automatic_promotion": False,
                "purchase_enabled": False,
            }
            save_json(output / "manifest.json", result)
            status.update(
                state="COMPLETE",
                completed_at_utc=utc_now().isoformat(),
                manifest=str(output / "manifest.json"),
            )
            return output / "manifest.json"
        except Exception as exc:
            status.update(state="FAILED", error=str(exc), error_type=type(exc).__name__)
            raise
        finally:
            save_json(output / "status.json", status)


def _dependency_lock() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in ["numpy", "pandas", "scikit-learn", "joblib", "lightgbm", "xgboost"]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def _split_by_race_date(
    df: pd.DataFrame, test_size: float
) -> tuple[pd.Series, pd.Series]:
    dates = pd.to_datetime(df["race_date"], errors="coerce").dt.normalize()
    unique_dates = pd.Index(dates.dropna().unique()).sort_values()
    if len(unique_dates) < 2:
        raise ValueError("temporal split requires at least two race dates")
    cut = min(
        len(unique_dates) - 1,
        max(1, int(len(unique_dates) * (1.0 - test_size))),
    )
    cutoff = unique_dates[cut]
    train_mask = dates < cutoff
    test_mask = dates >= cutoff
    return train_mask, test_mask


def add_longshot_label(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    popularity = pd.to_numeric(
        df.get("popularity", pd.Series(np.nan, index=df.index)),
        errors="coerce",
    )
    place_label = pd.to_numeric(df["is_place"], errors="coerce").fillna(0) > 0
    proxy_columns = [
        column
        for column in [
            "horse_win_rate_5_field_rank",
            "horse_place_rate_5_field_rank",
            "jockey_win_rate_5_field_rank",
            "trainer_win_rate_5_field_rank",
        ]
        if column in df.columns
    ]
    if proxy_columns:
        underdog_proxy = (
            df[proxy_columns].apply(pd.to_numeric, errors="coerce").mean(axis=1)
        )
    else:
        underdog_proxy = pd.Series(np.nan, index=df.index)
    actual_longshot = (place_label & (popularity >= 8)).fillna(False)
    proxy_longshot = (
        place_label & popularity.isna() & (underdog_proxy >= 0.60)
    ).fillna(False)
    df["is_longshot_place"] = (actual_longshot | proxy_longshot).astype(np.int8)
    return df, {
        "actual_popularity": int(actual_longshot.sum()),
        "proxy": int(proxy_longshot.sum()),
    }


def _pipeline(
    algorithm: str,
    numeric: list[str],
    categorical: list[str],
    random_state: int,
    device: str = "cpu",
) -> Pipeline:
    # All supported tree estimators handle numeric NaNs natively. Median
    # imputation sorts every numeric column and can allocate several times the
    # full-history matrix, so keep the original float32 values unchanged.
    numeric_transformer = "passthrough"
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numeric_transformer,
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="constant",
                                fill_value="missing",
                                keep_empty_features=True,
                            ),
                        ),
                        (
                            "encoder",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                                encoded_missing_value=-1,
                                dtype=np.float32,
                            ),
                        ),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )

    if algorithm == "lgbm":
        if LGBMClassifier is None:
            raise RuntimeError("lightgbm is not installed")
        params = {
            "objective": "binary",
            "n_estimators": 350,
            "learning_rate": 0.04,
            "num_leaves": 31,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "random_state": random_state,
            "n_jobs": -1,
            "verbose": -1,
        }
        if device == "gpu":
            params.update({"device_type": "gpu", "gpu_use_dp": False})
        model = LGBMClassifier(**params)
    elif algorithm == "xgb":
        if XGBClassifier is None:
            raise RuntimeError("xgboost is not installed")
        params = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "n_estimators": 350,
            "learning_rate": 0.04,
            "max_depth": 5,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "random_state": random_state,
            "n_jobs": -1,
            "tree_method": "hist",
        }
        if device == "gpu":
            params["device"] = "cuda"
        model = XGBClassifier(**params)
    elif algorithm == "histgb":
        model = HistGradientBoostingClassifier(
            max_iter=180,
            learning_rate=0.06,
            l2_regularization=0.1,
            random_state=random_state,
        )
    else:
        raise ValueError(f"unknown algorithm: {algorithm}")

    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def _metrics(y_true: pd.Series, proba: np.ndarray) -> dict:
    out = {"rows": int(len(y_true)), "positive_rate": float(np.mean(y_true))}
    if len(set(y_true.astype(int))) > 1:
        out["auc"] = float(roc_auc_score(y_true, proba))
        out["log_loss"] = float(log_loss(y_true, proba, labels=[0, 1]))
    out["brier"] = float(brier_score_loss(y_true, proba))
    return out


def _apply_calibration(proba: np.ndarray, calibration: dict) -> np.ndarray:
    clipped = np.clip(np.asarray(proba, dtype=float), 1e-6, 1.0 - 1e-6)
    if calibration.get("method") != "platt":
        return clipped
    logits = np.log(clipped / (1.0 - clipped))
    calibrated = 1.0 / (
        1.0
        + np.exp(
            -(
                float(calibration.get("coef", 1.0)) * logits
                + float(calibration.get("intercept", 0.0))
            )
        )
    )
    return np.clip(calibrated, 1e-6, 1.0 - 1e-6)


def _calibrate_holdout(
    df: pd.DataFrame,
    test_mask: pd.Series,
    y_true: pd.Series,
    raw_proba: np.ndarray,
) -> tuple[dict, pd.Series, pd.Series]:
    test_rows = df.loc[test_mask, ["race_id", "race_date"]].copy()
    test_rows["race_id"] = test_rows["race_id"].astype(str)
    races = (
        test_rows.drop_duplicates("race_id")
        .sort_values(["race_date", "race_id"])["race_id"]
        .tolist()
    )
    cut = max(1, len(races) // 2)
    calibration_races = set(races[:cut])
    calibration_mask = test_rows["race_id"].isin(calibration_races)
    evaluation_mask = ~calibration_mask
    y = y_true.astype(int).to_numpy()
    calibration = {"method": "identity", "coef": 1.0, "intercept": 0.0}
    if (
        calibration_mask.sum() >= 100
        and len(np.unique(y[calibration_mask.to_numpy()])) > 1
    ):
        clipped = np.clip(raw_proba[calibration_mask.to_numpy()], 1e-6, 1.0 - 1e-6)
        logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        calibrator = LogisticRegression(C=10.0, solver="lbfgs", max_iter=500)
        calibrator.fit(logits, y[calibration_mask.to_numpy()])
        calibration = {
            "method": "platt",
            "coef": float(calibrator.coef_[0, 0]),
            "intercept": float(calibrator.intercept_[0]),
        }
    calibrated = _apply_calibration(raw_proba, calibration)
    if evaluation_mask.sum() < 100 or len(np.unique(y[evaluation_mask.to_numpy()])) < 2:
        evaluation_mask[:] = True
    return calibration, pd.Series(calibrated, index=test_rows.index), evaluation_mask


def _model_weight(metrics: dict, segment_type: str) -> float:
    positive_rate = float(metrics.get("positive_rate", 0.0))
    positive_rate = min(max(positive_rate, 1e-6), 1.0 - 1e-6)
    baseline_loss = -(
        positive_rate * np.log(positive_rate)
        + (1.0 - positive_rate) * np.log(1.0 - positive_rate)
    )
    logloss_skill = max(
        0.0, 1.0 - float(metrics.get("log_loss", baseline_loss)) / baseline_loss
    )
    auc_skill = max(0.0, (float(metrics.get("auc", 0.5)) - 0.5) / 0.5)
    quality = 0.65 * logloss_skill + 0.35 * auc_skill
    rows_factor = min(1.0, np.sqrt(max(float(metrics.get("rows", 0)), 1.0) / 20000.0))
    base = 1.0 if segment_type == "global" else 0.35
    return float(base * (0.25 + 0.75 * quality) * (0.5 + 0.5 * rows_factor))


def _fit_one(
    df: pd.DataFrame,
    feature_cols: list[str],
    numeric: list[str],
    categorical: list[str],
    target: str,
    algorithm: str,
    output_path: Path,
    random_state: int,
    test_mask: pd.Series,
    sample_weight: pd.Series | None = None,
    fit_full_final: bool = True,
    device: str = "cpu",
) -> tuple[dict, dict, pd.Series]:
    y_col = TARGET_LABELS[target]
    model = _pipeline(algorithm, numeric, categorical, random_state, device=device)
    train_mask = ~test_mask
    fit_kwargs = {}
    if sample_weight is not None:
        fit_kwargs["model__sample_weight"] = (
            sample_weight.loc[train_mask].astype(float).to_numpy()
        )
    actual_device = device if algorithm in {"lgbm", "xgb"} else "cpu"
    try:
        model.fit(
            df.loc[train_mask, feature_cols],
            df.loc[train_mask, y_col].astype(int),
            **fit_kwargs,
        )
    except Exception as exc:  # noqa: F841
        if device != "gpu" or algorithm not in {"lgbm", "xgb"}:
            raise
        actual_device = "cpu_fallback"
        model = _pipeline(algorithm, numeric, categorical, random_state, device="cpu")
        model.fit(
            df.loc[train_mask, feature_cols],
            df.loc[train_mask, y_col].astype(int),
            **fit_kwargs,
        )
    raw_proba = model.predict_proba(df.loc[test_mask, feature_cols])[:, 1]
    test_y = df.loc[test_mask, y_col].astype(int)
    calibration, calibrated_proba, evaluation_mask = _calibrate_holdout(
        df,
        test_mask,
        test_y,
        raw_proba,
    )
    metrics = _metrics(
        test_y.loc[evaluation_mask.index[evaluation_mask]],
        calibrated_proba.loc[evaluation_mask.index[evaluation_mask]].to_numpy(),
    )
    raw_metrics = _metrics(
        test_y.loc[evaluation_mask.index[evaluation_mask]],
        raw_proba[evaluation_mask.to_numpy()],
    )
    metrics["raw_log_loss"] = raw_metrics.get("log_loss")
    metrics["raw_brier"] = raw_metrics.get("brier")
    metrics["calibration_rows"] = int((~evaluation_mask).sum())
    metrics["device"] = actual_device
    if fit_full_final:
        model = _pipeline(algorithm, numeric, categorical, random_state, device=device)
        fit_kwargs = {}
        if sample_weight is not None:
            fit_kwargs["model__sample_weight"] = sample_weight.astype(float).to_numpy()
        try:
            model.fit(
                df.loc[:, feature_cols], df.loc[:, y_col].astype(int), **fit_kwargs
            )
        except Exception:
            if device != "gpu" or algorithm not in {"lgbm", "xgb"}:
                raise
            model = _pipeline(
                algorithm, numeric, categorical, random_state, device="cpu"
            )
            model.fit(
                df.loc[:, feature_cols], df.loc[:, y_col].astype(int), **fit_kwargs
            )
    joblib.dump(model, output_path)
    return metrics, calibration, calibrated_proba


def _segment_specs(df: pd.DataFrame, min_rows: int) -> list[tuple[str, str, pd.Series]]:
    specs: list[tuple[str, str, pd.Series]] = []
    for segment_type, column in [
        ("circuit", "circuit"),
        ("surface", "track_type"),
        ("condition", "track_condition"),
        ("distance", "distance_bin"),
        ("venue", "venue_code"),
        ("season", "season"),
    ]:
        if column not in df.columns:
            continue
        counts = df[column].fillna("").astype("string[pyarrow]").value_counts()
        threshold = 200 if segment_type == "circuit" else min_rows
        for value, count in counts.items():
            if value and int(count) >= threshold:
                specs.append(
                    (
                        segment_type,
                        value,
                        df[column].fillna("").astype("string[pyarrow]") == value,
                    )
                )
    return specs


def train_models(
    dataset_path: str | Path,
    output_dir: str | Path,
    include_odds: bool = True,
    test_size: float = 0.2,
    min_segment_rows: int = 3000,
    random_state: int = 42,
    feedback_path: str | Path | None = None,
    fit_full_final: bool = True,
    device: str = "cpu",
    include_xgb: bool = False,
    preweight: bool = False,
) -> Path:
    source_dataset_path = Path(dataset_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now().isoformat(timespec="seconds")
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset_path, dataset_snapshot = freeze_dataset_snapshot(
        source_dataset_path,
        output_dir,
        run_tag,
    )

    df = load_features(dataset_path)
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    df = df.dropna(subset=["race_date", "is_win", "is_place"])
    df, longshot_label_counts = add_longshot_label(df)
    actual_longshot = (pd.to_numeric(df["is_place"], errors="coerce").fillna(0) > 0) & (
        pd.to_numeric(
            df.get("popularity", pd.Series(np.nan, index=df.index)),
            errors="coerce",
        )
        >= 8
    )
    df["sample_weight"] = 1.0
    if feedback_path:
        feedback_path = Path(feedback_path)
        if feedback_path.exists():
            feedback = pd.read_csv(feedback_path, dtype={"race_id": str, "umaban": str})
            if {"race_id", "numbers", "weight_multiplier"}.issubset(
                feedback.columns
            ) and "umaban" not in feedback.columns:
                feedback = feedback.assign(
                    umaban=feedback["numbers"].astype(str).str.split("-")
                ).explode("umaban")
                feedback["umaban"] = feedback["umaban"].astype(str).str.strip()
                feedback = feedback.groupby(["race_id", "umaban"], as_index=False)[
                    "weight_multiplier"
                ].max()
            if {"race_id", "umaban", "weight_multiplier"}.issubset(feedback.columns):
                df = df.merge(
                    feedback[["race_id", "umaban", "weight_multiplier"]],
                    on=["race_id", "umaban"],
                    how="left",
                )
                df["sample_weight"] = df["weight_multiplier"].fillna(1.0).clip(0.5, 5.0)
                df = df.drop(columns=["weight_multiplier"])
    features, numeric, categorical = feature_columns(
        df,
        include_odds=include_odds,
        preweight=preweight,
    )
    print(
        f"[train] rows={len(df):,} races={df['race_id'].nunique():,} "
        f"features={len(features)} device={device} profile={'preweight' if preweight else 'standard'}",
        flush=True,
    )
    for column in categorical:
        df[column] = df[column].fillna("").astype("string[pyarrow]")
    for column in numeric:
        df[column] = pd.to_numeric(df[column], errors="coerce").astype(np.float32)
    df["sample_weight"] = (
        pd.to_numeric(df["sample_weight"], errors="coerce")
        .fillna(1.0)
        .astype(np.float32)
    )
    train_mask, test_mask = _split_by_race_date(df, test_size)
    test_race_ids = sorted(df.loc[test_mask, "race_id"].astype(str).unique().tolist())

    manifest = {
        "created_at": created_at,
        "run_tag": run_tag,
        "dataset_path": str(dataset_path),
        "source_dataset_path": str(source_dataset_path.resolve()),
        "dataset_snapshot": dataset_snapshot,
        "feature_columns": features,
        "expected_feature_names": features,
        "expected_feature_count": len(features),
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "include_odds": include_odds,
        "feature_profile": "preweight" if preweight else "standard",
        "exclude_current_weight": preweight,
        "feature_schema_contract": {
            "version": "raceai_feature_schema_v1",
            "strict": True,
            "feature_names": features,
            "feature_count": len(features),
            "numeric_names": numeric,
            "categorical_names": categorical,
            "dtypes": {column: str(df[column].dtype) for column in features},
            "training_missing_rate": {
                column: float(df[column].isna().mean()) for column in features
            },
            "forbidden_features": (
                sorted(CURRENT_RACE_WEIGHT_FEATURES) if preweight else []
            ),
        },
        "dependency_lock": _dependency_lock(),
        "test_size": test_size,
        "fit_full_final": fit_full_final,
        "device": device,
        "include_xgb": include_xgb,
        "probability_calibration": "platt_temporal_split",
        "ensemble_weighting": "stacking_meta_learner_v1",
        "stacking": {"method": "temporal_crossfit_model_selection_v1", "targets": {}},
        "feedback_path": str(feedback_path) if feedback_path else "",
        "test_race_ids": test_race_ids,
        "oof_predictions_path": f"oof_predictions_{run_tag}.csv.gz",
        "targets": list(TARGET_LABELS),
        "longshot_definition": "place and (final_popularity>=8, or missing popularity with pre-race underdog proxy>=0.60); popularity is label-only",
        "longshot_label_counts": longshot_label_counts,
        "models": [],
    }

    targets = list(TARGET_LABELS)
    test_index = df.index[test_mask]
    oof_base = pd.DataFrame(index=test_index)

    def add_oof(spec: dict, probability: pd.Series) -> None:
        key = stacking_feature_name(len(manifest["models"]))
        spec["stack_feature"] = key
        oof_base.loc[probability.index, key] = probability.astype(float)
        manifest["models"].append(spec)

    algorithms = ["lgbm", "histgb"]
    if include_xgb and XGBClassifier is not None:
        algorithms.insert(1, "xgb")

    def target_weights(frame: pd.DataFrame, target: str) -> pd.Series:
        weights = frame["sample_weight"].astype(float).copy()
        if target == "longshot_place":
            weights *= np.where(frame[TARGET_LABELS[target]].astype(int) > 0, 2.5, 1.0)
        return weights.clip(0.5, 8.0)

    for target in targets:
        for algorithm in algorithms:
            if algorithm == "lgbm" and LGBMClassifier is None:
                continue
            name = f"{run_tag}_global_{algorithm}_{target}.joblib"
            print(f"[train] start global/{algorithm}/{target}", flush=True)
            metrics, calibration, oof_proba = _fit_one(
                df,
                features,
                numeric,
                categorical,
                target,
                algorithm,
                output_dir / name,
                random_state,
                test_mask,
                sample_weight=target_weights(df, target),
                fit_full_final=fit_full_final,
                device=device,
            )
            weight = _model_weight(metrics, "global")
            add_oof(
                {
                    "name": name.removesuffix(".joblib"),
                    "path": name,
                    "target": target,
                    "algorithm": algorithm,
                    "segment_type": "global",
                    "segment_value": "all",
                    "validation_quality": weight,
                    "calibration": calibration,
                    "metrics": metrics,
                },
                oof_proba,
            )
            print(
                f"[train] done global/{algorithm}/{target} auc={metrics.get('auc', float('nan')):.4f} logloss={metrics.get('log_loss', float('nan')):.4f}",
                flush=True,
            )

    for segment_type, value, mask in _segment_specs(df, min_segment_rows):
        seg_df = df.loc[mask].copy()
        seg_test_mask = test_mask.loc[seg_df.index]
        if seg_test_mask.sum() < 100:
            continue
        for target in targets:
            y_col = TARGET_LABELS[target]
            if seg_df[y_col].nunique() < 2:
                continue
            safe_value = "".join(ch if ch.isalnum() else "_" for ch in str(value))
            name = f"{run_tag}_{segment_type}_{safe_value}_lgbm_{target}.joblib"
            print(
                f"[train] start {segment_type}/{value}/{target} rows={len(seg_df):,}",
                flush=True,
            )
            metrics, calibration, oof_proba = _fit_one(
                seg_df,
                features,
                numeric,
                categorical,
                target,
                "lgbm",
                output_dir / name,
                random_state,
                seg_test_mask,
                sample_weight=target_weights(seg_df, target),
                fit_full_final=fit_full_final,
                device=device,
            )
            weight = _model_weight(metrics, segment_type)
            add_oof(
                {
                    "name": name.removesuffix(".joblib"),
                    "path": name,
                    "target": target,
                    "algorithm": "lgbm",
                    "segment_type": segment_type,
                    "segment_value": str(value),
                    "validation_quality": weight,
                    "calibration": calibration,
                    "metrics": metrics,
                },
                oof_proba,
            )
            print(
                f"[train] done {segment_type}/{value}/{target} auc={metrics.get('auc', float('nan')):.4f} logloss={metrics.get('log_loss', float('nan')):.4f}",
                flush=True,
            )

    oof = df.loc[test_mask, ["race_id", "umaban"]].copy()
    for target in targets:
        target_specs = [spec for spec in manifest["models"] if spec["target"] == target]
        keys = [spec["stack_feature"] for spec in target_specs]
        stack_name = f"{run_tag}_stack_{target}.joblib"
        print(f"[stack] start {target} base_models={len(keys)}", flush=True)
        stack_spec, crossfit_probability = train_stacking_target(
            oof_base.loc[:, keys],
            df.loc[test_index, TARGET_LABELS[target]],
            df.loc[test_index, ["race_id", "race_date"]],
            target,
            output_dir / stack_name,
            random_state=random_state,
        )
        manifest["stacking"]["targets"][target] = stack_spec
        oof[f"prob_{target}"] = crossfit_probability.reindex(oof.index)
        stack_metrics = stack_spec["crossfit_metrics"]
        print(
            f"[stack] done {target} algorithm={stack_spec['algorithm']} "
            f"auc={stack_metrics.get('auc', float('nan')):.4f} "
            f"logloss={stack_metrics.get('log_loss', float('nan')):.4f}",
            flush=True,
        )
    probability_columns = [f"prob_{target}" for target in targets]
    oof = oof[oof[probability_columns].notna().all(axis=1)].copy()
    manifest["stacking_oof_rows"] = int(len(oof))
    manifest["stacking_oof_races"] = int(oof["race_id"].nunique())
    win_sum = oof.groupby("race_id")["prob_win"].transform("sum")
    fallback = 1.0 / oof.groupby("race_id")["race_id"].transform("size")
    oof["prob_win"] = np.where(win_sum > 0, oof["prob_win"] / win_sum, fallback)
    oof["prob_place"] = _normalize_place_probabilities(
        oof,
        np.maximum(oof["prob_place"], oof["prob_win"]),
    )
    oof["win_rank_model"] = oof.groupby("race_id")["prob_win"].rank(
        ascending=False, method="first"
    )
    oof["place_rank_model"] = oof.groupby("race_id")["prob_place"].rank(
        ascending=False, method="first"
    )
    oof["prob_longshot_place"] = oof["prob_longshot_place"].clip(0.0, 1.0)
    oof["longshot_rank_model"] = oof.groupby("race_id")["prob_longshot_place"].rank(
        ascending=False,
        method="first",
    )
    longshot_actual = df.loc[oof.index, "is_longshot_place"].astype(int)
    positive_count = int(longshot_actual.sum())
    longshot_metrics = {
        "rows": int(len(oof)),
        "positive_horses": positive_count,
        "positive_races": int(oof.loc[longshot_actual > 0, "race_id"].nunique()),
    }
    if positive_count:
        ranks = oof.loc[longshot_actual > 0, "longshot_rank_model"]
        for top_k in [1, 3, 5, 8]:
            longshot_metrics[f"horse_recall_at_{top_k}"] = float(
                (ranks <= top_k).mean()
            )
    actual_popularity_test = actual_longshot.loc[oof.index]
    actual_popularity_count = int(actual_popularity_test.sum())
    longshot_metrics["actual_popularity_positive_horses"] = actual_popularity_count
    if actual_popularity_count:
        actual_ranks = oof.loc[actual_popularity_test, "longshot_rank_model"]
        for top_k in [1, 3, 5, 8]:
            longshot_metrics[f"actual_popularity_recall_at_{top_k}"] = float(
                (actual_ranks <= top_k).mean()
            )
    manifest["longshot_oof_metrics"] = longshot_metrics
    oof.to_csv(
        output_dir / manifest["oof_predictions_path"], index=False, compression="gzip"
    )
    workspace_root = repository_root(dataset_path)
    manifest["artifact_lock"] = build_artifact_metadata(
        workspace_root,
        dataset_path,
        [random_state],
    )
    run_artifact_dir = Path(dataset_snapshot["snapshot_path"]).parent
    immutable_files: list[dict] = []
    model_paths = {str(spec.get("path") or "") for spec in manifest["models"]}
    model_paths.update(
        str(spec.get("path") or "") for spec in manifest["stacking"]["targets"].values()
    )
    for relative_path in sorted(path for path in model_paths if path):
        record = freeze_artifact_file(
            output_dir / relative_path,
            run_artifact_dir / relative_path,
        )
        record["role"] = "model"
        immutable_files.append(record)
    oof_record = freeze_artifact_file(
        output_dir / manifest["oof_predictions_path"],
        run_artifact_dir / manifest["oof_predictions_path"],
    )
    oof_record["role"] = "oof"
    immutable_files.append(oof_record)
    manifest["immutable_artifact_dir"] = str(run_artifact_dir)
    manifest["immutable_artifact_files"] = immutable_files
    metrics = {
        "models": [
            {
                "name": spec.get("name"),
                "target": spec.get("target"),
                "segment_type": spec.get("segment_type"),
                "segment_value": spec.get("segment_value"),
                "metrics": spec.get("metrics"),
            }
            for spec in manifest["models"]
        ],
        "stacking": manifest["stacking"],
        "longshot_oof_metrics": manifest.get("longshot_oof_metrics", {}),
    }
    training_config = {
        "run_id": run_tag,
        "include_odds": include_odds,
        "preweight": preweight,
        "test_size": test_size,
        "min_segment_rows": min_segment_rows,
        "fit_full_final": fit_full_final,
        "device": device,
        "include_xgb": include_xgb,
        "random_state": random_state,
    }
    write_immutable_json(run_artifact_dir / "feature_list.json", features)
    write_immutable_json(run_artifact_dir / "metrics.json", metrics)
    write_immutable_json(run_artifact_dir / "config.json", training_config)
    write_immutable_json(
        run_artifact_dir / "dependency_lock.json", manifest["dependency_lock"]
    )
    write_immutable_json(
        run_artifact_dir / "artifact_lock.json", manifest["artifact_lock"]
    )
    write_immutable_json(run_artifact_dir / "manifest.json", manifest)

    manifest_path = output_dir / "manifest.json"
    published = publish_json_if_newer(manifest_path, manifest)
    print(
        f"[train] {'published' if published else 'superseded'} "
        f"models={len(manifest['models'])} manifest={manifest_path}",
        flush=True,
    )
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--no-odds", action="store_true")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--min-segment-rows", type=int, default=3000)
    parser.add_argument("--feedback-path")
    parser.add_argument("--holdout-only", action="store_true")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--include-xgb", action="store_true")
    parser.add_argument("--preweight", action="store_true")
    args = parser.parse_args()
    path = train_models(
        args.dataset,
        args.output_dir,
        include_odds=not args.no_odds,
        test_size=args.test_size,
        min_segment_rows=args.min_segment_rows,
        feedback_path=args.feedback_path,
        fit_full_final=not args.holdout_only,
        device=args.device,
        include_xgb=args.include_xgb,
        preweight=args.preweight,
    )
    print(path)


if __name__ == "__main__":
    main()
