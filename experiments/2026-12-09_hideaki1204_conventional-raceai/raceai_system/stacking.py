from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def stacking_feature_name(position: int) -> str:
    return f"base_model_{position:03d}"


def _pipeline(algorithm: str, random_state: int) -> Pipeline:
    if algorithm == "logistic":
        return Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median", add_indicator=True, keep_empty_features=True
                    ),
                ),
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(C=0.5, max_iter=1000, random_state=random_state),
                ),
            ]
        )
    if algorithm == "histgb":
        return Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median", add_indicator=True, keep_empty_features=True
                    ),
                ),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=220,
                        learning_rate=0.04,
                        max_leaf_nodes=15,
                        min_samples_leaf=50,
                        l2_regularization=1.0,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    raise ValueError(f"unknown stacking algorithm: {algorithm}")


def _metrics(y_true: pd.Series, probability: np.ndarray) -> dict:
    y = y_true.astype(int).to_numpy()
    probability = np.clip(np.asarray(probability, dtype=float), 1e-6, 1.0 - 1e-6)
    result = {
        "rows": int(len(y)),
        "positive_rate": float(y.mean()) if len(y) else 0.0,
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
        "brier": float(brier_score_loss(y, probability)),
    }
    if len(np.unique(y)) > 1:
        result["auc"] = float(roc_auc_score(y, probability))
    return result


def _ordered_races(metadata: pd.DataFrame) -> list[str]:
    frame = metadata[["race_id", "race_date"]].copy()
    frame["race_id"] = frame["race_id"].astype(str)
    frame["race_date"] = pd.to_datetime(frame["race_date"], errors="coerce")
    return (
        frame.dropna(subset=["race_date"])
        .drop_duplicates("race_id")
        .sort_values(["race_date", "race_id"])["race_id"]
        .tolist()
    )


def _race_mask(metadata: pd.DataFrame, races: set[str]) -> pd.Series:
    return metadata["race_id"].astype(str).isin(races)


def train_stacking_target(
    base_outputs: pd.DataFrame,
    labels: pd.Series,
    metadata: pd.DataFrame,
    target: str,
    output_path: str | Path,
    random_state: int = 42,
) -> tuple[dict, pd.Series]:
    features = list(base_outputs.columns)
    frame = base_outputs.apply(pd.to_numeric, errors="coerce")
    labels = pd.to_numeric(labels, errors="coerce")
    metadata = metadata.copy()
    valid = labels.notna() & frame.notna().any(axis=1)
    frame = frame.loc[valid]
    labels = labels.loc[valid].astype(int)
    metadata = metadata.loc[valid]
    races = _ordered_races(metadata)
    if len(races) < 20 or labels.nunique() < 2:
        raise RuntimeError(f"insufficient stacking data for {target}")

    train_end = max(1, int(len(races) * 0.60))
    select_end = max(train_end + 1, int(len(races) * 0.80))
    train_races = set(races[:train_end])
    selection_races = set(races[train_end:select_end])
    evaluation_races = set(races[select_end:])
    train_mask = _race_mask(metadata, train_races)
    selection_mask = _race_mask(metadata, selection_races)
    evaluation_mask = _race_mask(metadata, evaluation_races)

    candidates: dict[str, dict] = {}
    for algorithm in ["logistic", "histgb"]:
        model = _pipeline(algorithm, random_state)
        model.fit(frame.loc[train_mask, features], labels.loc[train_mask])
        probability = model.predict_proba(frame.loc[selection_mask, features])[:, 1]
        candidates[algorithm] = _metrics(labels.loc[selection_mask], probability)
    selected_algorithm = min(
        candidates,
        key=lambda name: (candidates[name]["log_loss"], candidates[name]["brier"]),
    )

    evaluation_model = _pipeline(selected_algorithm, random_state)
    evaluation_model.fit(
        frame.loc[train_mask | selection_mask, features],
        labels.loc[train_mask | selection_mask],
    )
    evaluation_probability = evaluation_model.predict_proba(
        frame.loc[evaluation_mask, features]
    )[:, 1]
    evaluation_metrics = _metrics(labels.loc[evaluation_mask], evaluation_probability)

    crossfit = pd.Series(np.nan, index=base_outputs.index, dtype=float)
    boundaries = np.linspace(0.50, 1.00, 6)
    for start_fraction, end_fraction in zip(boundaries[:-1], boundaries[1:]):
        start = max(1, int(len(races) * float(start_fraction)))
        end = max(start + 1, int(len(races) * float(end_fraction)))
        fit_races = set(races[:start])
        predict_races = set(races[start:end])
        fit_mask = _race_mask(metadata, fit_races)
        predict_mask = _race_mask(metadata, predict_races)
        if not predict_mask.any() or labels.loc[fit_mask].nunique() < 2:
            continue
        fold_model = _pipeline(selected_algorithm, random_state)
        fold_model.fit(frame.loc[fit_mask, features], labels.loc[fit_mask])
        crossfit.loc[frame.index[predict_mask]] = fold_model.predict_proba(
            frame.loc[predict_mask, features]
        )[:, 1]
    crossfit_mask = crossfit.notna() & labels.reindex(crossfit.index).notna()
    crossfit_metrics = _metrics(
        labels.reindex(crossfit.index).loc[crossfit_mask],
        crossfit.loc[crossfit_mask].to_numpy(),
    )

    final_model = _pipeline(selected_algorithm, random_state)
    final_model.fit(frame[features], labels)
    output_path = Path(output_path)
    joblib.dump(final_model, output_path)
    return (
        {
            "target": target,
            "path": output_path.name,
            "algorithm": selected_algorithm,
            "feature_keys": features,
            "selection_metrics": candidates,
            "evaluation_metrics": evaluation_metrics,
            "crossfit_metrics": crossfit_metrics,
            "training_rows": int(len(frame)),
            "training_races": int(len(races)),
        },
        crossfit,
    )
