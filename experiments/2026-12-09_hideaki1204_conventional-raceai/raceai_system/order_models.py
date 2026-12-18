from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from itertools import permutations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from .artifact_lock import manifest_publish_lock

try:
    from lightgbm import LGBMClassifier, LGBMRanker
except Exception:  # pragma: no cover
    LGBMClassifier = None
    LGBMRanker = None


EPS = 1e-9
ORDER_VERSION = "position_rank_stack_v1"
DERIVED_NUMERIC = [
    "prob_win",
    "prob_place",
    "prob_longshot_place",
    "win_rank_model",
    "place_rank_model",
    "longshot_rank_model",
    "order_place_residual",
    "order_win_place_ratio",
    "order_win_rank_pct",
    "order_place_rank_pct",
    "order_residual_rank_pct",
    "order_win_entropy",
    "order_place_entropy",
    "order_win_gap_to_top",
    "order_place_gap_to_top",
    "order_field_size",
]
DISALLOWED_FEATURES = {
    "odds",
    "odds_rank",
    "popularity",
    "popularity_rank",
    "horse_avg_odds_5",
}
_ARTIFACT_CACHE: dict[tuple[str, int], object] = {}


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def _status(report_dir: Path, stage: str, detail: str = "") -> None:
    payload = {"updated_at": _now(), "stage": stage, "detail": detail}
    _write_json(report_dir / "status.json", payload)
    print(f"[order] stage={stage} {detail}", flush=True)


def _normalize_keys(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["race_id"] = frame["race_id"].astype(str)
    frame["umaban"] = frame["umaban"].astype(str).str.replace(r"\.0$", "", regex=True)
    return frame


def _normalize_by_race(frame: pd.DataFrame, values: np.ndarray) -> np.ndarray:
    source = np.clip(np.asarray(values, dtype=float), EPS, None)
    result = np.zeros(len(frame), dtype=float)
    for positions in frame.groupby("race_id", sort=False).indices.values():
        positions = np.asarray(positions, dtype=int)
        current = source[positions]
        total = float(current.sum())
        result[positions] = current / total if total > 0 else 1.0 / len(positions)
    return result


def _softmax_by_race(
    frame: pd.DataFrame, values: np.ndarray, temperature: float = 1.0
) -> np.ndarray:
    source = np.asarray(values, dtype=float)
    result = np.zeros(len(frame), dtype=float)
    temperature = max(float(temperature), 0.05)
    for positions in frame.groupby("race_id", sort=False).indices.values():
        positions = np.asarray(positions, dtype=int)
        logits = source[positions] / temperature
        logits -= np.nanmax(logits)
        probability = np.exp(np.clip(logits, -40.0, 40.0))
        result[positions] = probability / max(float(probability.sum()), EPS)
    return result


def _engineer_order_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in [
        "prob_win",
        "prob_place",
        "prob_longshot_place",
        "win_rank_model",
        "place_rank_model",
        "longshot_rank_model",
    ]:
        if column not in out.columns:
            out[column] = np.nan
        out[column] = pd.to_numeric(out[column], errors="coerce")
    field_size = out.groupby("race_id")["race_id"].transform("size").astype(float)
    out["order_field_size"] = field_size
    out["order_place_residual"] = (
        out["prob_place"].fillna(0.0) - out["prob_win"].fillna(0.0)
    ).clip(lower=EPS)
    out["order_win_place_ratio"] = out["prob_win"].fillna(0.0) / out[
        "prob_place"
    ].fillna(0.0).clip(lower=EPS)
    denominator = (field_size - 1.0).clip(lower=1.0)
    out["order_win_rank_pct"] = (out["win_rank_model"] - 1.0) / denominator
    out["order_place_rank_pct"] = (out["place_rank_model"] - 1.0) / denominator
    out["order_residual_rank_pct"] = (
        out.groupby("race_id")["order_place_residual"].rank(
            ascending=False, method="average"
        )
        - 1.0
    ) / denominator
    win = out["prob_win"].fillna(0.0).clip(lower=EPS)
    place_share = out["prob_place"].fillna(0.0).clip(lower=EPS) / 3.0
    out["order_win_entropy"] = (
        (-win * np.log(win)).groupby(out["race_id"]).transform("sum")
    )
    out["order_place_entropy"] = (
        (-place_share * np.log(place_share)).groupby(out["race_id"]).transform("sum")
    )
    out["order_win_gap_to_top"] = (
        out.groupby("race_id")["prob_win"].transform("max") - out["prob_win"]
    )
    out["order_place_gap_to_top"] = (
        out.groupby("race_id")["prob_place"].transform("max") - out["prob_place"]
    )
    return out


def _load_training_frame(
    dataset_path: Path,
    oof_path: Path,
    base_manifest: dict,
    max_races: int | None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    oof = pd.read_csv(oof_path, dtype={"race_id": str, "umaban": str}, low_memory=False)
    oof = _normalize_keys(oof).drop_duplicates(["race_id", "umaban"], keep="last")
    race_ids = set(oof["race_id"].tolist())
    header = pd.read_csv(dataset_path, nrows=0).columns.tolist()
    base_features = [
        column
        for column in base_manifest.get("feature_columns", [])
        if column in header and column not in DISALLOWED_FEATURES
    ]
    required = ["race_id", "umaban", "race_date", "finish_position"]
    usecols = list(dict.fromkeys(required + base_features))
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        dataset_path,
        usecols=usecols,
        dtype={"race_id": str, "umaban": str},
        chunksize=200_000,
        low_memory=False,
    ):
        chunk = _normalize_keys(chunk)
        selected = chunk[chunk["race_id"].isin(race_ids)]
        if not selected.empty:
            chunks.append(selected)
    if not chunks:
        raise RuntimeError("no dataset rows matched OOF predictions")
    static = pd.concat(chunks, ignore_index=True).drop_duplicates(
        ["race_id", "umaban"], keep="last"
    )
    frame = static.merge(
        oof, on=["race_id", "umaban"], how="inner", suffixes=("", "_oof")
    )
    frame["race_date"] = pd.to_datetime(frame["race_date"], errors="coerce")
    frame["finish_position"] = pd.to_numeric(frame["finish_position"], errors="coerce")
    frame = frame.dropna(
        subset=["race_date", "finish_position", "prob_win", "prob_place"]
    )

    top = frame[frame["finish_position"].isin([1.0, 2.0, 3.0])]
    counts = top.pivot_table(
        index="race_id",
        columns="finish_position",
        values="umaban",
        aggfunc="count",
        fill_value=0,
    )
    for position in [1.0, 2.0, 3.0]:
        if position not in counts.columns:
            counts[position] = 0
    valid_ids = set(
        counts.index[(counts[1.0] == 1) & (counts[2.0] == 1) & (counts[3.0] == 1)]
    )
    frame = frame[frame["race_id"].isin(valid_ids)].copy()
    if max_races and frame["race_id"].nunique() > max_races:
        races = (
            frame[["race_id", "race_date"]]
            .drop_duplicates("race_id")
            .sort_values(["race_date", "race_id"])
            .tail(max_races)
        )
        frame = frame[frame["race_id"].isin(set(races["race_id"]))].copy()
    frame = frame.sort_values(["race_date", "race_id", "umaban"]).reset_index(drop=True)
    frame["is_second"] = (frame["finish_position"] == 2).astype(int)
    frame["is_third"] = (frame["finish_position"] == 3).astype(int)
    frame = _engineer_order_features(frame)

    numeric = [
        column
        for column in base_manifest.get("numeric_columns", [])
        if column in base_features and column not in DISALLOWED_FEATURES
    ]
    categorical = [
        column
        for column in base_manifest.get("categorical_columns", [])
        if column in base_features and column not in DISALLOWED_FEATURES
    ]
    numeric = list(
        dict.fromkeys(
            numeric + [column for column in DERIVED_NUMERIC if column in frame]
        )
    )
    categorical = [column for column in categorical if column not in numeric]
    return frame, numeric, categorical


def _split_masks(
    frame: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    races = (
        frame[["race_id", "race_date"]]
        .drop_duplicates("race_id")
        .sort_values(["race_date", "race_id"])
        .reset_index(drop=True)
    )
    if len(races) < 300:
        raise RuntimeError(
            "at least 300 OOF races are required for order-model training"
        )
    train_end = max(1, int(len(races) * 0.60))
    validation_end = max(train_end + 1, int(len(races) * 0.80))
    train_ids = set(races.iloc[:train_end]["race_id"])
    validation_ids = set(races.iloc[train_end:validation_end]["race_id"])
    test_ids = set(races.iloc[validation_end:]["race_id"])
    race_id = frame["race_id"]
    split = {
        "train_races": len(train_ids),
        "validation_races": len(validation_ids),
        "test_races": len(test_ids),
        "train_end": str(races.iloc[train_end - 1]["race_date"].date()),
        "validation_end": str(races.iloc[validation_end - 1]["race_date"].date()),
        "test_end": str(races.iloc[-1]["race_date"].date()),
    }
    return (
        race_id.isin(train_ids).to_numpy(),
        race_id.isin(validation_ids).to_numpy(),
        race_id.isin(test_ids).to_numpy(),
        split,
    )


def _preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                SimpleImputer(strategy="median", keep_empty_features=True),
                numeric,
            ),
            (
                "categorical",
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
                            ),
                        ),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )


def _prepare_feature_frame(
    frame: pd.DataFrame, numeric: list[str], categorical: list[str]
) -> pd.DataFrame:
    out = _engineer_order_features(frame)
    for column in numeric:
        if column not in out:
            out[column] = np.nan
        out[column] = pd.to_numeric(out[column], errors="coerce")
    for column in categorical:
        if column not in out:
            out[column] = ""
        out[column] = out[column].fillna("").astype(str)
    return out[numeric + categorical]


def _lgbm_classifier(device: str, seed: int) -> LGBMClassifier:
    if LGBMClassifier is None:
        raise RuntimeError("lightgbm is required for order-model training")
    params = {
        "objective": "binary",
        "n_estimators": 320,
        "learning_rate": 0.035,
        "num_leaves": 31,
        "min_child_samples": 80,
        "subsample": 0.9,
        "colsample_bytree": 0.85,
        "reg_lambda": 0.5,
        "random_state": seed,
        "n_jobs": -1,
        "verbose": -1,
    }
    if device == "gpu":
        params.update({"device_type": "gpu", "gpu_use_dp": False})
    return LGBMClassifier(**params)


def _lgbm_ranker(device: str, seed: int) -> LGBMRanker:
    if LGBMRanker is None:
        raise RuntimeError("lightgbm is required for order-model training")
    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "eval_at": [1, 2, 3],
        "label_gain": [0, 1, 3, 7],
        "n_estimators": 360,
        "learning_rate": 0.035,
        "num_leaves": 31,
        "min_child_samples": 80,
        "subsample": 0.9,
        "colsample_bytree": 0.85,
        "reg_lambda": 0.5,
        "random_state": seed,
        "n_jobs": -1,
        "verbose": -1,
    }
    if device == "gpu":
        params.update({"device_type": "gpu", "gpu_use_dp": False})
    return LGBMRanker(**params)


def _fit_lgbm_positions(
    matrix: np.ndarray, frame: pd.DataFrame, mask: np.ndarray, device: str, seed: int
) -> tuple[object, object, str]:
    actual_device = device
    second = _lgbm_classifier(device, seed)
    third = _lgbm_classifier(device, seed + 1)
    try:
        second.fit(matrix[mask], frame.loc[mask, "is_second"])
        third.fit(matrix[mask], frame.loc[mask, "is_third"])
    except Exception:
        if device != "gpu":
            raise
        actual_device = "cpu_fallback"
        second = _lgbm_classifier("cpu", seed)
        third = _lgbm_classifier("cpu", seed + 1)
        second.fit(matrix[mask], frame.loc[mask, "is_second"])
        third.fit(matrix[mask], frame.loc[mask, "is_third"])
    return second, third, actual_device


def _fit_hist_positions(
    matrix: np.ndarray, frame: pd.DataFrame, mask: np.ndarray, seed: int
) -> tuple[object, object]:
    params = {
        "max_iter": 180,
        "learning_rate": 0.05,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 80,
        "l2_regularization": 0.5,
        "random_state": seed,
    }
    second = HistGradientBoostingClassifier(**params)
    third = HistGradientBoostingClassifier(**{**params, "random_state": seed + 1})
    second.fit(matrix[mask], frame.loc[mask, "is_second"])
    third.fit(matrix[mask], frame.loc[mask, "is_third"])
    return second, third


def _fit_ranker(
    matrix: np.ndarray, frame: pd.DataFrame, mask: np.ndarray, device: str, seed: int
) -> tuple[object, str]:
    positions = np.flatnonzero(mask)
    race_ids = frame.loc[mask, "race_id"].astype(str).to_numpy()
    order = np.argsort(race_ids, kind="stable")
    sorted_positions = positions[order]
    sorted_races = race_ids[order]
    groups = pd.Series(sorted_races).groupby(sorted_races, sort=False).size().to_numpy()
    finish = frame.loc[sorted_positions, "finish_position"].to_numpy(dtype=float)
    relevance = np.where(finish <= 3, 4 - finish, 0).astype(int)
    actual_device = device
    model = _lgbm_ranker(device, seed)
    try:
        model.fit(matrix[sorted_positions], relevance, group=groups)
    except Exception:
        if device != "gpu":
            raise
        actual_device = "cpu_fallback"
        model = _lgbm_ranker("cpu", seed)
        model.fit(matrix[sorted_positions], relevance, group=groups)
    return model, actual_device


def _position_probabilities(
    frame: pd.DataFrame,
    matrix: np.ndarray,
    second_model: object,
    third_model: object,
) -> tuple[np.ndarray, np.ndarray]:
    second = second_model.predict_proba(matrix)[:, 1]
    third = third_model.predict_proba(matrix)[:, 1]
    return _normalize_by_race(frame, second), _normalize_by_race(frame, third)


def _blend_probability(
    frame: pd.DataFrame,
    direct: np.ndarray,
    rank_probability: np.ndarray,
    rank_weight: float,
) -> np.ndarray:
    rank_weight = float(np.clip(rank_weight, 0.0, 1.0))
    if rank_weight <= 0:
        return _normalize_by_race(frame, direct)
    if rank_weight >= 1:
        return _normalize_by_race(frame, rank_probability)
    blended = np.power(np.clip(direct, EPS, 1.0), 1.0 - rank_weight) * np.power(
        np.clip(rank_probability, EPS, 1.0), rank_weight
    )
    return _normalize_by_race(frame, blended)


def _decode(
    frame: pd.DataFrame,
    first: np.ndarray,
    second: np.ndarray,
    third: np.ndarray,
    assignment: bool,
) -> list[tuple[str, str, str]]:
    predictions: list[tuple[str, str, str]] = []
    numbers = frame["umaban"].astype(str).to_numpy()
    probabilities = np.column_stack([first, second, third])
    for positions in frame.groupby("race_id", sort=False).indices.values():
        positions = np.asarray(positions, dtype=int)
        local = probabilities[positions]
        if assignment:
            first = int(np.argmax(local[:, 0]))
            remaining = np.asarray(
                [index for index in range(len(local)) if index != first]
            )
            row, column = linear_sum_assignment(
                -np.log(np.clip(local[remaining, 1:].T, EPS, 1.0))
            )
            selected = np.empty(3, dtype=int)
            selected[0] = first
            selected[row + 1] = remaining[column]
        else:
            selected_list: list[int] = []
            for position in range(3):
                scores = local[:, position].copy()
                if selected_list:
                    scores[selected_list] = -np.inf
                selected_list.append(int(np.argmax(scores)))
            selected = np.asarray(selected_list, dtype=int)
        predictions.append(tuple(numbers[positions[selected]].tolist()))
    return predictions


def _baseline_decode(frame: pd.DataFrame) -> list[tuple[str, str, str]]:
    predictions: list[tuple[str, str, str]] = []
    numbers = frame["umaban"].astype(str).to_numpy()
    win = pd.to_numeric(frame["prob_win"], errors="coerce").fillna(0.0).to_numpy()
    place = pd.to_numeric(frame["prob_place"], errors="coerce").fillna(0.0).to_numpy()
    for positions in frame.groupby("race_id", sort=False).indices.values():
        positions = np.asarray(positions, dtype=int)
        local_win = win[positions]
        residual = np.maximum(place[positions] - local_win, EPS)
        first = int(np.argmax(local_win))
        residual[first] = -np.inf
        second = int(np.argmax(residual))
        residual[second] = -np.inf
        third = int(np.argmax(residual))
        predictions.append(
            (
                numbers[positions[first]],
                numbers[positions[second]],
                numbers[positions[third]],
            )
        )
    return predictions


def _actual_top3_options(
    frame: pd.DataFrame,
) -> list[tuple[tuple[str, str, str], ...]]:
    actual: list[tuple[tuple[str, str, str], ...]] = []
    for _, race in frame.groupby("race_id", sort=False):
        ranked = race.assign(
            _finish=pd.to_numeric(race["finish_position"], errors="coerce")
        ).dropna(subset=["_finish"])
        prefixes: list[tuple[str, ...]] = [tuple()]
        for _, tied in ranked.sort_values(["_finish", "umaban"]).groupby(
            "_finish", sort=True
        ):
            remaining = 3 - len(prefixes[0])
            if remaining <= 0:
                break
            numbers = tied["umaban"].astype(str).tolist()
            take = min(remaining, len(numbers))
            choices = list(permutations(numbers, take))
            prefixes = [prefix + choice for prefix in prefixes for choice in choices]
            if take < len(numbers) or len(prefixes[0]) >= 3:
                break
        options = tuple(
            sorted({tuple(prefix[:3]) for prefix in prefixes if len(prefix) >= 3})
        )
        if options:
            actual.append(options)
    return actual


def _actual_top3(frame: pd.DataFrame) -> list[tuple[str, str, str]]:
    return [options[0] for options in _actual_top3_options(frame)]


def _metrics(
    frame: pd.DataFrame,
    first: np.ndarray | None = None,
    second: np.ndarray | None = None,
    third: np.ndarray | None = None,
    assignment: bool = True,
    baseline: bool = False,
) -> dict:
    predicted = (
        _baseline_decode(frame)
        if baseline
        else _decode(frame, first, second, third, assignment)
    )
    actual = _actual_top3_options(frame)
    vectors = _metric_vectors(predicted, actual)
    result = {"races": int(len(actual))}
    result.update({name: float(values.mean()) for name, values in vectors.items()})
    result["composite"] = float(
        0.30 * result["winner_accuracy"]
        + 0.20 * result["second_accuracy"]
        + 0.15 * result["third_accuracy"]
        + 0.15 * result["top3_set_accuracy"]
        + 0.10 * result["exacta_accuracy"]
        + 0.10 * result["trifecta_accuracy"]
    )
    return result


def _metric_vectors(
    predicted: list[tuple[str, str, str]],
    actual: list[tuple[tuple[str, str, str], ...]],
) -> dict[str, np.ndarray]:
    winner = np.asarray(
        [
            float(any(p[0] == option[0] for option in options))
            for p, options in zip(predicted, actual)
        ]
    )
    second = np.asarray(
        [
            float(any(p[1] == option[1] for option in options))
            for p, options in zip(predicted, actual)
        ]
    )
    third = np.asarray(
        [
            float(any(p[2] == option[2] for option in options))
            for p, options in zip(predicted, actual)
        ]
    )
    exacta = np.asarray(
        [
            float(any(p[:2] == option[:2] for option in options))
            for p, options in zip(predicted, actual)
        ]
    )
    trifecta = np.asarray(
        [float(p in options) for p, options in zip(predicted, actual)]
    )
    top3_set = np.asarray(
        [
            float(any(set(p) == set(option) for option in options))
            for p, options in zip(predicted, actual)
        ],
        dtype=float,
    )
    position = (winner + second + third) / 3.0
    composite = (
        0.30 * winner
        + 0.20 * second
        + 0.15 * third
        + 0.15 * top3_set
        + 0.10 * exacta
        + 0.10 * trifecta
    )
    return {
        "winner_accuracy": winner,
        "second_accuracy": second,
        "third_accuracy": third,
        "position_accuracy": position,
        "exacta_accuracy": exacta,
        "trifecta_accuracy": trifecta,
        "top3_set_accuracy": top3_set,
        "composite": composite,
    }


def paired_bootstrap_comparison(
    frame: pd.DataFrame,
    first: np.ndarray,
    second: np.ndarray,
    third: np.ndarray,
    assignment: bool = True,
    samples: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compare candidate and baseline by resampling whole races, never horse rows."""
    baseline = _baseline_decode(frame)
    candidate = _decode(frame, first, second, third, assignment)
    actual = _actual_top3_options(frame)
    baseline_vectors = _metric_vectors(baseline, actual)
    candidate_vectors = _metric_vectors(candidate, actual)
    race_count = len(actual)
    if race_count == 0:
        return {}
    rng = np.random.default_rng(seed)
    samples = max(200, int(samples))
    output: dict[str, dict[str, float]] = {}
    for name in baseline_vectors:
        difference = candidate_vectors[name] - baseline_vectors[name]
        boot = np.empty(samples, dtype=float)
        for start in range(0, samples, 100):
            size = min(100, samples - start)
            indices = rng.integers(0, race_count, size=(size, race_count))
            boot[start : start + size] = difference[indices].mean(axis=1)
        output[name] = {
            "difference": float(difference.mean()),
            "ci_low": float(np.quantile(boot, 0.025)),
            "ci_high": float(np.quantile(boot, 0.975)),
            "probability_improved": float(np.mean(boot > 0.0)),
            "p_value_two_sided": float(
                min(1.0, 2.0 * min(np.mean(boot <= 0.0), np.mean(boot >= 0.0)))
            ),
            "samples": int(samples),
            "races": int(race_count),
        }
    ordered = sorted(output, key=lambda name: output[name]["p_value_two_sided"])
    previous = 0.0
    total = len(ordered)
    for rank, name in enumerate(ordered):
        adjusted = min(
            1.0,
            output[name]["p_value_two_sided"] * (total - rank),
        )
        previous = max(previous, adjusted)
        output[name]["holm_adjusted_p"] = previous
    return output


def _candidate_probabilities(
    frame: pd.DataFrame,
    direct_second: np.ndarray,
    direct_third: np.ndarray,
    rank_raw: np.ndarray,
    candidate: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    temperature = float(candidate.get("temperature", 1.0))
    rank = _softmax_by_race(frame, rank_raw, temperature=temperature)
    rank_weight = float(candidate.get("rank_weight", 0.0))
    first = _blend_probability(
        frame,
        pd.to_numeric(frame["prob_win"], errors="coerce").fillna(0.0).to_numpy(),
        rank,
        float(candidate.get("winner_rank_weight", 0.0)),
    )
    second = _blend_probability(frame, direct_second, rank, rank_weight)
    third = _blend_probability(frame, direct_third, rank, rank_weight)
    return first, second, third


def _artifact(path: Path):
    key = (str(path.resolve()), path.stat().st_mtime_ns)
    if key not in _ARTIFACT_CACHE:
        _ARTIFACT_CACHE[key] = joblib.load(path)
        if len(_ARTIFACT_CACHE) > 16:
            _ARTIFACT_CACHE.pop(next(iter(_ARTIFACT_CACHE)), None)
    return _ARTIFACT_CACHE[key]


def apply_order_model(frame: pd.DataFrame, base_manifest: dict) -> pd.DataFrame:
    spec = base_manifest.get("order_model") or {}
    if not spec.get("enabled", False) or not spec.get("path"):
        if bool(base_manifest.get("forward_frozen")):
            raise RuntimeError("frozen forward manifest has no order model")
        return frame
    base_dir = Path(base_manifest.get("_base_dir", "."))
    manifest_path = base_dir / spec["path"]
    if not manifest_path.exists():
        if bool(base_manifest.get("forward_frozen")):
            raise RuntimeError("frozen forward order manifest is missing")
        return frame
    order_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifact_dir = manifest_path.parent
    numeric = list(order_manifest["numeric_columns"])
    categorical = list(order_manifest["categorical_columns"])
    features = _prepare_feature_frame(frame, numeric, categorical)
    preprocessor = _artifact(artifact_dir / order_manifest["preprocessor_path"])
    matrix = preprocessor.transform(features)

    output = frame.copy()
    algorithm = order_manifest["best_candidate"].get("position_algorithm", "lgbm")
    if algorithm == "ranker":
        residual = np.maximum(
            pd.to_numeric(output["prob_place"], errors="coerce").fillna(0.0).to_numpy()
            - pd.to_numeric(output["prob_win"], errors="coerce").fillna(0.0).to_numpy(),
            EPS,
        )
        direct_second = _normalize_by_race(output, residual)
        direct_third = direct_second.copy()
    else:
        direct_second, direct_third = _position_probabilities(
            output,
            matrix,
            _artifact(artifact_dir / order_manifest["second_model_path"]),
            _artifact(artifact_dir / order_manifest["third_model_path"]),
        )
    ranker_path = order_manifest.get("ranker_model_path")
    if ranker_path:
        rank_raw = _artifact(artifact_dir / ranker_path).predict(matrix)
    else:
        rank_raw = np.log(
            np.clip(
                pd.to_numeric(output["prob_win"], errors="coerce").fillna(0.0), EPS, 1.0
            )
        )
    first, second, third = _candidate_probabilities(
        output,
        direct_second,
        direct_third,
        np.asarray(rank_raw, dtype=float),
        order_manifest["best_candidate"],
    )
    output["prob_win"] = first
    output["prob_second"] = second
    output["prob_third"] = third
    output["prob_top2"] = np.clip(first + second, 0.0, 1.0)
    output["prob_top3_order"] = np.clip(first + second + third, 0.0, 1.0)
    output["order_rank_score"] = np.asarray(rank_raw, dtype=float)
    output["order_model_version"] = order_manifest.get("version", ORDER_VERSION)
    output["win_rank_model"] = output.groupby("race_id")["prob_win"].rank(
        ascending=False, method="first"
    )
    output["second_rank_model"] = output.groupby("race_id")["prob_second"].rank(
        ascending=False, method="first"
    )
    output["third_rank_model"] = output.groupby("race_id")["prob_third"].rank(
        ascending=False, method="first"
    )
    return output


def train_order_models(
    dataset_path: str | Path,
    base_manifest_path: str | Path,
    output_dir: str | Path,
    report_dir: str | Path,
    device: str = "cpu",
    max_races: int | None = None,
    stop_after_failures: int = 4,
    min_improvement: float = 1e-5,
    random_state: int = 42,
) -> Path:
    dataset_path = Path(dataset_path).resolve()
    base_manifest_path = Path(base_manifest_path).resolve()
    output_dir = Path(output_dir).resolve()
    report_dir = Path(report_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    oof_path = Path(base_manifest["oof_predictions_path"])
    if not oof_path.is_absolute():
        oof_path = base_manifest_path.parent / oof_path

    _status(report_dir, "load", str(oof_path))
    frame, numeric, categorical = _load_training_frame(
        dataset_path, oof_path, base_manifest, max_races
    )
    train_mask, validation_mask, test_mask, split = _split_masks(frame)
    feature_frame = _prepare_feature_frame(frame, numeric, categorical)
    preprocessor = _preprocessor(numeric, categorical)
    _status(
        report_dir,
        "preprocess",
        f"rows={len(frame)} races={frame['race_id'].nunique()} features={len(numeric) + len(categorical)}",
    )
    matrix = preprocessor.fit_transform(feature_frame.loc[train_mask])  # noqa: F841
    full_matrix = preprocessor.transform(feature_frame)

    _status(report_dir, "fit_lgbm_positions", f"device={device}")
    lgbm_second, lgbm_third, position_device = _fit_lgbm_positions(
        full_matrix, frame, train_mask, device, random_state
    )
    _status(report_dir, "fit_ranker", f"device={device}")
    ranker, ranker_device = _fit_ranker(
        full_matrix, frame, train_mask, device, random_state + 10
    )
    _status(report_dir, "fit_hist_positions", "cpu")
    hist_second, hist_third = _fit_hist_positions(
        full_matrix, frame, train_mask, random_state + 20
    )

    lgbm_prob = _position_probabilities(frame, full_matrix, lgbm_second, lgbm_third)
    hist_prob = _position_probabilities(frame, full_matrix, hist_second, hist_third)
    rank_raw = np.asarray(ranker.predict(full_matrix), dtype=float)
    validation = frame.loc[validation_mask].reset_index(drop=True)
    validation_indices = np.flatnonzero(validation_mask)
    baseline_validation = _metrics(validation, baseline=True)
    best_metrics = baseline_validation
    best_candidate = {
        "name": "current_residual_sampler",
        "position_algorithm": "baseline",
        "rank_weight": 0.0,
        "winner_rank_weight": 0.0,
        "temperature": 1.0,
        "assignment": False,
    }
    ledger: list[dict] = [
        {
            "attempt": 0,
            "name": best_candidate["name"],
            "accepted": True,
            "consecutive_failures": 0,
            "validation_metrics": baseline_validation,
        }
    ]
    candidates = [
        {"name": "position_lgbm", "position_algorithm": "lgbm", "rank_weight": 0.0},
        {
            "name": "position_lgbm_rank_025",
            "position_algorithm": "lgbm",
            "rank_weight": 0.25,
        },
        {
            "name": "position_lgbm_winner_rank_005",
            "position_algorithm": "lgbm",
            "rank_weight": 0.0,
            "winner_rank_weight": 0.05,
        },
        {
            "name": "position_lgbm_winner_rank_010",
            "position_algorithm": "lgbm",
            "rank_weight": 0.0,
            "winner_rank_weight": 0.10,
        },
        {
            "name": "position_lgbm_winner_rank_015",
            "position_algorithm": "lgbm",
            "rank_weight": 0.0,
            "winner_rank_weight": 0.15,
        },
        {
            "name": "position_lgbm_rank_010",
            "position_algorithm": "lgbm",
            "rank_weight": 0.10,
        },
        {
            "name": "position_lgbm_rank_035",
            "position_algorithm": "lgbm",
            "rank_weight": 0.35,
        },
        {
            "name": "position_lgbm_rank_025_temp_080",
            "position_algorithm": "lgbm",
            "rank_weight": 0.25,
            "temperature": 0.80,
        },
        {
            "name": "position_lgbm_rank_025_temp_120",
            "position_algorithm": "lgbm",
            "rank_weight": 0.25,
            "temperature": 1.20,
        },
        {"name": "position_histgb", "position_algorithm": "histgb", "rank_weight": 0.0},
        {
            "name": "position_lgbm_rank_050",
            "position_algorithm": "lgbm",
            "rank_weight": 0.50,
        },
        {
            "name": "position_lgbm_rank_075",
            "position_algorithm": "lgbm",
            "rank_weight": 0.75,
        },
        {
            "name": "ranker_only",
            "position_algorithm": "ranker",
            "rank_weight": 1.0,
            "assignment": False,
        },
        {
            "name": "position_lgbm_sequential",
            "position_algorithm": "lgbm",
            "rank_weight": 0.0,
            "assignment": False,
        },
        {
            "name": "position_histgb_rank_025",
            "position_algorithm": "histgb",
            "rank_weight": 0.25,
        },
        {
            "name": "position_histgb_rank_050",
            "position_algorithm": "histgb",
            "rank_weight": 0.50,
        },
        {
            "name": "position_histgb_rank_075",
            "position_algorithm": "histgb",
            "rank_weight": 0.75,
        },
        {
            "name": "position_lgbm_rank_050_temp_070",
            "position_algorithm": "lgbm",
            "rank_weight": 0.50,
            "temperature": 0.70,
        },
        {
            "name": "position_lgbm_rank_050_temp_090",
            "position_algorithm": "lgbm",
            "rank_weight": 0.50,
            "temperature": 0.90,
        },
        {
            "name": "position_lgbm_rank_050_temp_110",
            "position_algorithm": "lgbm",
            "rank_weight": 0.50,
            "temperature": 1.10,
        },
        {
            "name": "position_lgbm_rank_050_temp_140",
            "position_algorithm": "lgbm",
            "rank_weight": 0.50,
            "temperature": 1.40,
        },
        {
            "name": "position_histgb_sequential",
            "position_algorithm": "histgb",
            "rank_weight": 0.0,
            "assignment": False,
        },
    ]
    consecutive_failures = 0
    for attempt, candidate in enumerate(candidates, start=1):
        candidate = {
            "temperature": 1.0,
            "winner_rank_weight": 0.0,
            "assignment": True,
            **candidate,
        }
        if candidate["position_algorithm"] == "histgb":
            direct_second, direct_third = hist_prob
        elif candidate["position_algorithm"] == "ranker":
            residual = np.maximum(
                frame["prob_place"].to_numpy(dtype=float)
                - frame["prob_win"].to_numpy(dtype=float),
                EPS,
            )
            direct_second = _normalize_by_race(frame, residual)
            direct_third = direct_second
        else:
            direct_second, direct_third = lgbm_prob
        first, second, third = _candidate_probabilities(
            frame,
            direct_second,
            direct_third,
            rank_raw,
            candidate,
        )
        metrics = _metrics(
            validation,
            first[validation_indices],
            second[validation_indices],
            third[validation_indices],
            assignment=bool(candidate["assignment"]),
        )
        accepted = metrics["composite"] > best_metrics["composite"] + min_improvement
        if accepted:
            best_candidate = candidate
            best_metrics = metrics
            consecutive_failures = 0
        else:
            consecutive_failures += 1
        ledger.append(
            {
                "attempt": attempt,
                "name": candidate["name"],
                "accepted": accepted,
                "consecutive_failures": consecutive_failures,
                "validation_metrics": metrics,
            }
        )
        _write_json(report_dir / "experiment_ledger.json", ledger)
        _status(
            report_dir,
            "experiment",
            f"attempt={attempt} name={candidate['name']} accepted={accepted} failures={consecutive_failures}",
        )
        # The first ten cover winner blending, temperature, ranking, and a second
        # algorithm. Do not let an arbitrary grid order hide a structural family.
        if attempt >= 10 and consecutive_failures >= stop_after_failures:
            break

    if consecutive_failures < stop_after_failures:
        raise RuntimeError(
            "candidate grid ended before the consecutive-failure stop condition"
        )

    test = frame.loc[test_mask].reset_index(drop=True)
    test_indices = np.flatnonzero(test_mask)
    baseline_test = _metrics(test, baseline=True)
    best_first = np.zeros(len(frame), dtype=float)
    best_second = np.zeros(len(frame), dtype=float)
    best_third = np.zeros(len(frame), dtype=float)
    if best_candidate["position_algorithm"] == "baseline":
        best_test = baseline_test
    else:
        if best_candidate["position_algorithm"] == "histgb":
            direct_second, direct_third = hist_prob
        elif best_candidate["position_algorithm"] == "ranker":
            residual = np.maximum(
                frame["prob_place"].to_numpy(dtype=float)
                - frame["prob_win"].to_numpy(dtype=float),
                EPS,
            )
            direct_second = _normalize_by_race(frame, residual)
            direct_third = direct_second
        else:
            direct_second, direct_third = lgbm_prob
        best_first, best_second, best_third = _candidate_probabilities(
            frame, direct_second, direct_third, rank_raw, best_candidate
        )
        best_test = _metrics(
            test,
            best_first[test_indices],
            best_second[test_indices],
            best_third[test_indices],
            assignment=bool(best_candidate.get("assignment", True)),
        )

    bootstrap_test = (
        {}
        if best_candidate["position_algorithm"] == "baseline"
        else paired_bootstrap_comparison(
            test,
            best_first[test_indices],
            best_second[test_indices],
            best_third[test_indices],
            assignment=bool(best_candidate.get("assignment", True)),
            samples=2000,
            seed=random_state + 100,
        )
    )

    composite_test = dict(bootstrap_test.get("composite") or {})
    test_improved = (
        best_test["composite"] > baseline_test["composite"] + min_improvement
        and float(composite_test.get("ci_low", 0.0)) > 0.0
        and float(composite_test.get("holm_adjusted_p", 1.0)) < 0.05
    )
    if best_candidate["position_algorithm"] == "baseline" or not test_improved:
        reason = (
            "no candidate improved the fixed validation holdout"
            if best_candidate["position_algorithm"] == "baseline"
            else "validation winner did not significantly improve the untouched test holdout"
        )
        summary = {
            "version": ORDER_VERSION,
            "created_at": _now(),
            "deployed": False,
            "reason": reason,
            "split": split,
            "baseline_validation": baseline_validation,
            "baseline_test": baseline_test,
            "best_validation": best_metrics,
            "best_test": best_test,
            "paired_bootstrap_test": bootstrap_test,
            "best_candidate": best_candidate,
            "attempts": len(ledger) - 1,
            "consecutive_failures": consecutive_failures,
        }
        _write_json(report_dir / "summary.json", summary)
        _status(
            report_dir, "completed_no_change", f"{best_candidate['name']}: {reason}"
        )
        return report_dir / "summary.json"

    _status(report_dir, "refit_best", best_candidate["name"])

    # This holdout is the order-model equivalent of OOF data for downstream
    # ticket training. The fitted position/rank models only saw the earlier 60%.
    artifact_tag = (
        f"{str(base_manifest.get('run_tag') or 'base')}_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    honest_mask = validation_mask | test_mask
    honest_indices = np.flatnonzero(honest_mask)
    # Keep evaluation labels with the honest OOF artifact so downstream shadow
    # experiments do not have to scan the multi-gigabyte feature dataset again.
    order_oof = frame.loc[
        honest_mask, ["race_id", "umaban", "race_date", "finish_position"]
    ].copy()
    order_oof["prob_win"] = best_first[honest_indices]
    order_oof["prob_second"] = best_second[honest_indices]
    order_oof["prob_third"] = best_third[honest_indices]
    order_oof["order_rank_score"] = rank_raw[honest_indices]
    order_oof["win_rank_model"] = order_oof.groupby("race_id")["prob_win"].rank(
        ascending=False, method="first"
    )
    order_oof["second_rank_model"] = order_oof.groupby("race_id")["prob_second"].rank(
        ascending=False, method="first"
    )
    order_oof["third_rank_model"] = order_oof.groupby("race_id")["prob_third"].rank(
        ascending=False, method="first"
    )
    order_oof_path = output_dir / f"order_oof_predictions_{artifact_tag}.csv.gz"
    order_oof.to_csv(order_oof_path, index=False, compression="gzip")

    final_preprocessor = _preprocessor(numeric, categorical)
    final_matrix = final_preprocessor.fit_transform(feature_frame)
    preprocessor_path = f"preprocessor_{artifact_tag}.joblib"
    joblib.dump(final_preprocessor, output_dir / preprocessor_path)
    position_algorithm = best_candidate["position_algorithm"]
    second_path = ""
    third_path = ""
    if position_algorithm == "histgb":
        final_second, final_third = _fit_hist_positions(
            final_matrix, frame, np.ones(len(frame), dtype=bool), random_state + 30
        )
        second_path = f"second_histgb_{artifact_tag}.joblib"
        third_path = f"third_histgb_{artifact_tag}.joblib"
        joblib.dump(final_second, output_dir / second_path)
        joblib.dump(final_third, output_dir / third_path)
    elif position_algorithm == "lgbm":
        final_second, final_third, _ = _fit_lgbm_positions(
            final_matrix,
            frame,
            np.ones(len(frame), dtype=bool),
            device,
            random_state + 30,
        )
        second_path = f"second_lgbm_{artifact_tag}.joblib"
        third_path = f"third_lgbm_{artifact_tag}.joblib"
        joblib.dump(final_second, output_dir / second_path)
        joblib.dump(final_third, output_dir / third_path)
    ranker_path = ""
    if (
        float(best_candidate.get("rank_weight", 0.0)) > 0
        or float(best_candidate.get("winner_rank_weight", 0.0)) > 0
        or position_algorithm == "ranker"
    ):
        final_ranker, _ = _fit_ranker(
            final_matrix,
            frame,
            np.ones(len(frame), dtype=bool),
            device,
            random_state + 40,
        )
        ranker_path = f"ranker_lambdarank_{artifact_tag}.joblib"
        joblib.dump(final_ranker, output_dir / ranker_path)

    order_manifest = {
        "version": ORDER_VERSION,
        "created_at": _now(),
        "base_manifest_run_tag": base_manifest.get("run_tag", ""),
        "dataset_path": str(dataset_path),
        "oof_path": str(oof_path),
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "artifact_tag": artifact_tag,
        "preprocessor_path": preprocessor_path,
        "second_model_path": second_path,
        "third_model_path": third_path,
        "ranker_model_path": ranker_path,
        "best_candidate": best_candidate,
        "split": split,
        "baseline_validation": baseline_validation,
        "best_validation": best_metrics,
        "baseline_test": baseline_test,
        "best_test": best_test,
        "paired_bootstrap_test": bootstrap_test,
        "order_oof_predictions_path": order_oof_path.name,
        "order_oof_rows": int(len(order_oof)),
        "order_oof_races": int(order_oof["race_id"].nunique()),
        "position_device": position_device,
        "ranker_device": ranker_device,
        "attempts": len(ledger) - 1,
        "consecutive_failures": consecutive_failures,
    }
    order_manifest_path = output_dir / f"order_manifest_{artifact_tag}.json"
    _write_json(order_manifest_path, order_manifest)
    _write_json(output_dir / "order_manifest.json", order_manifest)
    relative = os.path.relpath(order_manifest_path, base_manifest_path.parent).replace(
        "\\", "/"
    )
    relative_oof = os.path.relpath(order_oof_path, base_manifest_path.parent).replace(
        "\\", "/"
    )
    with manifest_publish_lock(base_manifest_path):
        latest_base_manifest = json.loads(
            base_manifest_path.read_text(encoding="utf-8")
        )
        if str(latest_base_manifest.get("run_tag") or "") != str(
            base_manifest.get("run_tag") or ""
        ):
            raise RuntimeError("base manifest changed while order model was training")
        latest_base_manifest["order_model"] = {
            "enabled": True,
            "path": relative,
            "version": ORDER_VERSION,
            "best_candidate": best_candidate["name"],
            "test_metrics": best_test,
            "paired_bootstrap_test": bootstrap_test,
            "oof_predictions_path": relative_oof,
            "oof_rows": int(len(order_oof)),
            "oof_races": int(order_oof["race_id"].nunique()),
        }
        _write_json(base_manifest_path, latest_base_manifest)
    summary = {
        "version": ORDER_VERSION,
        "created_at": _now(),
        "deployed": True,
        "split": split,
        "baseline_validation": baseline_validation,
        "best_validation": best_metrics,
        "baseline_test": baseline_test,
        "best_test": best_test,
        "paired_bootstrap_test": bootstrap_test,
        "best_candidate": best_candidate,
        "attempts": len(ledger) - 1,
        "consecutive_failures": consecutive_failures,
        "order_manifest": str(order_manifest_path),
    }
    _write_json(report_dir / "summary.json", summary)
    _status(report_dir, "completed", best_candidate["name"])
    return order_manifest_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--report-dir", required=True)
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--max-races", type=int)
    parser.add_argument("--stop-after-failures", type=int, default=4)
    args = parser.parse_args()
    print(
        train_order_models(
            args.dataset,
            args.manifest,
            args.output_dir,
            args.report_dir,
            device=args.device,
            max_races=args.max_races,
            stop_after_failures=args.stop_after_failures,
        )
    )


if __name__ == "__main__":
    main()
