"""Historical-only, bounded WIN experiments using the existing Champion recipe."""

from __future__ import annotations

import argparse
import copy
import gc
import os
import sqlite3
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from raceai_system import champion_exploration as e
from raceai_system import champion_transfer as t
from raceai_system.champion_historical import CUTOFF, PriorIndex

EXPERIMENT = "champion_actor_interactions_pit91_v1"
SEARCH_ATTEMPT = 12
ACTOR_SOURCES = ["horse_win_rate", "jockey_win_rate", "trainer_win_rate"]
ACTOR_FEATURES = [
    "actor_horse_jockey_product",
    "actor_horse_trainer_product",
    "actor_jockey_trainer_product",
    "actor_jockey_minus_horse_logit",
    "actor_trainer_minus_horse_logit",
]
CONTEXT_FEATURES = list(e.CONTEXT_SPECS)
UNCERTAINTY_SPECS = {
    "unc_horse_surface_win_sd": ("horse_surface_win_rate", "horse_surface_starts"),
    "unc_horse_distance_win_sd": ("horse_distance_win_rate", "horse_distance_starts"),
    "unc_jockey_surface_win_sd": ("jockey_surface_win_rate", "jockey_surface_starts"),
    "unc_trainer_surface_win_sd": (
        "trainer_surface_win_rate",
        "trainer_surface_starts",
    ),
}
UNCERTAINTY_FEATURES = list(UNCERTAINTY_SPECS)
DISTANCE_FEATURES = [
    "distance_fit_slope_per_1000m",
    "distance_fit_expected_finish_pct",
    "distance_fit_extrapolation_sd",
    "distance_fit_residual_std",
]
DISTANCE_CACHE = "research/shared/champion_distance_response_v1.parquet"
MIN_PRIOR_STARTS = 4
FEATURES = [
    "recent_finish_slope5",
    "recent_finish_std5",
    "recent_finish_last_minus3",
    "recent_finish_mean2_minus5",
    "recent_finish_best3",
    "recent_time_slope5",
    "recent_time_std5",
    "recent_time_mean2_minus5",
]
REFERENCE = "research/active/champion_recent_form_chrono_pit91_v2"
CLOSED_FORM_RUN = "research/active/champion_recent_form_reliability_pit91_v1"
PREVIOUS_WEIGHT_RUN = "research/active/champion_equal_race_weight_pit91_v1"
CLOSED_WEIGHT_RUN = "research/active/champion_recency_weight_pit91_v1"
PREVIOUS_OBJECTIVE_RUN = "research/active/champion_rank_xendcg_pit91_v1"
PREVIOUS_MODEL_RUN = "research/active/champion_xgb_binary_pit91_v1"
PREVIOUS_DISTANCE_RUN = "research/active/champion_distance_response_pit91_v1"
CLOSED_MODEL_RUN = "research/active/champion_mlp_binary_pit91_v1"
PREVIOUS_CATEGORY_RUN = "research/active/champion_native_categories_pit91_v1"
OLD_CONTEXT_RUN = "research/active/champion_race_context_pit27_v1"
PREVIOUS_CONTEXT_RUN = "research/active/champion_context_transfer_pit91_v1"
PREVIOUS_UNCERTAINTY_RUN = "research/active/champion_estimate_uncertainty_pit91_v1"
CACHE = "research/shared/champion_recent_form_v1.parquet"
STRICT_BASELINE = "research/shared/champion_chronological_baseline_pit91_v1.parquet"


def recent_form(target, history):
    """Only strictly prior-day horse results can enter a target feature row."""
    e.require(not target.duplicated(e.KEYS).any(), "Duplicate target identity")
    e.require(
        not history.duplicated(["race_id", "umaban"]).any(),
        "Duplicate history identity",
    )
    e.require(
        target.horse_id.ne("").all() and history.horse_id.ne("").all(),
        "Missing horse identity",
    )
    e.require(
        target.race_date.notna().all() and history.race_date.notna().all(),
        "Missing date",
    )
    e.require(
        target.race_date.lt(CUTOFF).all() and history.race_date.lt(CUTOFF).all(),
        "Post-cutoff data",
    )
    history = history.sort_values(["race_date", "race_id", "umaban"], kind="stable")
    lookup = PriorIndex(history, target, ["horse_id"])
    result = target[e.KEYS + ["race_date"]].copy()
    for source, prefix in (("finish_pct", "finish"), ("time_per_100m", "time")):
        values = lookup.history[source].to_numpy(float)
        lag = np.full((len(target), 5), np.nan)
        for k in range(5):
            pos = lookup.pos - k
            valid = lookup.valid & (pos >= lookup.start)
            lag[valid, k] = values[pos[valid]]
        finite = np.isfinite(lag)
        n = finite.sum(axis=1)
        y = np.where(finite, lag, 0.0)
        x = np.broadcast_to(np.arange(5, dtype=float), lag.shape)
        sx = np.where(finite, x, 0.0).sum(axis=1)
        sy = y.sum(axis=1)
        denominator = n * np.where(finite, x * x, 0.0).sum(axis=1) - sx * sx
        numerator = n * (y * x).sum(axis=1) - sx * sy
        slope = np.divide(
            numerator,
            denominator,
            out=np.full(len(target), np.nan),
            where=denominator > 0,
        )
        mean = np.divide(sy, n, out=np.full(len(target), np.nan), where=n > 0)
        variance = (
            np.divide(
                (y * y).sum(axis=1), n, out=np.full(len(target), np.nan), where=n > 0
            )
            - mean * mean
        )
        result[f"recent_{prefix}_slope5"] = -slope
        result[f"recent_{prefix}_std5"] = np.where(
            n >= 2, np.sqrt(np.maximum(variance, 0)), np.nan
        )
        count2 = finite[:, :2].sum(axis=1)
        mean2 = np.divide(
            y[:, :2].sum(axis=1),
            count2,
            out=np.full(len(target), np.nan),
            where=count2 > 0,
        )
        result[f"recent_{prefix}_mean2_minus5"] = mean2 - mean
        if prefix == "finish":
            count3 = finite[:, :3].sum(axis=1)
            mean3 = np.divide(
                y[:, :3].sum(axis=1),
                count3,
                out=np.full(len(target), np.nan),
                where=count3 > 0,
            )
            result["recent_finish_last_minus3"] = lag[:, 0] - mean3
            result["recent_finish_best3"] = np.where(
                count3 > 0,
                np.where(finite[:, :3], lag[:, :3], np.inf).min(axis=1),
                np.nan,
            )
    result[FEATURES] = result[FEATURES].astype("float32")
    e.require(
        not np.isinf(result[FEATURES].to_numpy()).any(), "Infinite recent-form feature"
    )
    return result[e.KEYS + ["race_date"] + FEATURES]


def build_recent_cache(root, state, progress):
    path = root / CACHE
    e.require(not path.exists(), "Derived cache already exists; do not overwrite")
    target = pd.read_parquet(
        state["feature_binding"]["path"], columns=e.KEYS + ["race_date"]
    )
    target["race_date"] = pd.to_datetime(target.race_date).dt.normalize()
    binding = state["history_snapshot"]
    snapshot = Path(binding["path"])
    stat = snapshot.stat()
    e.require(
        stat.st_size == binding["size"] and stat.st_mtime_ns == binding["mtime_ns"],
        "Frozen history snapshot drift",
    )
    with sqlite3.connect(snapshot.as_uri() + "?mode=ro&immutable=1", uri=True) as conn:
        conn.execute("PRAGMA query_only=ON")
        metadata = pd.read_sql_query(
            """SELECT a.race_id,COALESCE(NULLIF(v.race_date,''),i.race_date) AS race_date,v.distance
            FROM (SELECT DISTINCT race_id FROM race_results) a LEFT JOIN race_environment v ON a.race_id=v.race_id
            LEFT JOIN race_info i ON a.race_id=i.race_id""",
            conn,
        )
        state["calendar_audit"] = t.check_calendar(metadata)
        text = (
            metadata.race_date.astype(str)
            .str.replace("年", "-", regex=False)
            .str.replace("月", "-", regex=False)
            .str.replace("日", "", regex=False)
        )
        metadata["race_date"] = pd.to_datetime(text, format="mixed").dt.normalize()
        selected = metadata.loc[
            metadata.race_date.lt(CUTOFF), ["race_id", "race_date", "distance"]
        ]
        e.require(not selected.race_id.duplicated().any(), "Many-to-many metadata")
        ids = selected.race_id.tolist()
        chunks = []
        for offset in range(0, len(ids), 5000):
            subset = ids[offset : offset + 5000]
            placeholders = ",".join("?" for _ in subset)
            raw = pd.read_sql_query(
                f"""SELECT race_id,umaban,horse_id,row_num,time,
                COUNT(*) OVER (PARTITION BY race_id) AS field_size FROM race_results
                WHERE race_id IN ({placeholders})""",
                conn,
                params=subset,
                dtype_backend="pyarrow",
            )
            raw = raw.merge(selected, on="race_id", how="left", validate="many_to_one")
            raw["finish"] = pd.to_numeric(
                raw.row_num.astype("string[pyarrow]").str.extract(
                    r"(\d+)", expand=False
                ),
                errors="coerce",
            ).astype(float)
            raw = raw.loc[raw.finish.notna()].copy()
            raw["finish_pct"] = (raw.finish - 1.0) / (
                pd.to_numeric(raw.field_size).astype(float) - 1.0
            ).replace(0, np.nan)
            parts = (
                raw.time.fillna("")
                .astype("string[pyarrow]")
                .str.extract(r"(?:(\d+):)?(\d+(?:\.\d+)?)")
            )
            seconds = pd.to_numeric(parts[0], errors="coerce").fillna(0).astype(
                float
            ) * 60 + pd.to_numeric(parts[1], errors="coerce").astype(float)
            raw["time_per_100m"] = (
                seconds
                * 100.0
                / pd.to_numeric(raw.distance, errors="coerce")
                .astype(float)
                .replace(0, np.nan)
            )
            raw["horse_id"] = raw.horse_id.fillna("").astype(str)
            raw["race_id"] = raw.race_id.astype(str)
            raw["umaban"] = pd.to_numeric(raw.umaban, errors="raise").astype(int)
            chunks.append(
                raw[
                    [
                        "race_id",
                        "umaban",
                        "horse_id",
                        "race_date",
                        "finish_pct",
                        "time_per_100m",
                    ]
                ]
            )
            progress(
                dict(
                    phase="recent_history_read",
                    races_read=min(offset + 5000, len(ids)),
                    total_races=len(ids),
                )
            )
        history = pd.concat(chunks, ignore_index=True)
    history = history.loc[history.horse_id.ne("")].copy()
    progress(
        dict(
            phase="recent_feature_derivation",
            history_rows=len(history),
            target_rows=len(target),
        )
    )
    result = recent_form(target, history)
    e.require(
        list(result.columns) == e.KEYS + ["race_date"] + FEATURES,
        "Feature schema mismatch",
    )
    temporary = path.with_suffix(".tmp.parquet")
    result.to_parquet(temporary, index=False)
    os.replace(temporary, path)
    return e.record(path)


def protected(root, state):
    e.require(
        e.sha(root / "models/active_bundle.json") == e.CHAMPION_SHA, "Champion changed"
    )
    for binding in state["source_bindings"].values():
        e.require(
            e.sha(binding["path"]) == binding["sha256"],
            "Research source changed during run",
        )
    package = root / "models/challengers/champion_win_temperature_v1"
    for name, digest in state["track_a_frozen"].items():
        e.require(e.sha(package / name) == digest, "Track A frozen artifact changed")
    for name in ("baseline_prediction", "derived_feature_binding"):
        binding = state.get(name)
        if binding:
            e.require(
                e.sha(binding["path"]) == binding["sha256"],
                "Frozen research binding changed: " + name,
            )


def reliable_form(frame):
    counts = pd.to_numeric(frame.horse_starts, errors="raise").astype(float)
    valid = counts.dropna()
    e.require(
        np.isfinite(valid).all()
        and valid.ge(0).all()
        and valid.eq(np.floor(valid)).all(),
        "Invalid prior-start count",
    )
    result = frame.copy()
    result.loc[counts.fillna(0).lt(MIN_PRIOR_STARTS), FEATURES] = np.nan
    return result


def distance_response(target, history):
    """Per-horse, same-surface distance response from strictly earlier dates."""
    e.require(
        not target.duplicated(e.KEYS).any() and not history.duplicated(e.KEYS).any(),
        "Duplicate distance-fit identity",
    )
    for data in (target, history):
        e.require(
            data.race_date.notna().all() and data.race_date.lt(CUTOFF).all(),
            "Missing or post-cutoff distance-fit date",
        )
        e.require(
            data.horse_id.notna().all() and data.horse_id.ne("").all(),
            "Missing distance-fit horse identity",
        )
    valid = (
        np.isfinite(history.distance)
        & history.distance.gt(0)
        & history.finish_pct.between(0, 1)
        & history.track_type.fillna("").ne("")
    )
    past = (
        history.loc[valid]
        .sort_values(["race_date", "race_id", "umaban"], kind="stable")
        .copy()
    )
    past["x"] = past.distance / 1000.0
    past["y"] = past.finish_pct
    past["xx"] = past.x**2
    past["xy"] = past.x * past.y
    past["yy"] = past.y**2
    lookup = PriorIndex(past, target, ["horse_id", "track_type"])
    mx, my = lookup.aggregate("x"), lookup.aggregate("y")
    vx = np.maximum(lookup.aggregate("xx") - mx * mx, 0.0)
    vy = np.maximum(lookup.aggregate("yy") - my * my, 0.0)
    covariance = lookup.aggregate("xy") - mx * my
    supported = np.asarray(
        (lookup.count >= 3)
        & (vx > 1e-10)
        & np.isfinite(target.distance)
        & target.distance.gt(0)
        & target.track_type.fillna("").ne(""),
        dtype=bool,
    )
    slope = np.divide(covariance, vx, out=np.full(len(target), np.nan), where=supported)
    offset = target.distance.to_numpy(float) / 1000.0 - mx
    prediction = np.clip(my + slope * offset, 0.0, 1.0)
    extrapolation = np.divide(
        np.abs(offset), np.sqrt(vx), out=np.full(len(target), np.nan), where=supported
    )
    residual = np.sqrt(np.maximum(vy - slope * covariance, 0.0))
    result = target[e.KEYS + ["race_date"]].copy()
    for name, values in zip(
        DISTANCE_FEATURES, (slope, prediction, extrapolation, residual)
    ):
        result[name] = np.where(supported, values, np.nan).astype("float32")
    e.require(
        not np.isinf(result[DISTANCE_FEATURES].to_numpy()).any(),
        "Infinite distance-fit feature",
    )
    return result


def build_distance_cache(root, state, progress):
    path = root / DISTANCE_CACHE
    e.require(not path.exists(), "Distance cache already exists; do not overwrite")
    columns = e.KEYS + ["race_date", "distance", "track_type", "field_size"]
    target = pd.read_parquet(state["feature_binding"]["path"], columns=columns)
    target["race_date"] = pd.to_datetime(target.race_date).dt.normalize()
    labels = pd.read_parquet(
        state["label_binding"]["path"], columns=e.KEYS + ["finish_position"]
    )
    for column in ("race_id", "horse_id"):
        labels[column] = labels[column].astype(str)
    labels["umaban"] = pd.to_numeric(labels.umaban, errors="raise").astype(int)
    labels = labels.loc[labels.race_id.isin(target.race_id)]
    history = target.merge(labels, on=e.KEYS, how="left", validate="one_to_one")
    e.require(
        history.finish_position.notna().all(), "Missing distance-fit historical finish"
    )
    history["finish_pct"] = (history.finish_position - 1.0) / (
        history.field_size - 1.0
    ).replace(0, np.nan)
    progress(
        dict(
            phase="distance_feature_derivation",
            target_rows=len(target),
            history_rows=len(history),
        )
    )
    result = distance_response(target, history)
    e.require(
        list(result) == e.KEYS + ["race_date"] + DISTANCE_FEATURES,
        "Distance feature schema mismatch",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.parquet")
    result.to_parquet(temporary, index=False)
    os.replace(temporary, path)
    return e.record(path)


def estimate_uncertainty(frame):
    """Posterior SD implied by existing prior-day Beta(1,11) smoothed rates."""
    result = pd.DataFrame(index=frame.index)
    for name, (rate, count) in UNCERTAINTY_SPECS.items():
        e.require(name not in frame.columns, "Existing uncertainty feature: " + name)
        p = pd.to_numeric(frame[rate], errors="raise").to_numpy(float)
        n = pd.to_numeric(frame[count], errors="raise").to_numpy(float)
        known_p = p[~np.isnan(p)]
        known_n = n[~np.isnan(n)]
        e.require(
            np.isfinite(known_p).all() and ((known_p >= 0) & (known_p <= 1)).all(),
            "Invalid historical rate",
        )
        e.require(
            np.isfinite(known_n).all()
            and (known_n >= 0).all()
            and (known_n == np.floor(known_n)).all(),
            "Invalid historical count",
        )
        result[name] = np.sqrt(p * (1.0 - p) / (n + 13.0)).astype("float32")
    return result


def actor_interactions(frame):
    """Fixed within-runner interactions, not joint win probabilities."""
    e.require(
        not set(ACTOR_FEATURES).intersection(frame.columns),
        "Existing actor interaction",
    )
    rates = []
    for name in ACTOR_SOURCES:
        values = pd.to_numeric(frame[name], errors="raise").to_numpy(float)
        known = values[~np.isnan(values)]
        e.require(
            np.isfinite(known).all() and ((known >= 0) & (known <= 1)).all(),
            "Invalid actor historical rate",
        )
        rates.append(values)
    horse, jockey, trainer = rates
    logits = [
        np.log(np.clip(p, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(p, 1e-6, 1.0 - 1e-6)))
        for p in rates
    ]
    values = (
        horse * jockey,
        horse * trainer,
        jockey * trainer,
        logits[1] - logits[0],
        logits[2] - logits[0],
    )
    return pd.DataFrame(
        {name: value.astype("float32") for name, value in zip(ACTOR_FEATURES, values)},
        index=frame.index,
    )


def prepare(root):
    e.require(SEARCH_ATTEMPT <= 12, "Historical search budget exhausted")
    out = root / "research/active" / EXPERIMENT
    e.require(not out.exists(), "Experiment exists; no automatic rerun")
    reference = e.read(root / REFERENCE / "experiment.json")
    closed_form = e.read(root / CLOSED_FORM_RUN / "experiment.json")
    previous_weight = e.read(root / PREVIOUS_WEIGHT_RUN / "experiment.json")
    closed_weight = e.read(root / CLOSED_WEIGHT_RUN / "experiment.json")
    previous_objective = e.read(root / PREVIOUS_OBJECTIVE_RUN / "experiment.json")
    previous_model = e.read(root / PREVIOUS_MODEL_RUN / "experiment.json")
    previous_distance = e.read(root / PREVIOUS_DISTANCE_RUN / "experiment.json")
    closed_model = e.read(root / CLOSED_MODEL_RUN / "experiment.json")
    previous_category = e.read(root / PREVIOUS_CATEGORY_RUN / "experiment.json")
    previous_context = e.read(root / PREVIOUS_CONTEXT_RUN / "experiment.json")
    previous_uncertainty = e.read(root / PREVIOUS_UNCERTAINTY_RUN / "experiment.json")
    policy = e.read(
        root / "models/challengers/champion_win_temperature_v1/evidence_policy.json"
    )
    e.require(
        reference["status"] == "COMPLETE" and reference["decision"] == "DROP",
        "First family attempt must complete with DROP",
    )
    e.require(
        closed_form["status"] == "COMPLETE"
        and closed_form["decision"] == "DROP"
        and closed_form["family_attempt"] == 2,
        "Close recent-form family before moving to a different hypothesis",
    )
    e.require(
        previous_weight["status"] == "COMPLETE"
        and previous_weight["decision"] == "DROP"
        and previous_weight["family_attempt"] == 1,
        "Previous weighting candidate must finish with DROP",
    )
    e.require(
        closed_weight["status"] == "COMPLETE"
        and closed_weight["decision"] == "DROP"
        and closed_weight["family_attempt"] == 2,
        "Close sample-weight family after its second DROP",
    )
    e.require(
        previous_objective["status"] == "COMPLETE"
        and previous_objective["decision"] == "DROP",
        "Previous objective candidate must complete before switching model family",
    )
    e.require(
        previous_model["status"] == "COMPLETE" and previous_model["decision"] == "DROP",
        "Previous model candidate must complete before changing representation",
    )
    e.require(
        previous_distance["status"] == "COMPLETE"
        and previous_distance["decision"] == "DROP",
        "Previous distance candidate must complete before changing model family",
    )
    e.require(
        closed_model["status"] == "COMPLETE"
        and closed_model["decision"] == "DROP"
        and closed_model["family_attempt"] == 2,
        "Close model-family experiments after their second DROP",
    )
    e.require(
        previous_category["status"] == "COMPLETE"
        and previous_category["decision"] == "DROP",
        "Finish previous categorical candidate first",
    )
    e.require(
        previous_context["status"] == "COMPLETE"
        and previous_context["decision"] == "DROP",
        "Finish context transfer before new representation",
    )
    e.require(
        previous_uncertainty["status"] == "COMPLETE"
        and previous_uncertainty["decision"] == "DROP",
        "Finish uncertainty trial before final hypothesis",
    )
    e.require(
        reference["gate"] == t.GATE
        and reference["fold_boundaries"] == [list(x) for x in e.FOLDS],
        "Frozen fold/gate drift",
    )
    e.require(
        reference["internal_validation_contract"]["random_splits"] is False,
        "Strict chronological control required",
    )
    e.require(
        all(
            f["baseline_recipe_binding"]["internal_random_holdout_disabled"]
            for f in reference["folds"]
        ),
        "Baseline internal validation mismatch",
    )
    e.require(
        not set(FEATURES).intersection(reference["fitted_manifest"]["feature_columns"]),
        "Duplicate existing feature",
    )
    e.require(
        not set(DISTANCE_FEATURES).intersection(
            reference["fitted_manifest"]["feature_columns"]
        ),
        "Duplicate distance feature",
    )
    e.require(
        not set(CONTEXT_FEATURES).intersection(
            reference["fitted_manifest"]["feature_columns"]
        ),
        "Duplicate context feature",
    )
    e.require(
        not set(UNCERTAINTY_FEATURES).intersection(
            reference["fitted_manifest"]["feature_columns"]
        ),
        "Duplicate uncertainty feature",
    )
    e.require(
        not set(ACTOR_FEATURES).intersection(
            reference["fitted_manifest"]["feature_columns"]
        ),
        "Duplicate actor feature",
    )
    for name, binding in reference["source_bindings"].items():
        if name not in ("champion_search.py", "champion_transfer.py"):
            e.require(
                e.sha(binding["path"]) == binding["sha256"],
                "Frozen baseline implementation drift: " + name,
            )
    source_names = [
        "champion_search.py",
        "champion_transfer.py",
        "champion_exploration.py",
        "champion_historical.py",
        "train.py",
        "stacking.py",
        "modeling.py",
        "strict_pit_oof.py",
    ]
    state = dict(
        experiment_id=EXPERIMENT,
        level=1,
        status="PREPARED",
        created_at=e.timestamp(),
        hypothesis="Explicit horse/jockey/trainer ability alignment can expose within-runner interactions not represented by separate rates or race-field ranks",
        changed_element="Add five fixed products/logit contrasts from original prior-day actor win rates; original algorithms, Platt, stack and uniform weights unchanged",
        hypothesis_family="ACTOR_ABILITY_INTERACTION",
        family_attempt=1,
        autonomous_search_attempt=SEARCH_ATTEMPT,
        implementation_attempt=1,
        maximum_search_experiments=12,
        maximum_family_drops=2,
        prior_validation_exposure=17,
        prior_experiments=reference["prior_experiments"]
        + [
            Path(REFERENCE).name,
            Path(CLOSED_FORM_RUN).name,
            Path(PREVIOUS_WEIGHT_RUN).name,
            Path(CLOSED_WEIGHT_RUN).name,
            Path(PREVIOUS_OBJECTIVE_RUN).name,
            Path(PREVIOUS_MODEL_RUN).name,
            Path(PREVIOUS_DISTANCE_RUN).name,
            Path(CLOSED_MODEL_RUN).name,
            Path(PREVIOUS_CATEGORY_RUN).name,
            Path(PREVIOUS_CONTEXT_RUN).name,
            Path(PREVIOUS_UNCERTAINTY_RUN).name,
        ],
        baseline=reference["baseline"],
        baseline_prediction=reference["baseline_prediction"],
        feature_binding=reference["feature_binding"],
        label_binding=reference["label_binding"],
        history_snapshot=reference["history_snapshot"],
        fitted_manifest=copy.deepcopy(reference["fitted_manifest"]),
        seed=42,
        threads=2,
        device="cpu",
        gate=t.GATE,
        fold_boundaries=e.FOLDS,
        folds=[],
        added_features=ACTOR_FEATURES,
        duplicate_feature_review={
            "existing": "Original 91 inputs contain separate horse, jockey and trainer prior win rates and field ranks, but not these cross-actor products/contrasts",
            "new": "Within-runner actor alignment, not rolling trends, support masking, race-local opponent margins, uncertainty estimates or final probability calibration",
            "excluded": "DROP feature elements, diagnostic saved261, prospective evidence and current market data",
        },
        expected_validation_races=29200,
        expected_validation_rows=409028,
        historical_cutoff_exclusive=CUTOFF,
        saved261_role="DIAGNOSTIC_ONLY_NOT_USED",
        prospective_rows_used=0,
        source_bindings={
            name: e.record(root / "raceai_system" / name) for name in source_names
        },
        code_commit=subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip(),
        track_a_frozen=policy["frozen_original_files"],
        derived_feature_binding=None,
        production_changed=False,
        future_holdout="No untouched historical period claimed; reused five-fold exposure explicitly recorded",
    )
    state["internal_validation_contract"] = reference["internal_validation_contract"]
    e.require(
        Path(state["baseline_prediction"]["path"]).resolve()
        == (root / STRICT_BASELINE).resolve(),
        "Unexpected strict baseline path",
    )
    state["closed_feature_family"] = dict(
        family="RECENT_FORM",
        attempts=2,
        decisions=["DROP", "DROP"],
        last_experiment=e.record(root / CLOSED_FORM_RUN / "experiment.json"),
        last_metrics=e.record(root / CLOSED_FORM_RUN / "metrics.json"),
        further_threshold_search=False,
        drop_elements_combined=False,
    )
    state["closed_weight_family"] = dict(
        family="SAMPLE_WEIGHTING",
        attempts=2,
        decisions=["DROP", "DROP"],
        last_experiment=e.record(root / CLOSED_WEIGHT_RUN / "experiment.json"),
        last_metrics=e.record(root / CLOSED_WEIGHT_RUN / "metrics.json"),
        further_half_life_or_field_size_search=False,
        drop_elements_combined=False,
    )
    state["previous_objective_attempt"] = dict(
        experiment=e.record(root / PREVIOUS_OBJECTIVE_RUN / "experiment.json"),
        metrics=e.record(root / PREVIOUS_OBJECTIVE_RUN / "metrics.json"),
        decision="DROP",
        element_not_combined=True,
        further_ranking_search=False,
        reason="New listwise loss reduced Top1 and worsened NLL; no clear evidence justifies another objective trial",
    )
    state["previous_model_attempt"] = dict(
        experiment=e.record(root / PREVIOUS_MODEL_RUN / "experiment.json"),
        metrics=e.record(root / PREVIOUS_MODEL_RUN / "metrics.json"),
        decision="DROP",
        element_not_combined=True,
        further_small_gain_tuning=False,
        reason="Top1 gain 0.164pp and NLL gain 0.162% are too small; no depth/tree-count scan",
    )
    state["previous_distance_attempt"] = dict(
        experiment=e.record(root / PREVIOUS_DISTANCE_RUN / "experiment.json"),
        metrics=e.record(root / PREVIOUS_DISTANCE_RUN / "metrics.json"),
        decision="DROP",
        element_not_combined=True,
        further_curve_fitting=False,
        reason="Only 0.086pp Top1 gain, NLL worse; no polynomial or support-threshold scan",
    )
    state["closed_model_family"] = dict(
        family="MODEL_FAMILY",
        attempts=2,
        decisions=["DROP", "DROP"],
        last_experiment=e.record(root / CLOSED_MODEL_RUN / "experiment.json"),
        last_metrics=e.record(root / CLOSED_MODEL_RUN / "metrics.json"),
        further_architecture_or_iteration_search=False,
        drop_elements_combined=False,
    )
    state["previous_categorical_attempt"] = dict(
        experiment=e.record(root / PREVIOUS_CATEGORY_RUN / "experiment.json"),
        metrics=e.record(root / PREVIOUS_CATEGORY_RUN / "metrics.json"),
        decision="DROP",
        element_not_combined=True,
        further_tuning=False,
    )
    state["previous_context_attempt"] = dict(
        experiment=e.record(root / PREVIOUS_CONTEXT_RUN / "experiment.json"),
        metrics=e.record(root / PREVIOUS_CONTEXT_RUN / "metrics.json"),
        decision="DROP",
        element_not_combined=True,
        further_context_variants=False,
    )
    state["previous_uncertainty_attempt"] = dict(
        experiment=e.record(root / PREVIOUS_UNCERTAINTY_RUN / "experiment.json"),
        metrics=e.record(root / PREVIOUS_UNCERTAINTY_RUN / "metrics.json"),
        decision="DROP",
        element_not_combined=True,
        further_uncertainty_search=False,
    )
    state["actor_interaction_contract"] = dict(
        trials=1,
        features=ACTOR_FEATURES,
        sources=ACTOR_SOURCES,
        formula="Three pairwise products; jockey-minus-horse and trainer-minus-horse logit contrasts",
        role="Predictors only: products are not joint WIN probabilities or an independence assumption",
        admissibility="Original frozen prior-day actor rates only, before current-label join; no identity embeddings or new result query",
        missing="Preserve missing rates; clip only logit arguments at 1e-6/1-1e-6; reject invalid finite ranges",
        limits="One fixed representation, no interaction selection or epsilon search",
        native_categorical=False,
        model_replacement=None,
        weighting="uniform",
        parameter_search=False,
        if_drop="NO_CLEAR_HISTORICAL_IMPROVEMENT; search budget exhausted, no thirteenth trial",
    )
    for name in ("feature_columns", "numeric_columns"):
        state["fitted_manifest"][name] += ACTOR_FEATURES
    state["baseline_default_path_compatibility"] = dict(
        reference_source=reference["source_bindings"]["champion_transfer.py"],
        current_source=e.record(root / "raceai_system/champion_transfer.py"),
        change="Optional family, objective and weighting arguments default off; frozen baseline path unchanged",
        verification="Native control parity plus actor product/contrast, label-invariance, missing/boundary validation and full-run alignment tests",
        verification_scope="1468 synthetic races / 28 validation runners: exact probabilities and base-output hash; not a full-data baseline refit",
    )
    protected(root, state)
    for key in ("feature_binding", "label_binding"):
        e.require(
            e.sha(state[key]["path"]) == state[key]["sha256"],
            "Frozen research input changed",
        )
    out.mkdir(parents=True)
    e.save(out / "experiment.json", state)
    (out / "decision.md").write_text(
        "# Historical WIN Experiment\n\nRUNNING; fixed historical gates; no Production or prospective changes.\n",
        encoding="utf-8",
    )
    return state


def error_analysis(frame, probabilities):
    winner = frame.loc[
        frame.is_win.eq(1),
        [
            "race_id",
            "horse_starts",
            "horse_days_since",
            "distance_change",
            "surface_switch",
        ],
    ]
    rows = frame[e.KEYS + ["is_win"]].copy()
    counts = {}
    for arm, p in probabilities.items():
        rows[arm] = p
        top = rows.sort_values(
            ["race_id", arm, "umaban"], ascending=[True, False, True], kind="stable"
        ).drop_duplicates("race_id")
        top = top.set_index("race_id").is_win
        counts[arm] = top
    paired = winner.set_index("race_id").join(
        pd.DataFrame(counts), validate="one_to_one"
    )
    result = {}
    categories = dict(
        all=pd.Series(True, index=paired.index),
        inexperienced=paired.horse_starts.fillna(0).lt(4),
        long_layoff=paired.horse_days_since.ge(120),
        distance_change=paired.distance_change.abs().ge(400),
        surface_switch=paired.surface_switch.eq(1),
    )
    for name, mask in categories.items():
        subset = paired.loc[mask]
        result[name] = dict(
            races=len(subset),
            baseline_hits=int(subset.baseline.sum()),
            candidate_hits=int(subset.candidate.sum()),
        )
    return result


def run(root):
    state = prepare(root)
    out = root / "research/active" / EXPERIMENT
    state.update(status="RUNNING", worker_pid=os.getpid(), started_at=e.timestamp())
    e.save(out / "experiment.json", state)

    def progress(value):
        state["progress"] = dict(updated_at=e.timestamp(), **value)
        e.save(out / "experiment.json", state)
        print(state["progress"], flush=True)

    try:
        raw = pd.read_parquet(
            state["feature_binding"]["path"],
            columns=e.KEYS + ["race_date"] + ACTOR_SOURCES,
        )
        derived = pd.concat(
            [raw[e.KEYS + ["race_date"]], actor_interactions(raw)], axis=1
        )
        e.require(
            not np.isinf(derived[ACTOR_FEATURES].to_numpy()).any(),
            "Infinite actor feature",
        )
        frame = t.load(state)
        frame = frame.merge(
            derived,
            on=e.KEYS + ["race_date"],
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        e.require(
            frame._merge.eq("both").all() and len(frame) == len(derived),
            "Actor identity alignment failed",
        )
        frame = frame.drop(columns="_merge")
        manifest = state["fitted_manifest"]
        e.require(
            not set(
                FEATURES + DISTANCE_FEATURES + CONTEXT_FEATURES + UNCERTAINTY_FEATURES
            ).intersection(manifest["feature_columns"]),
            "DROP feature elements must not be reused",
        )
        reference = pd.read_parquet(state["baseline_prediction"]["path"])
        e.require(
            list(reference.columns) == e.KEYS + ["race_date", "fold_id", "baseline"],
            "Baseline cache schema mismatch",
        )
        e.require(
            not reference.duplicated(e.KEYS).any(),
            "Duplicate baseline prediction identity",
        )
        state["data_quality"] = dict(
            rows=len(frame),
            races=int(frame.race_id.nunique()),
            added_features=len(ACTOR_FEATURES),
            qualified_features=len(manifest["feature_columns"]),
            current_label_in_cache=False,
            actor_features_computed_before_label_join=True,
            old_predictions_used=False,
            same_day_history_violations=0,
            future_history_violations=0,
            current_market_features=False,
            complete_field_check=bool(
                np.array_equal(
                    frame.groupby("race_id").race_id.transform("size").to_numpy(float),
                    frame.field_size.to_numpy(float),
                )
            ),
        )
        e.require(
            state["data_quality"]["complete_field_check"],
            "Incomplete declared fields in research training",
        )
        for fid, (start, end) in enumerate(e.FOLDS):
            protected(root, state)
            masks, ranges = t.partitions(frame, start, end)
            training_arm = "candidate"

            def fold_progress(value):
                progress({**value, "fold": fid + 1, "arm": training_arm})

            progress(dict(fold=fid + 1, phase="candidate_fit"))
            fitted, records, binding = t.fit_recipe(
                frame, masks, manifest, fold_progress, "control", strict_temporal=True
            )
            validation = frame.loc[masks["validation"]]
            baseline = reference.loc[reference.fold_id.eq(fid), e.KEYS + ["baseline"]]
            aligned = validation[e.KEYS].merge(
                baseline, on=e.KEYS, how="left", validate="one_to_one"
            )
            e.require(
                len(aligned) == len(baseline) and aligned.baseline.notna().all(),
                "Frozen baseline alignment failed",
            )
            values = dict(
                baseline=aligned.baseline.to_numpy(), candidate=fitted["baseline"]
            )
            fold = dict(
                fold=fid,
                ranges=ranges,
                candidate_recipe_binding=binding,
                baseline_source=state["baseline_prediction"],
                baseline_fitting="unchanged frozen strict control; no refit",
                model_records=records,
                **{arm: e.race_metrics(validation, p) for arm, p in values.items()},
            )
            predictions = validation[e.KEYS + ["race_date"]].copy()
            predictions["fold_id"] = fid
            for arm, p in values.items():
                predictions[arm] = p
            path = out / "predictions.parquet"
            previous = pd.read_parquet(path) if path.exists() else predictions.iloc[:0]
            e.require(
                not previous.race_id.isin(predictions.race_id).any(),
                "Overlapping validation races",
            )
            pd.concat([previous, predictions], ignore_index=True).to_parquet(
                path.with_suffix(".tmp"), index=False
            )
            os.replace(path.with_suffix(".tmp"), path)
            fold["error_analysis"] = error_analysis(validation, values)
            state["folds"].append(fold)
            progress(dict(fold=fid + 1, phase="FOLD_COMPLETE"))
            gc.collect()
        prediction = pd.read_parquet(out / "predictions.parquet")
        e.require(
            len(prediction) == state["expected_validation_rows"]
            and prediction.race_id.nunique() == state["expected_validation_races"],
            "Fold completeness failed",
        )
        metrics = e.adjudicate(state["folds"])
        metrics.pop("historical_decision")
        metrics.update(
            decision="KEEP" if all(metrics["gates"].values()) else "DROP",
            gate=t.GATE,
            folds=[
                {
                    k: v
                    for k, v in f.items()
                    if k not in ("model_records", "baseline_model_records")
                }
                for f in state["folds"]
            ],
            prediction_binding=e.record(out / "predictions.parquet"),
            prospective_rows_used=0,
            production_changed=False,
        )
        protected(root, state)
        e.save(out / "metrics.json", metrics)
        state.update(
            status="COMPLETE", decision=metrics["decision"], completed_at=e.timestamp()
        )
        e.save(out / "experiment.json", state)
        pooled = metrics["pooled"]
        lines = [
            "# Horse Jockey Trainer Ability Interactions",
            "",
            metrics["decision"],
            "",
            state["hypothesis"],
            "",
            "Champion-compatible historical refit, not exact Production replay. Saved261 and prospective evidence unused.",
            "",
            "| Metric | Baseline | Candidate |",
            "| --- | ---: | ---: |",
        ]
        for key in ("top1", "nll", "brier", "top3_all", "top3_mean_coverage"):
            lines.append(
                f"| {key} | {pooled['baseline'][key]:.8f} | {pooled['candidate'][key]:.8f} |"
            )
        lines += [
            "",
            "Why: " + str(metrics["gates"]),
            "",
            "Next: Level2 historical confirmation and feature ablation if KEEP; if DROP, NO_CLEAR_HISTORICAL_IMPROVEMENT and stop this 12-experiment search. No new hypothesis or Promotion follows.",
            "No Production / Forward / Shadow / Active Bundle / temperature changes.",
        ]
        (out / "decision.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("DECISION", metrics["decision"], flush=True)
    except Exception as exc:
        state.update(
            status="FAILED",
            decision="BLOCKED",
            error=dict(
                type=type(exc).__name__, message=str(exc), timestamp=e.timestamp()
            ),
        )
        e.save(out / "experiment.json", state)
        (out / "decision.md").write_text(
            "# Historical WIN Experiment\n\nBLOCKED\n\n"
            + type(exc).__name__
            + ": "
            + str(exc)
            + "\n\nNo promotion or Production changes. Partial performance is not a completed experiment decision.\n",
            encoding="utf-8",
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve())


if __name__ == "__main__":
    main()
