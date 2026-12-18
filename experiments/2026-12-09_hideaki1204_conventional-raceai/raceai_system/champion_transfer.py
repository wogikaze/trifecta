"""Bounded historical transfer of diagnosed Champion advantages; no promotion."""

from __future__ import annotations

import argparse
import gc
import hashlib
import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from raceai_system import champion_exploration as e
from raceai_system.champion_historical import CUTOFF, SHARED, SHARED_EXTRA
from raceai_system.modeling import _segment_mask
from raceai_system.stacking import _pipeline as stack_pipeline
from raceai_system.strict_pit_oof import fit_platt
from raceai_system.train import _apply_calibration, _pipeline

EXPERIMENT = "champion_stack_oof_refresh_pit91_v1"
CONTEXT_EXPERIMENT = "champion_stack_context_pit91_v1"
MIXED_EXPERIMENT = "champion_mixed_global_pit91_v1"
EXPERIMENTS = {
    "refresh": EXPERIMENT,
    "context_stack": CONTEXT_EXPERIMENT,
    "mixed_global": MIXED_EXPERIMENT,
}
GATE = {k: v for k, v in e.GATE.items() if k != "direct_champion_confirmation"}


def check_calendar(metadata):
    text = (
        metadata.race_date.fillna("")
        .astype(str)
        .str.replace("年", "-", regex=False)
        .str.replace("月", "-", regex=False)
        .str.replace("日", "", regex=False)
    )
    dates = pd.to_datetime(text, format="mixed", errors="coerce")
    mismatch = dates.isna() | metadata.race_id.astype(str).str[:4].ne(
        dates.dt.strftime("%Y")
    )
    e.require(not mismatch.any(), "Unresolved raw history race-year/date mismatch")
    return dict(races=len(metadata), missing_dates=0, race_year_date_mismatches=0)


def partitions(frame, start, end):
    dates = pd.to_datetime(frame.race_date).dt.normalize()
    past = pd.Index(dates[dates.lt(start)].unique()).sort_values()
    e.require(len(past) > 730, "Insufficient historical dates")
    base_end = past[int(len(past) * 0.8)]
    meta_start = past[int(len(past) * 0.9)]
    refresh_start = past[int(len(past) * 0.95)]
    masks = dict(
        train=dates.lt(base_end),
        calibration=dates.ge(base_end) & dates.lt(meta_start),
        meta=dates.ge(meta_start) & dates.lt(start),
        refresh_train=dates.lt(refresh_start),
        refresh_meta=dates.ge(refresh_start) & dates.lt(start),
        final_train=dates.lt(start),
        validation=dates.ge(start) & dates.lt(end),
    )
    ranges = {}
    for key, mask in masks.items():
        rows = dates[mask]
        e.require(len(rows) > 0, "Empty chronological partition: " + key)
        ranges[key] = dict(
            date_min=str(rows.min().date()),
            date_max=str(rows.max().date()),
            rows=int(mask.sum()),
            races=int(frame.loc[mask, "race_id"].nunique()),
        )
    e.require(
        ranges["train"]["date_max"]
        < ranges["calibration"]["date_min"]
        <= ranges["calibration"]["date_max"]
        < ranges["meta"]["date_min"],
        "Calibration leakage",
    )
    e.require(
        ranges["refresh_train"]["date_max"] < ranges["refresh_meta"]["date_min"],
        "Refresh self-use",
    )
    e.require(
        ranges["final_train"]["date_max"] < ranges["validation"]["date_min"],
        "Future labels in fit",
    )
    e.require(
        (masks["refresh_meta"] <= masks["meta"]).all(),
        "Refresh outside meta population",
    )
    return masks, ranges


def normalize(frame, raw):
    raw = np.clip(np.asarray(raw, float), 1e-6, 1 - 1e-6)
    denominator = (
        pd.Series(raw, index=frame.index).groupby(frame.race_id).transform("sum")
    )
    p = raw / denominator.to_numpy()
    e.require(np.isfinite(p).all(), "Invalid WIN probability")
    return p


def stack_context(frame):
    surface = frame.track_type.fillna("").astype(str)
    encoded = np.select(
        [
            surface.str.contains("芝", regex=False),
            surface.str.contains("ダ", regex=False),
            surface.str.contains("障", regex=False),
        ],
        [1.0, 0.0, 2.0],
        default=np.nan,
    )
    return pd.DataFrame(
        {
            "stack_field_size": pd.to_numeric(frame.field_size),
            "stack_distance": pd.to_numeric(frame.distance),
            "stack_surface": encoded,
        },
        index=frame.index,
    ).astype("float32")


def disable_internal_holdout(pipeline):
    estimator = pipeline.named_steps["model"]
    if "early_stopping" in estimator.get_params():
        pipeline.set_params(model__early_stopping=False)
    return pipeline


def equal_race_weights(frame):
    observed = (
        frame.groupby("race_id", sort=False).race_id.transform("size").to_numpy(float)
    )
    declared = pd.to_numeric(frame.field_size, errors="raise").to_numpy(float)
    e.require(
        len(frame) > 0
        and np.isfinite(declared).all()
        and (declared >= 2).all()
        and np.array_equal(observed, declared),
        "Race-equal weights require complete declared fields",
    )
    weights = 1.0 / observed
    return weights / weights.mean()


def recency_weights(frame, half_life_days):
    e.require(
        np.isfinite(half_life_days) and half_life_days > 0, "Invalid recency half-life"
    )
    dates = pd.to_datetime(frame.race_date, errors="coerce").dt.normalize()
    e.require(
        len(frame) > 0
        and dates.notna().all()
        and dates.groupby(frame.race_id).nunique().eq(1).all(),
        "Recency weights require one valid date per race",
    )
    age = (dates.max() - dates).dt.days.to_numpy(float)
    weights = np.exp2(-age / half_life_days)
    e.require(
        np.isfinite(weights).all() and (weights > 0).all(), "Invalid recency weights"
    )
    return weights / weights.mean()


def ranking_probability(model, frame, features):
    scores = np.asarray(model.predict(frame[features]), dtype=float)
    e.require(
        scores.shape == (len(frame),) and np.isfinite(scores).all(),
        "Nonfinite or malformed ranking scores",
    )
    observed = (
        frame.groupby("race_id", sort=False).race_id.transform("size").to_numpy(float)
    )
    e.require(
        np.array_equal(observed, frame.field_size.to_numpy(float)),
        "Incomplete ranking inference query",
    )
    probability = e._softmax_by_race(frame, scores, temperature=1.0)
    e.require(
        np.isfinite(probability).all() and (probability > 0).all(),
        "Invalid ranking probability",
    )
    return probability


def fit_recipe(
    frame,
    masks,
    manifest,
    progress,
    hypothesis="refresh",
    extra_training=None,
    fold_start=None,
    strict_temporal=False,
    equal_race_weight=False,
    recency_half_life_days=None,
    ranking_objective=None,
    lgbm_replacement=None,
    native_categorical=False,
):
    e.require(
        hypothesis in EXPERIMENTS or hypothesis == "control",
        "Unknown transfer hypothesis",
    )
    e.require(
        ranking_objective in (None, "rank_xendcg"), "Unsupported ranking objective"
    )
    e.require(
        lgbm_replacement in (None, "xgb", "mlp"), "Unsupported base-family replacement"
    )
    e.require(
        not (equal_race_weight and recency_half_life_days is not None),
        "Do not combine weighting hypotheses",
    )
    weighted = equal_race_weight or recency_half_life_days is not None
    e.require(
        not weighted or hypothesis == "control",
        "Do not combine race weighting with another transfer hypothesis",
    )
    e.require(
        ranking_objective is None
        or (hypothesis == "control" and not weighted and extra_training is None),
        "Do not combine ranking objective with other hypotheses",
    )
    e.require(
        lgbm_replacement is None
        or (
            hypothesis == "control"
            and not weighted
            and ranking_objective is None
            and extra_training is None
        ),
        "Do not combine model-family replacement with other hypotheses",
    )
    e.require(
        not native_categorical
        or (
            hypothesis == "control"
            and not weighted
            and ranking_objective is None
            and lgbm_replacement is None
            and extra_training is None
        ),
        "Do not combine native categorical with other hypotheses",
    )
    weighting = (
        "equal_total_per_race_mean_one"
        if equal_race_weight
        else "exponential_recency_mean_one"
        if recency_half_life_days is not None
        else "uniform"
    )
    features = manifest["feature_columns"]
    numeric, categorical = manifest["numeric_columns"], manifest["categorical_columns"]
    if native_categorical:
        e.require(
            bool(categorical)
            and len(set(numeric + categorical)) == len(features)
            and set(numeric + categorical) == set(features),
            "Invalid native categorical schema",
        )
    keys = manifest["stacking"]["targets"]["win"]["feature_keys"]
    old_meta = pd.DataFrame(np.nan, index=frame.index[masks["meta"]], columns=keys)
    fresh_meta = old_meta.copy()
    final = pd.DataFrame(np.nan, index=frame.index[masks["validation"]], columns=keys)
    candidate_final = final.copy()
    if hypothesis == "mixed_global":
        e.require(
            extra_training is not None
            and len(extra_training) > 0
            and fold_start is not None,
            "Qualified extra training and exact fold cutoff required",
        )
        e.require(
            not extra_training.race_id.isin(frame.race_id).any(),
            "Extra population overlaps common races",
        )
        e.require(extra_training.race_date.lt(CUTOFF).all(), "Post-cutoff extra data")
        extra_training = extra_training.copy(deep=False)
        extra_training.index = pd.RangeIndex(
            len(frame), len(frame) + len(extra_training)
        )
        initial_cutoff = frame.loc[masks["calibration"], "race_date"].min()
        final_cutoff = pd.Timestamp(fold_start)
        e.require(
            frame.loc[masks["final_train"], "race_date"].max() < final_cutoff,
            "Invalid common final-fit cutoff",
        )
    records = []
    specs = [x for x in manifest["models"] if x["target"] == "win"]
    for i, spec in enumerate(specs):
        segment = _segment_mask(frame, spec["segment_type"], spec["segment_value"])
        local = {k: mask & segment for k, mask in masks.items()}
        key = spec["stack_feature"]
        if not local["meta"].any() and not local["validation"].any():
            records.append(dict(key=key, status="not_applicable"))
            continue
        minimum = 200 if spec["segment_type"] == "circuit" else 3000
        holdout_rows = int((local["calibration"] | local["meta"]).sum())
        if (
            local["final_train"].sum() < minimum
            or holdout_rows < 100
            or frame.loc[local["train"], "is_win"].nunique() < 2
        ):
            records.append(dict(key=key, status="insufficient_history"))
            continue
        rank_this = ranking_objective is not None and spec["algorithm"] == "lgbm"
        algorithm = (
            lgbm_replacement
            if spec["algorithm"] == "lgbm" and lgbm_replacement is not None
            else spec["algorithm"]
        )

        def model():
            instance = _pipeline(
                "lgbm" if algorithm == "mlp" else algorithm,
                numeric,
                categorical,
                42,
                device="cpu",
            )
            if algorithm == "mlp":
                instance.set_params(
                    preprocessor__num=Pipeline(
                        [
                            (
                                "imputer",
                                SimpleImputer(
                                    strategy="median", keep_empty_features=True
                                ),
                            ),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    preprocessor__cat__encoder=OneHotEncoder(
                        handle_unknown="ignore", sparse_output=False, dtype=np.float32
                    ),
                    model=MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        activation="relu",
                        solver="adam",
                        alpha=0.0001,
                        batch_size=4096,
                        learning_rate_init=0.001,
                        max_iter=40,
                        early_stopping=False,
                        n_iter_no_change=10,
                        random_state=42,
                    ),
                )
            if rank_this:
                parameters = instance.named_steps["model"].get_params()
                parameters.update(
                    objective=ranking_objective, metric="ndcg", objective_seed=42
                )
                instance.set_params(model=e.LGBMRanker(**parameters))
            if algorithm in ("lgbm", "xgb"):
                instance.set_params(model__n_jobs=2)
            if strict_temporal:
                disable_internal_holdout(instance)
            return instance

        def fit(mask, phase):
            progress(dict(phase=phase, model=i + 1, total=len(specs), key=key))
            fitted = model()
            if algorithm == "mlp":
                fitted.set_params(model__batch_size=min(4096, int(mask.sum())))
            if rank_this:
                subset = frame.loc[mask]
                observed = (
                    subset.groupby("race_id", sort=False)
                    .race_id.transform("size")
                    .to_numpy(float)
                )
                e.require(
                    np.array_equal(observed, subset.field_size.to_numpy(float)),
                    "Incomplete ranking training query",
                )
                e.fit_base(fitted, subset, features, ranking=True)
                return fitted
            kwargs = {}
            if native_categorical and algorithm == "lgbm":
                kwargs["model__categorical_feature"] = list(
                    range(len(numeric), len(numeric) + len(categorical))
                )
            if equal_race_weight:
                kwargs["model__sample_weight"] = equal_race_weights(frame.loc[mask])
            elif recency_half_life_days is not None:
                kwargs["model__sample_weight"] = recency_weights(
                    frame.loc[mask], recency_half_life_days
                )
            fitted.fit(
                frame.loc[mask, features],
                frame.loc[mask, "is_win"].astype(int),
                **kwargs,
            )
            return fitted

        def probability(instance, mask):
            subset = frame.loc[mask]
            return (
                ranking_probability(instance, subset, features)
                if rank_this
                else instance.predict_proba(subset[features])[:, 1]
            )

        with threadpool_limits(limits=2):
            initial = fit(local["train"], "initial_base_fit")
            raw = (
                probability(initial, local["calibration"])
                if local["calibration"].any()
                else np.empty(0)
            )
            calibration = fit_platt(raw, frame.loc[local["calibration"], "is_win"])
            if local["meta"].any():
                values = _apply_calibration(
                    probability(initial, local["meta"]), calibration
                )
                old_meta.loc[frame.index[local["meta"]], key] = values
                fresh_meta.loc[frame.index[local["meta"]], key] = values
            del initial
            if hypothesis == "refresh" and local["refresh_meta"].any():
                refreshed = fit(local["refresh_train"], "refreshed_oof_base_fit")
                values = _apply_calibration(
                    probability(refreshed, local["refresh_meta"]), calibration
                )
                fresh_meta.loc[frame.index[local["refresh_meta"]], key] = values
                del refreshed
            # Stack-only hypotheses share final bases; population changes are isolated to globals below.
            if local["validation"].any():
                latest = fit(
                    local["final_train"],
                    "baseline_full_final_fit"
                    if hypothesis == "mixed_global"
                    else "shared_full_final_fit",
                )
                final.loc[frame.index[local["validation"]], key] = _apply_calibration(
                    probability(latest, local["validation"]), calibration
                )
                del latest
            candidate_final.loc[frame.index[local["validation"]], key] = final.loc[
                frame.index[local["validation"]], key
            ]
            mixed = hypothesis == "mixed_global" and spec["segment_type"] == "global"
            extra_counts = {}
            candidate_calibration = calibration
            if mixed:

                def mixed_fit(mask, cutoff, phase):
                    selected = extra_training.loc[extra_training.race_date.lt(cutoff)]
                    e.require(
                        len(selected) > 0 and selected.race_date.max() < cutoff,
                        "No strictly past extra population",
                    )
                    columns = list(
                        dict.fromkeys(
                            features + ["is_win", "race_date", "race_id", "umaban"]
                        )
                    )
                    training = pd.concat(
                        [frame.loc[mask, columns], selected[columns]], copy=False
                    )
                    training = training.sort_values(
                        ["race_date", "race_id", "umaban"], kind="stable"
                    )
                    for column in categorical:
                        training[column] = training[column].astype(object)
                    progress(
                        dict(
                            phase=phase,
                            model=i + 1,
                            total=len(specs),
                            key=key,
                            common_rows=int(mask.sum()),
                            extra_rows=len(selected),
                            cutoff=str(cutoff.date()),
                        )
                    )
                    instance = model()
                    instance.fit(training[features], training.is_win.astype(int))
                    count = dict(
                        rows=len(selected),
                        date_max=str(selected.race_date.max().date()),
                        cutoff_exclusive=str(cutoff.date()),
                    )
                    del training, selected
                    gc.collect()
                    return instance, count

                initial_mixed, extra_counts["initial"] = mixed_fit(
                    local["train"], initial_cutoff, "mixed_global_initial_fit"
                )
                raw = initial_mixed.predict_proba(
                    frame.loc[local["calibration"], features]
                )[:, 1]
                candidate_calibration = fit_platt(
                    raw, frame.loc[local["calibration"], "is_win"]
                )
                fresh_meta.loc[frame.index[local["meta"]], key] = _apply_calibration(
                    initial_mixed.predict_proba(frame.loc[local["meta"], features])[
                        :, 1
                    ],
                    candidate_calibration,
                )
                del initial_mixed
                gc.collect()
                final_mixed, extra_counts["final"] = mixed_fit(
                    local["final_train"], final_cutoff, "mixed_global_final_fit"
                )
                candidate_final.loc[frame.index[local["validation"]], key] = (
                    _apply_calibration(
                        final_mixed.predict_proba(
                            frame.loc[local["validation"], features]
                        )[:, 1],
                        candidate_calibration,
                    )
                )
                del final_mixed
        records.append(
            dict(
                key=key,
                status="fitted",
                calibration=calibration,
                candidate_calibration=candidate_calibration,
                rows={k: int(mask.sum()) for k, mask in local.items()},
                extra_population=extra_counts,
                same_calibration_both_arms=not mixed,
                same_full_final_predictions_both_arms=not mixed,
                internal_random_holdout_disabled=strict_temporal,
                base_training_weighting=weighting,
                recency_half_life_days=recency_half_life_days,
                objective=ranking_objective if rank_this else "binary",
                ranking_score_temperature=1.0 if rank_this else None,
                algorithm=algorithm,
                native_categorical=bool(native_categorical and algorithm == "lgbm"),
            )
        )
        gc.collect()
    for matrix in (old_meta, fresh_meta, final, candidate_final):
        e.require(matrix[keys[:2]].notna().all().all(), "Global prediction missing")
    probabilities = {}
    for arm, matrix in (("baseline", old_meta), ("candidate", fresh_meta)):
        if hypothesis == "control" and arm == "candidate":
            continue
        inference = final[keys] if arm == "baseline" else candidate_final[keys]
        if arm == "candidate" and hypothesis == "context_stack":
            matrix = pd.concat(
                [old_meta, stack_context(frame.loc[masks["meta"]])], axis=1
            )
            inference = pd.concat(
                [inference, stack_context(frame.loc[masks["validation"]])], axis=1
            )
        progress(dict(phase="stack_fit", arm=arm))
        stack = stack_pipeline(manifest["stacking"]["targets"]["win"]["algorithm"], 42)
        if strict_temporal:
            disable_internal_holdout(stack)
        with threadpool_limits(limits=2):
            stack.fit(matrix, frame.loc[masks["meta"], "is_win"].astype(int))
            raw = stack.predict_proba(inference)[:, 1]
        probabilities[arm] = normalize(frame.loc[masks["validation"]], raw)
    baseline_digest = (
        hashlib.sha256(pd.util.hash_pandas_object(final, index=True).values.tobytes())
        .hexdigest()
        .upper()
    )
    binding = dict(
        baseline_final_base_predictions_sha256=baseline_digest,
        candidate_final_base_predictions_sha256=hashlib.sha256(
            pd.util.hash_pandas_object(candidate_final, index=True).values.tobytes()
        )
        .hexdigest()
        .upper(),
        same_final_bases_both_arms=hypothesis != "mixed_global",
        replaced_meta_rows=int(masks["refresh_meta"].sum())
        if hypothesis == "refresh"
        else 0,
        direct_stack_context=list(stack_context(frame.iloc[:1]).columns)
        if hypothesis == "context_stack"
        else [],
        initial_meta_rows=int(masks["meta"].sum()),
    )
    binding["internal_random_holdout_disabled"] = strict_temporal
    binding["base_training_weighting"] = weighting
    binding["recency_half_life_days"] = recency_half_life_days
    binding["lgbm_ranking_objective"] = ranking_objective
    binding["lgbm_replacement"] = lgbm_replacement
    binding["native_categorical"] = native_categorical
    if hypothesis != "mixed_global":
        binding["shared_final_base_predictions_sha256"] = baseline_digest
    return probabilities, records, binding


def prepare(root, hypothesis="refresh"):
    e.require(hypothesis in EXPERIMENTS, "Unknown hypothesis")
    out = root / "research/active" / EXPERIMENTS[hypothesis]
    e.require(not out.exists(), "Experiment exists; no result-dependent rerun")
    e.require(
        e.sha(root / "models/active_bundle.json") == e.CHAMPION_SHA, "Champion changed"
    )
    diagnosis = e.read(
        root / "research/active/champion_advantage_diagnosis/diagnosis.json"
    )
    qualified = diagnosis["historical_input_qualification"]
    e.require(
        qualified["status"] == "PIT_HISTORICAL_INPUTS_QUALIFIED",
        "Historical inputs not qualified",
    )
    e.require(
        e.sha(root / SHARED) == qualified["binding"]["sha256"],
        "Qualified inputs changed",
    )
    manifest_path = Path(diagnosis["manifest"]["path"])
    e.require(
        e.sha(manifest_path) == diagnosis["manifest"]["sha256"],
        "Champion manifest changed",
    )
    manifest = e.read(manifest_path)
    selected = qualified["qualified_features"]
    manifest = {
        **manifest,
        "feature_columns": selected,
        "numeric_columns": [x for x in manifest["numeric_columns"] if x in selected],
        "categorical_columns": [
            x for x in manifest["categorical_columns"] if x in selected
        ],
    }
    parent = e.read(root / "research/active" / e.EXPERIMENT / "experiment.json")
    snapshot = qualified["snapshot"]
    stat = Path(snapshot["path"]).stat()
    e.require(
        stat.st_size == snapshot["size"] and stat.st_mtime_ns == snapshot["mtime_ns"],
        "Frozen history source changed",
    )
    with sqlite3.connect(
        Path(snapshot["path"]).as_uri() + "?mode=ro&immutable=1", uri=True
    ) as conn:
        conn.execute("PRAGMA query_only=ON")
        metadata = pd.read_sql_query(
            """SELECT a.race_id,COALESCE(NULLIF(v.race_date,''),i.race_date) AS race_date
            FROM (SELECT DISTINCT race_id FROM race_results) a LEFT JOIN race_environment v ON a.race_id=v.race_id
            LEFT JOIN race_info i ON a.race_id=i.race_id""",
            conn,
        )
    calendar = check_calendar(metadata)
    package = root / "models/challengers/champion_win_temperature_v1"
    policy = e.read(package / "evidence_policy.json")
    for name, digest in policy["frozen_original_files"].items():
        e.require(e.sha(package / name) == digest, "Track A frozen file changed")
    completed_prerequisites = {}
    prerequisites = (
        []
        if hypothesis == "refresh"
        else [EXPERIMENT]
        if hypothesis == "context_stack"
        else [EXPERIMENT, CONTEXT_EXPERIMENT]
    )
    for name in prerequisites:
        prior = root / "research/active" / name
        completed = e.read(prior / "experiment.json")
        e.require(
            completed["status"] == "COMPLETE" and completed["decision"] == "DROP",
            "Previous fixed candidate has not completed with DROP",
        )
        e.require(
            completed["feature_binding"]["sha256"] == qualified["binding"]["sha256"]
            and completed["gate"] == GATE,
            "The common baseline or historical gate changed",
        )
        completed_prerequisites[name] = dict(
            experiment=e.record(prior / "experiment.json"),
            metrics=e.record(prior / "metrics.json"),
            predictions=e.record(prior / "historical_oof.parquet"),
            decision="DROP",
        )
    previous = (
        completed_prerequisites.get(EXPERIMENT)
        if hypothesis == "context_stack"
        else None
    )
    extra = None
    if hypothesis == "mixed_global":
        extra = diagnosis["extra_global_input_qualification"]
        e.require(
            extra["status"] == "PIT_GLOBAL_TRAIN_ONLY_INPUTS_QUALIFIED",
            "Extra training population not qualified",
        )
        e.require(
            extra["feature_columns"] == selected
            and extra["common_inputs"]["sha256"] == qualified["binding"]["sha256"],
            "Extra schema or common baseline drift",
        )
        e.require(
            e.sha(root / SHARED_EXTRA) == extra["binding"]["sha256"],
            "Extra training data changed",
        )
    hypotheses = {
        "refresh": (
            "Refreshing the late meta-training base origin transfers full-final freshness into the Champion stack",
            "Only late meta inputs are replaced by refreshed earlier-date OOF predictions; same final bases, Platt, stack family, feature schema and meta rows",
            "FULL_FINAL_FRESHNESS_AND_STACK_META_POPULATION",
        ),
        "context_stack": (
            "Direct existing race descriptors condition the specialist combination on field size, distance and surface",
            "Add only three existing race descriptors to the stack; base inputs/models, OOF origin, Platt, final bases and HistGB parameters are identical",
            "ENSEMBLE_STACK_AND_SEGMENTATION_ADVANTAGE",
        ),
        "mixed_global": (
            "The Champion's mixed-circuit global training population supplies transferable ranking information missing from JRA-only refits",
            "Only global LGBM/HistGB base training receives qualified extra prior-date races; JRA segment fits, calibration/meta identities, stack family, features, folds and gate are unchanged",
            "TRAINING_UNIVERSE_ADVANTAGE",
        ),
    }
    description, change, element = hypotheses[hypothesis]
    state = dict(
        experiment_id=out.name,
        hypothesis_id=hypothesis,
        level=1,
        status="PREPARED",
        created_at=e.timestamp(),
        hypothesis=description,
        primary_change=change,
        diagnosis_source=diagnosis["completion_source"],
        identified_element=element,
        baseline="Champion-compatible maximal-qualified historical JRA baseline: 91 inputs, 43 specification keys, original model families, disjoint chronological Platt/meta, uniform weights, full-final bases, HistGB stack, analytic race normalization",
        baseline_is_exact_champion_reproduction=False,
        baseline_deviations=qualified["limitations"]
        + [
            "58 live/dynamic/unqualified features excluded",
            "CPU instead of original GPU",
            "date-atomic disjoint calibration/meta instead of reusing calibration rows for stack training",
        ],
        hypothesis_family="TRAINING_UNIVERSE"
        if hypothesis == "mixed_global"
        else "ENSEMBLE_STACK",
        family_attempt=2 if hypothesis == "context_stack" else 1,
        total_level1_attempt=list(EXPERIMENTS).index(hypothesis) + 1,
        maximum_family_attempts=2,
        maximum_major_hypotheses=3,
        retries=0,
        prior_family_attempt=previous,
        completed_prerequisites=completed_prerequisites,
        frozen_common_baseline=completed_prerequisites.get(EXPERIMENT)
        if hypothesis == "mixed_global"
        else None,
        extra_training_binding=extra["binding"] if extra else None,
        extra_training_qualification=extra if extra else None,
        feature_binding=qualified["binding"],
        feature_qualification_source=qualified["source"],
        historical_calendar_check=calendar,
        track_a_at_start=e.read(package / "evidence_status.json"),
        label_binding=parent["historical_data"],
        source=e.record(Path(__file__)),
        source_bindings={
            name: e.record(root / "raceai_system" / name)
            for name in (
                "champion_exploration.py",
                "champion_historical.py",
                "train.py",
                "stacking.py",
                "modeling.py",
                "strict_pit_oof.py",
            )
        },
        champion=e.record(root / "models/active_bundle.json"),
        champion_manifest=diagnosis["manifest"],
        fitted_manifest=manifest,
        gate=GATE,
        fold_boundaries=e.FOLDS,
        seed=42,
        threads=2,
        device="cpu",
        fit_plan=(
            "earliest 80% dates base; next 10% dates Platt; last 10% meta; candidate refresh at 95% of past dates; both final bases all past dates"
            if hypothesis == "refresh"
            else "earliest 80% dates base; next 10% dates Platt; last 10% meta; no origin refresh; extra population only in candidate global initial/final fits at identical date cutoffs"
            if hypothesis == "mixed_global"
            else "earliest 80% dates base; next 10% dates Platt; last 10% meta; no base-origin refresh; both final bases all past dates"
        ),
        context_stack_contract=dict(
            columns=["stack_field_size", "stack_distance", "stack_surface"],
            surface_encoding="contains turf=1, dirt=0, obstacle=2, otherwise NaN; no outcomes or market inputs",
            differences_from_old_context_experiment="stack gating on three existing race descriptors; not eight new horse-relative base predictors",
            oof_origin="unchanged baseline origin; no refreshed base fits",
            tuning=False,
        )
        if hypothesis == "context_stack"
        else None,
        mixed_global_contract=dict(
            changed_specs="global target=win only; exactly original global LGBM and HistGB families",
            initial_extra_cutoff="strictly before the common calibration-start date",
            final_extra_cutoff="strictly before the nominal fold start, not first observed JRA validation date",
            calibration_and_meta="unchanged common JRA identities only, no extra rows",
            conditional_segments="unchanged JRA-only fits and predictions",
            sample_weights="uniform",
            row_order="stable race_date/race_id/numeric umaban",
            stack_context_added=False,
            no_fourth_experiment=True,
        )
        if hypothesis == "mixed_global"
        else None,
        segment_minimum="Production train.py defaults: 200 circuit / 3000 other total past rows; at least 100 combined holdout rows; both target classes in initial train",
        segment_minimum_limitation="original CLI minimum was not preserved; use the bound Production source default, not the earlier common-refit 20000 minimum",
        saved261_role="DIAGNOSTIC_ONLY_NOT_TRAINING_NOT_SELECTION_NOT_REQUIRED_FOR_KEEP",
        selection_rule="First fixed candidate satisfying every gate may advance; context stack only after first DROP; mixed global only after both stack DROPs; stop after the third Level1. No 261 selection or threshold changes",
        historical_cutoff_exclusive=CUTOFF,
        prospective_rows_used=0,
        current_odds_features=False,
        historical_result_market_priors=True,
        bootstrap=0,
        tuning=False,
        folds=[],
        production_changes=0,
        active_bundle_changes=0,
        forward_changes=0,
        shadow_changes=0,
    )
    out.mkdir(parents=True)
    e.save(out / "experiment.json", state)
    (out / "decision.md").write_text(
        "# Champion Stack Transfer\n\nRUNNING; fixed historical-only gates. Saved261 is diagnostic only. No Production changes.\n",
        encoding="utf-8",
    )
    return state


def load(state):
    for key in ("feature_binding", "label_binding"):
        e.require(
            e.sha(state[key]["path"]) == state[key]["sha256"], "Frozen data changed"
        )
    feature = pd.read_parquet(state["feature_binding"]["path"])
    e.require(
        feature.race_date.max() < pd.Timestamp(CUTOFF),
        "Diagnostic/prospective rows in selection",
    )
    e.require(
        not {"row_num", "finish_position", "is_win"}.intersection(feature.columns),
        "Current label in feature freeze",
    )
    labels = pd.read_parquet(
        state["label_binding"]["path"], columns=e.KEYS + ["finish_position"]
    )
    for column in ("race_id", "horse_id"):
        labels[column] = labels[column].astype(str)
    labels["umaban"] = pd.to_numeric(labels.umaban, errors="raise").astype(int)
    labels = labels.loc[labels.race_id.isin(feature.race_id)]
    frame = feature.merge(labels, on=e.KEYS, how="left", validate="one_to_one")
    e.require(frame.finish_position.notna().all(), "Missing historical labels")
    valid = frame.groupby("race_id").finish_position.agg(
        lambda values: all(values.eq(k).sum() == 1 for k in (1, 2, 3))
    )
    e.require(valid.all(), "Ambiguous historical top3")
    frame["is_win"] = frame.finish_position.eq(1).astype("int8")
    return frame


def load_extra(state, common):
    binding = state.get("extra_training_binding")
    if binding is None:
        return None
    e.require(
        e.sha(binding["path"]) == binding["sha256"], "Qualified extra training changed"
    )
    extra = pd.read_parquet(binding["path"])
    expected = (
        e.KEYS
        + ["race_date"]
        + state["fitted_manifest"]["feature_columns"]
        + ["is_win"]
    )
    e.require(list(extra.columns) == expected, "Extra training schema mismatch")
    extra["race_date"] = pd.to_datetime(extra.race_date).dt.normalize()
    e.require(extra.race_date.lt(CUTOFF).all(), "Post-cutoff extra training targets")
    e.require(
        not extra.race_id.isin(common.race_id).any(),
        "Extra training overlaps the common population",
    )
    e.require(
        not extra.duplicated(e.KEYS).any() and extra.is_win.isin([0, 1]).all(),
        "Extra label/key defect",
    )
    e.require(
        len(extra) == state["extra_training_qualification"]["rows"],
        "Extra training row count mismatch",
    )
    for c in state["fitted_manifest"]["numeric_columns"]:
        e.require(
            not np.isinf(extra[c].to_numpy(float)).any(), "Infinite extra predictor"
        )
    for c in state["fitted_manifest"]["categorical_columns"]:
        extra[c] = extra[c].astype("category")
    return extra


def run(root, hypothesis="refresh"):
    state = prepare(root, hypothesis)
    out = root / "research/active" / state["experiment_id"]
    state.update(status="RUNNING", worker_pid=os.getpid(), started_at=e.timestamp())
    e.save(out / "experiment.json", state)
    try:
        frame = load(state)
        extra = load_extra(state, frame)
        state["data_quality"] = dict(
            rows=len(frame),
            races=int(frame.race_id.nunique()),
            duplicate_keys=int(frame.duplicated(e.KEYS).sum()),
            date_max=str(frame.race_date.max().date()),
            infinite_values=int(
                np.isinf(frame.select_dtypes(include=np.number).to_numpy()).sum()
            ),
            qualified_feature_count=len(state["fitted_manifest"]["feature_columns"]),
        )
        if extra is not None:
            state["extra_data_quality"] = dict(
                rows=len(extra),
                races=int(extra.race_id.nunique()),
                common_race_overlap=0,
                validation_calibration_meta_rows=0,
                date_max=str(extra.race_date.max().date()),
                role="global base training only; strict fold cutoffs applied at each fit",
            )
        e.require(
            state["data_quality"]["duplicate_keys"]
            == state["data_quality"]["infinite_values"]
            == 0,
            "Historical quality check failed",
        )
        e.save(out / "experiment.json", state)
        for fid, (start, end) in enumerate(e.FOLDS):
            e.require(
                e.sha(Path(__file__)) == state["source"]["sha256"],
                "Experiment source changed during run",
            )
            for binding in state["source_bindings"].values():
                e.require(
                    e.sha(binding["path"]) == binding["sha256"],
                    "Research implementation changed during run",
                )
            masks, ranges = partitions(frame, start, end)

            def progress(value):
                state["progress"] = dict(
                    fold=fid + 1, updated_at=e.timestamp(), **value
                )
                e.save(out / "experiment.json", state)
                print(state["progress"], flush=True)

            probabilities, records, binding = fit_recipe(
                frame,
                masks,
                state["fitted_manifest"],
                progress,
                hypothesis,
                extra_training=extra,
                fold_start=start,
            )
            validation = frame.loc[masks["validation"]]
            baseline_control = (
                state.get("frozen_common_baseline") or state["prior_family_attempt"]
            )
            if baseline_control:
                bound = baseline_control["predictions"]
                e.require(
                    e.sha(bound["path"]) == bound["sha256"],
                    "Prior baseline predictions changed",
                )
                prior = pd.read_parquet(bound["path"])
                prior = prior.loc[prior.fold_id.eq(fid), e.KEYS + ["baseline"]]
                aligned = validation[e.KEYS].merge(
                    prior, on=e.KEYS, how="left", validate="one_to_one"
                )
                e.require(
                    len(aligned) == len(prior) and aligned.baseline.notna().all(),
                    "Common baseline race alignment changed",
                )
                maximum = float(
                    np.max(
                        np.abs(aligned.baseline.to_numpy() - probabilities["baseline"])
                    )
                )
                e.require(
                    maximum <= 1e-12, "Common 91-input baseline did not reproduce"
                )
                binding["prior_common_baseline_maximum_difference"] = maximum
            fold = dict(fold=fid, ranges=ranges, binding=binding, model_records=records)
            predictions = validation[e.KEYS + ["race_date"]].copy()
            predictions["fold_id"] = fid
            for arm, values in probabilities.items():
                fold[arm] = e.race_metrics(validation, values)
                predictions[arm] = values
            path = out / "historical_oof.parquet"
            previous = pd.read_parquet(path) if path.exists() else predictions.iloc[:0]
            e.require(
                not previous.race_id.isin(predictions.race_id).any(), "OOF overlap"
            )
            pd.concat([previous, predictions], ignore_index=True).to_parquet(
                path.with_suffix(".tmp"), index=False
            )
            os.replace(path.with_suffix(".tmp"), path)
            state["folds"].append(fold)
            e.save(out / "experiment.json", state)
            e.save(
                out / "metrics.json",
                dict(
                    folds=[
                        {k: v for k, v in x.items() if k != "model_records"}
                        for x in state["folds"]
                    ]
                ),
            )
            print(
                "FOLD_COMPLETE",
                fid + 1,
                fold["baseline"],
                fold["candidate"],
                flush=True,
            )
            e.require(
                e.sha(root / "models/active_bundle.json") == e.CHAMPION_SHA,
                "Champion changed",
            )
        metrics = e.adjudicate(state["folds"])
        metrics.pop("historical_decision")
        metrics.update(
            decision="KEEP" if all(metrics["gates"].values()) else "DROP",
            gate=GATE,
            folds=[
                {k: v for k, v in f.items() if k != "model_records"}
                for f in state["folds"]
            ],
            prediction_binding=e.record(out / "historical_oof.parquet"),
            saved261_selection_used=False,
            prospective_rows_used=0,
            production_changed=False,
        )
        e.save(out / "metrics.json", metrics)
        state.update(
            status="COMPLETE", decision=metrics["decision"], completed_at=e.timestamp()
        )
        e.save(out / "experiment.json", state)
        pooled = metrics["pooled"]
        lines = [
            "# Champion Advantage Transfer",
            "",
            metrics["decision"],
            "",
            "Champion-compatible 91-input full-final baseline; not an exact historical Production replay.",
            state["primary_change"],
            "",
            "| Metric | Baseline | Candidate |",
            "| --- | ---: | ---: |",
        ]
        for key in ("top1", "nll", "brier"):
            lines.append(
                f"| {key} | {pooled['baseline'][key]:.8f} | {pooled['candidate'][key]:.8f} |"
            )
        lines += [
            "",
            "Historical selection only: five fixed folds, ending before 2026-08-22.",
            "Saved261: DIAGNOSTIC_ONLY, not used in KEEP/DROP. No bootstrap or tuning.",
            "KEEP requires a separate Level2 package; this run never promotes or changes Production.",
        ]
        (out / "decision.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("DECISION", metrics["decision"], flush=True)
    except Exception as exc:
        state.update(
            status="FAILED",
            error=dict(
                type=type(exc).__name__, message=str(exc), timestamp=e.timestamp()
            ),
        )
        e.save(out / "experiment.json", state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--hypothesis", choices=list(EXPERIMENTS), default="refresh")
    args = parser.parse_args()
    run(args.root.resolve(), args.hypothesis)


if __name__ == "__main__":
    main()
