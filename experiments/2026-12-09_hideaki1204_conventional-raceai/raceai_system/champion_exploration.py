"""Isolated, chronological Champion-compatible WIN feature experiments."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sqlite3
import sys  # noqa: F401
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker
from threadpoolctl import threadpool_limits

from raceai_system.modeling import _segment_mask
from raceai_system.order_models import _softmax_by_race
from raceai_system.stacking import _pipeline as stack_pipeline
from raceai_system.strict_pit_oof import fit_platt
from raceai_system.train import _apply_calibration, _pipeline

EXPERIMENT = "champion_race_context_pit27_v1"
RANK_EXPERIMENT = "champion_racewise_win_objective_pit27_v1"
ANCHOR_SHA = "10B5DACE909F5A186F162C5194A8BB0D76C949B84D4D3A67C7E5EDF34A13ACEF"
CHAMPION_SHA = "071F2C1717F5D2B33B09365199633796BDC3980177B79EE4B0FD1EFDA60B03B9"
DATA_SHA = "FBF4397ED26626ABBAE93DA3AB00F3715372F48B22DD9B7EE57DFC77F34B50F7"
HISTORICAL_REL = "models/research/jra_large_scale_historical_simulation_phase2/jra_large_scale_historical_simulation_phase2_20260925_064702"
FEATURE_SHA = "A037C4275DFDA78DF45FF30177C1A2C0406B9A585028615E2B9FD4EF851E4101"
LABEL_SHA = "76AC3FC5F06A156A214972AFB5A60B2134410E38772E98F696F77C2B1253CB99"
KEYS = ["race_id", "umaban", "horse_id"]
HCIB27 = [
    "distance",
    "age",
    "race_no",
    "horse_starts",
    "horse_win_rate",
    "horse_place_rate",
    "horse_avg_finish",
    "horse_win_rate_5",
    "horse_place_rate_5",
    "horse_avg_finish_5",
    "horse_surface_starts",
    "horse_surface_win_rate",
    "horse_surface_place_rate",
    "horse_distance_starts",
    "horse_distance_win_rate",
    "horse_distance_place_rate",
    "horse_venue_starts",
    "horse_venue_win_rate",
    "horse_venue_place_rate",
    "sex",
    "circuit",
    "track_type",
    "track_direction",
    "venue_code",
    "venue_name",
    "distance_bin",
    "season",
]
CATEGORICAL = HCIB27[19:]
PROSPECTIVE_START = "2026-09-23"
KNOWN_INADMISSIBLE_INPUTS = {
    DATA_SHA: "CONFIRMED_LABEL_DEPENDENT_FIELD_UNIVERSE",
}
CONTEXT_SPECS = {
    "ctx_horse_win_mean_gap": ("horse_win_rate", "mean"),
    "ctx_horse_place5_top3_gap": ("horse_place_rate_5", "top3"),
    "ctx_horse_finish5_mean_gap": ("horse_avg_finish_5", "mean"),
    "ctx_distance_win_mean_gap": ("horse_distance_win_rate", "mean"),
    "ctx_surface_win_max_gap": ("horse_surface_win_rate", "max"),
    "ctx_horse_recent_win_mean_gap": ("horse_win_rate_5", "mean"),
    "ctx_venue_win_mean_gap": ("horse_venue_win_rate", "mean"),
    "ctx_horse_win_field_std": ("horse_win_rate", "std"),
}
FOLDS = [
    ("2017-01-01", "2019-01-01"),
    ("2019-01-01", "2021-01-01"),
    ("2021-01-01", "2023-01-01"),
    ("2023-01-01", "2025-01-01"),
    ("2025-01-01", "2026-08-22"),
]
GATE = {
    "A": {"top1_absolute_gain": 0.005, "nll_relative_worsening_max": 0.002},
    "B": {"top1_absolute_gain": 0.003, "nll_relative_improvement_min": 0.005},
    "brier_relative_worsening_max": 0.005,
    "nonworse_top1_folds_min": 3,
    "single_fold_top1_drop_max": 0.02,
    "single_fold_nll_relative_worsening_max": 0.02,
    "largest_positive_fold_share_max": 0.75,
    "aggregation": "both race-weighted pooled and equal-fold macro must pass A or B",
    "direct_champion_confirmation": "required before KEEP/package; pre-2026-09-23 only",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


def record(path):
    p = Path(path)
    st = p.stat()
    return dict(path=str(p), size=st.st_size, mtime_ns=st.st_mtime_ns, sha256=sha(p))


def save(path, value):
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(tmp, p)


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def validate_input_admissibility(digest):
    require(
        digest not in KNOWN_INADMISSIBLE_INPUTS,
        KNOWN_INADMISSIBLE_INPUTS.get(digest, "INADMISSIBLE_INPUT"),
    )


def context_features(frame):
    """Race-local transforms of available predictors; never consume labels."""
    out = pd.DataFrame(index=frame.index)
    for name, (source, operation) in CONTEXT_SPECS.items():
        require(name not in frame.columns, f"Existing relative feature: {name}")
        x = pd.to_numeric(frame[source], errors="coerce")
        group = x.groupby(frame.race_id, sort=False)
        if operation == "top3":
            selected = x.where(group.rank(ascending=False, method="first") <= 3)
            ref = selected.groupby(frame.race_id, sort=False).transform("mean")
        elif operation == "std":
            ref = group.transform("std", ddof=0)
        else:
            ref = group.transform(operation)
        out[name] = (ref if operation == "std" else x - ref).astype("float32")
    return out


def partition(frame, start, end):
    date = pd.to_datetime(frame.race_date).dt.normalize()
    history = pd.Index(date[date < pd.Timestamp(start)].unique()).sort_values()
    require(len(history) > 730, "Insufficient chronological training history")
    calibration_start = history[-180]
    meta_start = history[-90]
    masks = {
        "train": date < calibration_start,
        "calibration": (date >= calibration_start) & (date < meta_start),
        "meta": (date >= meta_start) & (date < pd.Timestamp(start)),
        "validation": (date >= pd.Timestamp(start)) & (date < pd.Timestamp(end)),
    }
    ranges = {}
    for key, mask in masks.items():
        dates = date[mask]
        require(len(dates) > 0, f"Empty partition: {key}")
        ranges[key] = dict(
            date_min=str(dates.min().date()),
            date_max=str(dates.max().date()),
            rows=int(mask.sum()),
            races=int(frame.loc[mask, "race_id"].nunique()),
        )
    pairs = list(masks)
    for i, key in enumerate(pairs):
        for other in pairs[i + 1 :]:
            require(not (masks[key] & masks[other]).any(), "Overlapping partition")
    require(
        ranges["train"]["date_max"]
        < ranges["calibration"]["date_min"]
        <= ranges["calibration"]["date_max"]
        < ranges["meta"]["date_min"]
        <= ranges["meta"]["date_max"]
        < ranges["validation"]["date_min"],
        "Date leakage",
    )
    return masks, ranges


def race_metrics(frame, probability):
    p = np.asarray(probability, dtype=float)
    require(len(p) == len(frame) and np.isfinite(p).all(), "Invalid prediction vector")
    require(((p >= 0) & (p <= 1)).all(), "Probability outside [0,1]")
    require(
        not frame.duplicated(["race_id", "umaban"]).any(),
        "Duplicate prediction identity",
    )
    rows = []
    for rid, positions in frame.groupby("race_id", sort=False).indices.items():
        block = frame.iloc[positions]
        values = p[positions]
        require(
            np.isclose(values.sum(), 1.0, atol=1e-9), "WIN distribution not normalized"
        )
        finish = block.finish_position.to_numpy(dtype=float)
        require(
            np.sum(finish == 1) == 1 and all(np.sum(finish == x) == 1 for x in (2, 3)),
            f"Ambiguous outcome: {rid}",
        )
        order = np.lexsort((block.umaban.to_numpy(), -values))
        target = (finish == 1).astype(float)
        hits = int(np.sum(finish[order[:3]] <= 3))
        rows.append(
            dict(
                race_id=rid,
                top1=float(finish[order[0]] == 1),
                nll=float(-np.log(max(values[finish == 1][0], np.finfo(float).tiny))),
                brier=float(np.square(values - target).sum()),
                top3_all=float(hits == 3),
                top3_mean_coverage=hits / 3,
            )
        )
    result = pd.DataFrame(rows)
    metrics = {
        k: float(result[k].mean())
        for k in ("top1", "nll", "brier", "top3_all", "top3_mean_coverage")
    }
    metrics["races"] = len(result)
    return metrics


def improvement_rule(baseline, candidate):
    delta = candidate["top1"] - baseline["top1"]
    relative_nll = candidate["nll"] / baseline["nll"] - 1
    return (
        delta >= GATE["A"]["top1_absolute_gain"] - 1e-12 and relative_nll <= 0.002
    ) or (delta >= GATE["B"]["top1_absolute_gain"] - 1e-12 and relative_nll <= -0.005)


def adjudicate(fold_metrics):
    require(len(fold_metrics) == len(FOLDS), "All chronological folds required")
    combined, macro = {}, {}
    keys = ("top1", "nll", "brier", "top3_all", "top3_mean_coverage")
    for arm in ("baseline", "candidate"):
        weights = np.array([f[arm]["races"] for f in fold_metrics])
        combined[arm] = {
            key: float(np.average([f[arm][key] for f in fold_metrics], weights=weights))
            for key in keys
        }
        macro[arm] = {
            key: float(np.mean([f[arm][key] for f in fold_metrics])) for key in keys
        }
        combined[arm]["races"] = int(weights.sum())
    deltas = np.array(
        [f["candidate"]["top1"] - f["baseline"]["top1"] for f in fold_metrics]
    )
    gains = np.maximum(deltas, 0)
    gates = dict(
        pooled_improvement=improvement_rule(
            combined["baseline"], combined["candidate"]
        ),
        macro_improvement=improvement_rule(macro["baseline"], macro["candidate"]),
        brier_nonworse=combined["candidate"]["brier"]
        <= combined["baseline"]["brier"] * 1.005,
        majority_nonworse=int(np.sum(deltas >= -1e-12)) >= 3,
        no_top1_collapse=bool((deltas >= -0.02).all()),
        no_nll_collapse=all(
            f["candidate"]["nll"] <= f["baseline"]["nll"] * 1.02 for f in fold_metrics
        ),
        not_single_fold_only=bool(
            gains.sum() > 0 and gains.max() / gains.sum() <= 0.75
        ),
    )
    return dict(
        pooled=combined,
        equal_fold=macro,
        gates=gates,
        historical_decision="KEEP_PENDING_DIRECT_CHAMPION_COMPARISON"
        if all(gates.values())
        else "DROP",
    )


def prepare(root, out, hypothesis="context"):
    require(hypothesis in {"context", "ranking"}, "Unknown hypothesis")
    require(not out.exists(), "Experiment already exists; never overwrite")
    pointer = root / "models/active_bundle.json"
    require(sha(pointer) == CHAMPION_SHA, "Champion identity changed")
    bundle = read(pointer)
    standard = bundle["manifests"]["standard"]
    manifest_path = root / standard["path"]
    require(sha(manifest_path) == standard["sha256"], "Champion manifest hash changed")
    manifest = read(manifest_path)
    order = read(manifest_path.parent / manifest["order_model"]["path"])
    require(
        order["best_candidate"]["winner_rank_weight"] == 0,
        "Order stage changes WIN; unsupported",
    )
    historical = root / HISTORICAL_REL
    feature = historical / "jra_hcib27_large_historical_features_frozen.parquet"
    data = historical / "jra_hcib27_large_historical_dataset.parquet"
    freeze = read(historical / "feature_freeze.json")
    require(freeze["feature_order"] == HCIB27, "PIT common feature schema mismatch")
    require(
        sha(feature) == FEATURE_SHA and sha(data) == LABEL_SHA,
        "Frozen historical data mismatch",
    )
    snapshot = read(historical / "upstream_binding.json")["source_snapshot"]
    st = Path(snapshot["path"]).stat()
    require(
        st.st_size == snapshot["size"] and st.st_mtime_ns == snapshot["mtime_ns"],
        "Snapshot stat drift",
    )
    require(
        not set(CONTEXT_SPECS).intersection(manifest["feature_columns"]),
        "Duplicate context schema",
    )
    package = root / "models/challengers/champion_win_temperature_v1"
    originals = read(package / "evidence_policy.json")["frozen_original_files"]
    for name, digest in originals.items():
        require(sha(package / name) == digest, "Track A frozen file drift")
    prior = root / "research/active/phase10_c2_vs_current_champion/experiment.json"
    old = read(prior)
    anchor_runs = old["cohort"]["selected_runs"]
    require(
        len(anchor_runs) == 261
        and all(x["race_date"] < PROSPECTIVE_START for x in anchor_runs),
        "Anchor cohort unavailable",
    )
    state = dict(
        experiment_id=out.name,
        hypothesis_id=hypothesis,
        level=1,
        created_at=timestamp(),
        status="PREPARED",
        hypothesis=(
            "Eight race-relative predictors improve WIN ranking on the approved common PIT27 inputs"
            if hypothesis == "context"
            else "Race-wise WIN LambdaRank improves Top1 without degrading WIN probability quality"
        ),
        primary_change=(
            "common HCIB27 baseline + eight context predictors; identical family/calibration/stacker"
            if hypothesis == "context"
            else "LGBM binary objective -> WIN relevance LambdaRank; same inputs, hyperparameters, Platt and stacker"
        ),
        baseline="Champion-compatible chronological refit on common HCIB27; actual Champion compared separately",
        champion=record(pointer),
        manifest=record(manifest_path),
        historical_data=record(data),
        feature_source=record(feature),
        source_snapshot=snapshot,
        source=record(Path(__file__)),
        frozen_features=HCIB27,
        implementation_sources={
            name: record(root / "raceai_system" / name)
            for name in (
                "train.py",
                "stacking.py",
                "strict_pit_oof.py",
                "modeling.py",
                "order_models.py",
            )
        },
        input_contract_approval="Human approved existing PIT-safe common inputs, retaining saved Champion comparison",
        evidence_class="RETROSPECTIVE_COMPLETE_LISTED_FIELD_PIT_HISTORY",
        limitation="No claim of historical T6 card capture certification or prospective Production readiness",
        cohort_contract="All listed result identity rows, without reading finish values; exclude entire races unless frozen feature identities exactly equal the full list",
        feature_label_order="frozen HCIB27 -> complete listed identity check -> relative transforms -> feature binding -> labels",
        added_features=CONTEXT_SPECS if hypothesis == "context" else {},
        gate=GATE,
        fold_boundaries=FOLDS,
        ranking_contract=None
        if hypothesis == "context"
        else dict(
            objective="lambdarank",
            relevance="WIN=1, others=0",
            label_gain=[0, 1],
            score_to_probability="existing order_models race softmax, fixed T=1; then unchanged Platt and stack",
            group="complete race; stable race_id/umaban sorting",
            early_stopping=False,
            tuning=False,
        ),
        chronological_partitions="expanding base fit -> 90-date Platt -> 90-date histgb stack -> validation",
        min_segment_train_rows=20000,
        seed=42,
        threads=2,
        device="cpu",
        early_stopping_tuning=False,
        eligibility="full listed fields only; unique complete top3 labels; no participant-level result filtering",
        historical_date_limit="2026-08-21",
        prospective_start=PROSPECTIVE_START,
        prospective_rows_used=0,
        same_day_history="frozen HCIB27 history_max_date strictly before target race_date",
        track_a_originals=originals,
        track_a_status_at_start=read(package / "evidence_status.json"),
        direct_champion_anchor=dict(
            source=record(prior),
            races=261,
            runs=anchor_runs,
            role="Required separate confirmation versus actual frozen Champion after historical gate; never sole selection",
        ),
        production_changes=0,
        forward_changes=0,
        shadow_changes=0,
        active_bundle_changes=0,
        dataset_copy=False,
        bootstrap=0,
        folds=[],
        progress={},
    )
    if hypothesis == "ranking":
        prior_out = root / "research/active" / EXPERIMENT
        previous = read(prior_out / "experiment.json")
        require(
            previous["status"] == "HISTORICAL_COMPLETE"
            and previous["frozen_features"] == HCIB27,
            "Common baseline not complete",
        )
        require(
            previous["fold_boundaries"] == [list(x) for x in FOLDS]
            and previous["historical_data"]["sha256"] == LABEL_SHA,
            "Common baseline contract drift",
        )
        for name, binding in previous["implementation_sources"].items():
            require(
                sha(binding["path"]) == binding["sha256"],
                "Common baseline implementation drift",
            )
        state["baseline_oof"] = record(prior_out / "historical_oof.parquet")
        state["baseline_experiment"] = record(prior_out / "experiment.json")
    frame, state["data_quality"] = load_data(state, common_manifest(manifest))
    state["fold_partitions"] = [partition(frame, a, b)[1] for a, b in FOLDS]
    anchor = frame.loc[frame.race_id.isin([x["race_id"] for x in anchor_runs])]
    saved_champion(root, anchor, anchor_runs)
    state["direct_champion_anchor"]["identity_and_prestart_commitment_verified"] = True
    out.mkdir(parents=True)
    save(out / "experiment.json", state)
    (out / "decision.md").write_text(
        "# Race Context Relative Features\n\nRUNNING: no performance decision.\n",
        encoding="utf-8",
    )
    return state


def complete_field_features(feature, listed, include_context=True):
    """Retain whole races only when every listed identity is in the feature freeze."""
    feature = feature.copy()
    require(
        not {"finish_position", "row_num", "is_win", "win_label"}.intersection(
            feature.columns
        ),
        "Labels entered feature-only input",
    )
    listed = listed.loc[
        listed.race_id.astype(str).isin(feature.race_id.astype(str)), KEYS
    ].copy()
    bad = set()
    for frame in (feature, listed):
        for key in KEYS:
            frame[key] = frame[key].fillna("").astype(str)
        frame["umaban"] = pd.to_numeric(frame.umaban, errors="coerce")
        invalid = frame.umaban.isna() | frame.horse_id.eq("")
        if frame is feature:
            require(not invalid.any(), "Invalid feature participant identity")
        bad.update(frame.loc[invalid, "race_id"])
        frame["umaban"] = frame.umaban.fillna(-1).astype(int)
    require(
        not feature.duplicated(["race_id", "umaban"]).any(),
        "Duplicate feature participant",
    )
    require(
        not feature.duplicated(["race_id", "horse_id"]).any(), "Duplicate feature horse"
    )
    duplicate = listed.duplicated(
        ["race_id", "umaban"], keep=False
    ) | listed.duplicated(["race_id", "horse_id"], keep=False)
    bad.update(listed.loc[duplicate, "race_id"])
    all_keys = feature[KEYS].merge(
        listed.drop_duplicates(), on=KEYS, how="outer", indicator=True
    )
    bad.update(all_keys.loc[all_keys._merge.ne("both"), "race_id"])
    field = feature.loc[~feature.race_id.isin(bad)].reset_index(drop=True)
    require(len(field) > 0, "No complete listed fields")
    require(field.groupby("race_id").size().ge(8).all(), "Field size contract mismatch")
    require(field.groupby("race_id").race_date.nunique().eq(1).all(), "Multi-date race")
    date = pd.to_datetime(field.race_date).dt.normalize()
    history = pd.to_datetime(field.history_max_date, format="%Y-%m-%d", errors="coerce")
    require(
        date.max() < pd.Timestamp(PROSPECTIVE_START), "Prospective data is forbidden"
    )
    require((history.isna() | history.lt(date)).all(), "Same-day/future history")
    require(
        not (field.history_max_date.fillna("").ne("") & history.isna()).any(),
        "Invalid history lineage",
    )
    field["race_date"] = date
    # Context is computed over the full listed field, before labels are accessible.
    return (
        pd.concat([field, context_features(field)], axis=1)
        if include_context
        else field
    )


def common_manifest(manifest):
    return {
        **manifest,
        "feature_columns": HCIB27,
        "numeric_columns": [x for x in HCIB27 if x not in CATEGORICAL],
        "categorical_columns": CATEGORICAL,
    }


def load_data(state, manifest):
    for key in ("historical_data", "feature_source"):
        binding = state[key]
        require(sha(binding["path"]) == binding["sha256"], "Historical data drift")
    snapshot = state["source_snapshot"]
    st = Path(snapshot["path"]).stat()
    require(
        st.st_size == snapshot["size"] and st.st_mtime_ns == snapshot["mtime_ns"],
        "Snapshot stat drift",
    )
    feature = pd.read_parquet(state["feature_source"]["path"])
    with sqlite3.connect(
        Path(snapshot["path"]).as_uri() + "?mode=ro&immutable=1", uri=True
    ) as conn:
        conn.execute("PRAGMA query_only=ON")
        # Deliberately do not query row_num or any target/outcome field here.
        listed = pd.read_sql_query(
            "SELECT race_id,umaban,horse_id FROM race_results WHERE length(race_id)=12 AND substr(race_id,5,2) BETWEEN '01' AND '10'",
            conn,
        )
    frame = complete_field_features(
        feature,
        listed,
        include_context=bool(state.get("added_features", CONTEXT_SPECS)),
    )
    feature_digest = (
        hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).values.tobytes())
        .hexdigest()
        .upper()
    )
    labels = pd.read_parquet(
        state["historical_data"]["path"], columns=KEYS + ["finish_position"]
    )
    labels["umaban"] = pd.to_numeric(labels.umaban, errors="raise").astype(int)
    for key in ("race_id", "horse_id"):
        labels[key] = labels[key].astype(str)
    frame = frame.merge(labels, on=KEYS, how="left", validate="one_to_one")
    require(frame.finish_position.notna().all(), "Missing labels after feature freeze")
    counts = frame.groupby("race_id").finish_position.agg(list)
    require(
        counts.map(lambda x: all(x.count(k) == 1 for k in (1, 2, 3))).all(),
        "Ambiguous top3 labels",
    )
    frame["is_win"] = frame.finish_position.eq(1).astype("int8")
    frame["__eligible"] = True
    for c in CATEGORICAL:
        frame[c] = frame[c].fillna("").astype(str)
    for c in [x for x in HCIB27 if x not in CATEGORICAL]:
        frame[c] = pd.to_numeric(frame[c], errors="raise").astype("float32")
    return frame, dict(
        rows=len(frame),
        races=int(frame.race_id.nunique()),
        frozen_source_races=int(feature.race_id.nunique()),
        full_listed_identity_match=True,
        relative_features_before_labels=True,
        features_before_label_binding=feature_digest,
        same_day_history_violations=0,
        date_min=str(frame.race_date.min().date()),
        date_max=str(frame.race_date.max().date()),
    )


def fit_base(model, frame, features, ranking):
    if ranking:
        ordered = frame.sort_values(["race_id", "umaban"], kind="stable")
        groups = ordered.groupby("race_id", sort=False).size().to_numpy()
        require(groups.sum() == len(ordered), "Invalid ranking groups")
        require(
            ordered.groupby("race_id").is_win.sum().eq(1).all(),
            "Incomplete WIN ranking query",
        )
        model.fit(ordered[features], ordered.is_win.astype(int), model__group=groups)
    else:
        model.fit(frame[features], frame.is_win.astype(int))


def base_probability(model, frame, features, ranking):
    if ranking:
        return _softmax_by_race(frame, model.predict(frame[features]), temperature=1.0)
    return model.predict_proba(frame[features])[:, 1]


def fit_arm(frame, masks, manifest, extra, progress, ranking=False):
    features = list(manifest["feature_columns"]) + extra
    numeric = list(manifest["numeric_columns"]) + extra
    categorical = list(manifest["categorical_columns"])
    keys = manifest["stacking"]["targets"]["win"]["feature_keys"]
    meta = pd.DataFrame(np.nan, index=frame.index[masks["meta"]], columns=keys)
    pred = pd.DataFrame(np.nan, index=frame.index[masks["validation"]], columns=keys)
    specs = [s for s in manifest["models"] if s["target"] == "win"]
    records = []
    for i, spec in enumerate(specs):
        segment = _segment_mask(frame, spec["segment_type"], spec["segment_value"])
        local = {k: v & segment for k, v in masks.items()}
        key = spec["stack_feature"]
        if not local["validation"].any() and not local["meta"].any():
            records.append(dict(key=key, status="not_applicable"))
            continue
        if (
            local["train"].sum() < 20000
            or frame.loc[local["train"], "is_win"].nunique() < 2
        ):
            records.append(dict(key=key, status="insufficient_history"))
            continue
        progress(dict(model=i + 1, total=len(specs), key=key, phase="base_fit"))
        model = _pipeline(spec["algorithm"], numeric, categorical, 42, device="cpu")
        rank_this = ranking and spec["algorithm"] == "lgbm"
        if rank_this:
            parameters = model.named_steps["model"].get_params()
            parameters.update(objective="lambdarank", metric="ndcg", label_gain=[0, 1])
            model.set_params(model=LGBMRanker(**parameters))
        if spec["algorithm"] == "lgbm":
            model.set_params(model__n_jobs=2)
        with threadpool_limits(limits=2):
            fit_base(model, frame.loc[local["train"]], features, rank_this)
            cal_raw = (
                base_probability(
                    model, frame.loc[local["calibration"]], features, rank_this
                )
                if local["calibration"].any()
                else np.empty(0)
            )
            cal = fit_platt(cal_raw, frame.loc[local["calibration"], "is_win"])
            for target, mask in ((meta, local["meta"]), (pred, local["validation"])):
                if mask.any():
                    raw = base_probability(model, frame.loc[mask], features, rank_this)
                    target.loc[frame.index[mask], key] = _apply_calibration(raw, cal)
        records.append(
            dict(
                key=key,
                status="fitted",
                algorithm=spec["algorithm"],
                objective="lambdarank" if rank_this else "binary",
                train_rows=int(local["train"].sum()),
                calibration_rows=int(local["calibration"].sum()),
                meta_rows=int(local["meta"].sum()),
                validation_rows=int(local["validation"].sum()),
                calibration=cal,
            )
        )
        del model
        gc.collect()
    require(
        meta[keys[:2]].notna().all().all() and pred[keys[:2]].notna().all().all(),
        "Missing global prediction",
    )
    progress(dict(phase="stack_fit", model=len(specs), total=len(specs)))
    stack = stack_pipeline(manifest["stacking"]["targets"]["win"]["algorithm"], 42)
    with threadpool_limits(limits=2):
        stack.fit(meta[keys], frame.loc[masks["meta"], "is_win"].astype(int))
        raw = stack.predict_proba(pred[keys])[:, 1]
    raw = np.clip(raw, 1e-6, 1 - 1e-6)
    sums = (
        pd.Series(raw, index=pred.index)
        .groupby(frame.loc[pred.index, "race_id"])
        .transform("sum")
    )
    probability = raw / sums.to_numpy()
    require(np.isfinite(probability).all(), "Nonfinite prediction")
    return probability, records


def saved_champion(root, validation, selected):
    """Read only the preregistered committed forecasts; do not inspect outcomes."""
    ids = [x["race_id"] for x in selected]
    require(len(ids) == len(set(ids)) == 261, "Fixed Champion cohort changed")
    require(
        set(validation.race_id) == set(ids), "Missing fixed Champion comparison race"
    )
    for entry in selected:
        require(
            int(validation.race_id.eq(entry["race_id"]).sum()) == entry["runners"],
            "Anchor field size drift",
        )
    placeholder = ",".join("?" for _ in ids)
    with sqlite3.connect(
        (root / "data/race_database.db").as_uri() + "?mode=ro", uri=True, timeout=30
    ) as conn:
        conn.execute("PRAGMA query_only=ON")
        conn.execute("BEGIN")
        saved = pd.read_sql_query(
            "SELECT run_id,race_id,umaban,horse_id,predicted_at,prob_win,model_manifest,model_run_tag FROM race_predictions "
            f"WHERE run_type='pre' AND race_id IN ({placeholder})",
            conn,
            params=ids,
        )
    saved = saved.merge(
        pd.DataFrame(selected)[["race_id", "run_id"]],
        on=["race_id", "run_id"],
        validate="many_to_one",
    )
    saved["umaban"] = pd.to_numeric(saved.umaban, errors="raise").astype(int)
    saved["horse_id"] = saved.horse_id.astype(str)
    require(not saved.duplicated(KEYS).any(), "Duplicate frozen Champion prediction")
    aligned = validation[KEYS].merge(
        saved, on=KEYS, how="left", validate="one_to_one", indicator=True
    )
    require(
        aligned._merge.eq("both").all() and len(aligned) == len(saved),
        "Champion runner alignment failed",
    )
    standard = read(root / "models/active_bundle.json")["manifests"]["standard"]
    expected_manifest = (
        str((root / standard["path"]).resolve()).replace("\\", "/").lower()
    )
    require(
        aligned.model_manifest.map(lambda x: str(x).replace("\\", "/").lower())
        .eq(expected_manifest)
        .all(),
        "Champion manifest identity drift",
    )
    require(
        aligned.model_run_tag.eq(standard["run_tag"]).all(), "Champion model tag drift"
    )
    for entry in selected:
        times = pd.to_datetime(
            aligned.loc[aligned.race_id.eq(entry["race_id"]), "predicted_at"],
            format="mixed",
        )
        expected = pd.Timestamp(entry["prediction_at"])
        if times.dt.tz is None:
            times = times.dt.tz_localize("Asia/Tokyo")
        require(
            times.eq(expected).all()
            and (times < pd.Timestamp(entry["start_at"])).all(),
            "Champion prestart commitment drift",
        )
    digest = (
        hashlib.sha256(
            pd.util.hash_pandas_object(
                aligned[KEYS + ["run_id", "prob_win"]], index=False
            ).values.tobytes()
        )
        .hexdigest()
        .upper()
    )
    require(digest == ANCHOR_SHA, "Frozen Champion forecast values drifted")
    return aligned


def direct_champion_comparison(root, frame, manifest, state, progress):
    selected = state["direct_champion_anchor"]["runs"]
    ids = [x["race_id"] for x in selected]
    masks, ranges = partition(frame, "2026-08-22", PROSPECTIVE_START)
    masks["validation"] &= frame.race_id.isin(ids)
    validation = frame.loc[masks["validation"]].copy()
    aligned = saved_champion(root, validation, selected)
    probability, _ = fit_arm(
        frame,
        masks,
        manifest,
        list(state["added_features"]),
        progress,
        ranking=state["hypothesis_id"] == "ranking",
    )
    baseline = race_metrics(validation, aligned.prob_win.to_numpy())
    candidate = race_metrics(validation, probability)
    passed = (
        improvement_rule(baseline, candidate)
        and candidate["brier"] <= baseline["brier"] * 1.005
    )
    prediction_sha = (
        hashlib.sha256(
            pd.util.hash_pandas_object(
                aligned[KEYS + ["run_id", "prob_win"]], index=False
            ).values.tobytes()
        )
        .hexdigest()
        .upper()
    )
    return dict(
        baseline=baseline,
        candidate=candidate,
        gate_pass=bool(passed),
        ranges=ranges,
        saved_champion_prediction_sha256=prediction_sha,
        races=261,
        prospective_rows_used=0,
    )


def run(root, out):
    state = read(out / "experiment.json")
    require(
        state["status"] in {"PREPARED", "LOADING", "RUNNING"},
        "Terminal experiment cannot resume",
    )
    validate_input_admissibility(state["historical_data"]["sha256"])
    require(
        state["source"]["sha256"] == sha(Path(__file__)),
        "Research code changed; do not resume",
    )
    for binding in state["implementation_sources"].values():
        require(
            sha(binding["path"]) == binding["sha256"], "Training implementation changed"
        )
    if "baseline_oof" in state:
        require(
            sha(state["baseline_oof"]["path"]) == state["baseline_oof"]["sha256"],
            "Frozen baseline prediction drift",
        )
    require(sha(root / "models/active_bundle.json") == CHAMPION_SHA, "Champion changed")
    manifest = common_manifest(read(state["manifest"]["path"]))
    require(
        sha(state["manifest"]["path"]) == state["manifest"]["sha256"],
        "Champion manifest changed",
    )
    state.update(status="LOADING", worker_pid=os.getpid(), started_at=timestamp())
    save(out / "experiment.json", state)
    print(
        f"{timestamp()} Loading frozen historical source; no prospective inputs",
        flush=True,
    )
    frame, quality = load_data(state, manifest)
    state["data_quality"] = quality
    state["status"] = "RUNNING"
    save(out / "experiment.json", state)
    completed = {f["fold"] for f in state["folds"]}
    for fid, (start, end) in enumerate(FOLDS):
        if fid in completed:
            continue
        masks, ranges = partition(frame, start, end)
        # The current research branch is JRA; all historical circuits remain in base training.
        masks["validation"] &= frame.circuit.eq("JRA") & frame["__eligible"]
        require(masks["validation"].any(), "No eligible JRA validation races")
        validation = frame.loc[
            masks["validation"],
            ["race_id", "race_date", "umaban", "horse_id", "finish_position"],
        ].copy()
        fold = dict(
            fold=fid,
            ranges=ranges,
            evaluated_races=int(validation.race_id.nunique()),
            arms={},
        )
        output = validation.drop(columns="finish_position").copy()
        output["fold_id"] = fid
        for arm, extra in (
            ("baseline", []),
            ("candidate", list(state["added_features"])),
        ):

            def progress(value):
                state["progress"] = dict(
                    fold=fid, arm=arm, updated_at=timestamp(), **value
                )
                save(out / "experiment.json", state)
                print(f"{timestamp()} fold={fid + 1}/5 arm={arm} {value}", flush=True)

            if arm == "baseline" and "baseline_oof" in state:
                prior = pd.read_parquet(state["baseline_oof"]["path"])
                selected = prior.loc[prior.fold_id.eq(fid), KEYS + ["baseline"]]
                matched = validation[KEYS].merge(
                    selected, on=KEYS, how="left", validate="one_to_one"
                )
                require(
                    len(matched) == len(selected) and matched.baseline.notna().all(),
                    "Frozen baseline alignment failed",
                )
                probability, records = (
                    matched.baseline.to_numpy(),
                    [{"status": "FROZEN_COMMON_BASELINE_REUSED"}],
                )
            else:
                probability, records = fit_arm(
                    frame,
                    masks,
                    manifest,
                    extra,
                    progress,
                    ranking=arm == "candidate" and state["hypothesis_id"] == "ranking",
                )
            fold[arm] = race_metrics(validation, probability)
            fold["arms"][arm] = records
            output[arm] = probability
        path = out / "historical_oof.parquet"
        existing = pd.read_parquet(path) if path.exists() else output.iloc[:0]
        require(not existing.race_id.isin(output.race_id).any(), "OOF race overlap")
        pd.concat([existing, output], ignore_index=True).to_parquet(
            path.with_suffix(".tmp"), index=False
        )
        os.replace(path.with_suffix(".tmp"), path)
        state["folds"].append(fold)
        save(out / "experiment.json", state)
        save(
            out / "metrics.json",
            dict(
                folds=[
                    {k: v for k, v in f.items() if k != "arms"} for f in state["folds"]
                ]
            ),
        )
        print(
            f"{timestamp()} fold={fid + 1}/5 COMPLETE {fold['baseline']} vs {fold['candidate']}",
            flush=True,
        )
        require(
            sha(root / "models/active_bundle.json") == CHAMPION_SHA,
            "Champion changed during research",
        )
    result = adjudicate(state["folds"])
    if result["historical_decision"] == "KEEP_PENDING_DIRECT_CHAMPION_COMPARISON":

        def anchor_progress(value):
            state["progress"] = dict(
                phase="direct_champion",
                updated_at=timestamp(),
                **{k: v for k, v in value.items() if k != "phase"},
            )
            save(out / "experiment.json", state)

        result["direct_champion"] = direct_champion_comparison(
            root, frame, manifest, state, anchor_progress
        )
        result["decision"] = (
            "KEEP" if result["direct_champion"]["gate_pass"] else "DROP"
        )
    else:
        result["direct_champion"] = {
            "status": "NOT_RUN_HISTORICAL_GATE_FAILED",
            "no_champion_improvement_claim": True,
        }
        result["decision"] = "DROP"
    result["prediction_binding"] = record(out / "historical_oof.parquet")
    result["folds"] = [
        {k: v for k, v in f.items() if k != "arms"} for f in state["folds"]
    ]
    save(out / "metrics.json", result)
    state["status"] = "HISTORICAL_COMPLETE"
    state["decision"] = result["decision"]
    state["completed_at"] = timestamp()
    save(out / "experiment.json", state)
    (out / "decision.md").write_text(
        "# "
        + state["experiment_id"]
        + "\n\n"
        + result["decision"]
        + "\n\nFive expanding chronological folds on approved common HCIB27 inputs. Baseline is a Champion-compatible refit, not an in-sample frozen Champion replay."
        + "\nDirect frozen Champion confirmation is required before KEEP/packaging. Production/Forward/Shadow unchanged.\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument(
        "--hypothesis", choices=["context", "ranking"], default="context"
    )
    args = parser.parse_args()
    root = args.root.resolve()
    out = (
        root
        / "research/active"
        / (EXPERIMENT if args.hypothesis == "context" else RANK_EXPERIMENT)
    )
    if args.prepare:
        prepare(root, out, args.hypothesis)
        print("PREPARED", out, flush=True)
        return
    try:
        run(root, out)
    except Exception as exc:
        if (out / "experiment.json").exists():
            state = read(out / "experiment.json")
            if state["status"] in {"PREPARED", "LOADING", "RUNNING"}:
                state.update(
                    status="BLOCKED",
                    error=dict(
                        type=type(exc).__name__, message=str(exc), at=timestamp()
                    ),
                )
                save(out / "experiment.json", state)
        raise


if __name__ == "__main__":
    main()
