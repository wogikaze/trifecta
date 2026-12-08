"""One historical course-normalized clock hypothesis, separate from Production."""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import os
import sqlite3
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from raceai_system import champion_exploration as e
from raceai_system import champion_search as s
from raceai_system import champion_transfer as t
from raceai_system.champion_historical import CUTOFF, PriorIndex

EXPERIMENT = "champion_course_clock_pit91_v1"
FEATURES = ["course_clock_score_last", "course_clock_score_mean5"]
CONTEXT = ["venue_code", "track_type", "distance"]
MIN_PAR_RACES = 20
REFERENCE = "research/active/champion_recent_form_chrono_pit91_v2/experiment.json"
PREVIOUS = "research/active/champion_opponent_strength_pit91_v1/experiment.json"


def digest(frame):
    return (
        hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).values.tobytes())
        .hexdigest()
        .upper()
    )


def clock_features(target, history):
    target = target[e.KEYS + ["race_date"]].copy().reset_index(drop=True)
    history = history[
        e.KEYS + ["race_date", "finish_position", "time"] + CONTEXT
    ].copy()
    for frame, name in ((target, "target"), (history, "history")):
        e.require(not frame.duplicated(e.KEYS).any(), "Duplicate " + name + " identity")
        e.require(
            not frame.duplicated(["race_id", "horse_id"]).any(),
            "Duplicate horse within race",
        )
        frame["race_date"] = pd.to_datetime(
            frame.race_date, errors="coerce"
        ).dt.normalize()
        e.require(
            frame.race_date.notna().all() and frame.race_date.lt(CUTOFF).all(),
            "Invalid or post-cutoff date",
        )
        e.require(
            frame.horse_id.notna().all() and frame.horse_id.astype(str).ne("").all(),
            "Missing horse identity",
        )
        e.require(
            frame.groupby("race_id").race_date.nunique().eq(1).all(), "Multi-date race"
        )
        numbers = pd.to_numeric(frame.umaban, errors="coerce")
        e.require(
            numbers.between(1, 99).all() and numbers.mod(1).eq(0).all(),
            "Invalid participant number",
        )
        frame["umaban"] = numbers.astype(int)
        frame["horse_id"] = frame.horse_id.astype(str)
        e.require(
            not frame.duplicated(e.KEYS).any(),
            "Duplicate normalized " + name + " identity",
        )
        e.require(
            not frame.duplicated(["race_id", "horse_id"]).any(),
            "Duplicate normalized horse within race",
        )
    history = history.sort_values(
        ["race_date", "race_id", "umaban"], kind="stable"
    ).reset_index(drop=True)
    parts = (
        history.time.fillna("").astype(str).str.extract(r"^(?:(\d+):)?(\d+(?:\.\d+)?)$")
    )
    seconds = pd.to_numeric(parts[0], errors="coerce").fillna(0) * 60 + pd.to_numeric(
        parts[1], errors="coerce"
    )
    distance = pd.to_numeric(history.distance, errors="coerce")
    valid = seconds.between(30, 600) & distance.between(500, 6000)
    valid &= parts[0].isna() | pd.to_numeric(parts[1], errors="coerce").lt(60)
    valid &= history.venue_code.fillna("").astype(str).ne(
        ""
    ) & history.track_type.fillna("").astype(str).ne("")
    context_consistent = (
        history.groupby("race_id")[CONTEXT].nunique(dropna=False).eq(1).all(axis=1)
    )
    valid &= history.race_id.map(context_consistent)
    whole = valid.groupby(history.race_id).transform("all")
    skipped = int(history.loc[~whole, "race_id"].nunique())
    history = history.loc[whole].copy()
    complete_races = int(history.race_id.nunique())
    history["clock_per100"] = (seconds * 100.0 / distance).loc[history.index]
    winners = history.loc[history.finish_position.eq(1)].copy()
    e.require(
        not winners.race_id.duplicated().any()
        and set(winners.race_id) == set(history.race_id),
        "Ambiguous past winner",
    )
    if len(winners):
        par = PriorIndex(winners, winners, CONTEXT)
        winners["par_mean"] = par.aggregate("clock_per100")
        winners["par_sd"] = par.aggregate("clock_per100", operation="std")
        winners["par_count"] = par.count
        winners.loc[
            (winners.par_count < MIN_PAR_RACES) | winners.par_sd.le(1e-6),
            ["par_mean", "par_sd"],
        ] = np.nan
        history = history.merge(
            winners[["race_id", "par_mean", "par_sd"]],
            on="race_id",
            how="left",
            validate="many_to_one",
        )
        history["clock_score"] = (
            history.par_mean - history.clock_per100
        ) / history.par_sd
        history = history.loc[history.clock_score.notna()].copy()
    else:
        history["clock_score"] = pd.Series(dtype=float)
    e.require(
        not np.isinf(history.clock_score.to_numpy(float)).any(),
        "Infinite course clock score",
    )
    lookup = PriorIndex(history, target, ["horse_id"])
    result = target.copy()
    result[FEATURES[0]] = lookup.take("clock_score")
    result[FEATURES[1]] = lookup.aggregate("clock_score", window=5)
    asof = np.full(len(target), np.datetime64("NaT"), dtype="datetime64[ns]")
    asof[lookup.valid] = lookup.history.race_date.to_numpy()[lookup.pos[lookup.valid]]
    result["clock_history_max_date"] = asof
    e.require(
        (
            result.loc[lookup.valid, "clock_history_max_date"]
            < result.loc[lookup.valid, "race_date"]
        ).all(),
        "Same-day/future clock history",
    )
    result.attrs["quality"] = dict(
        clock_complete_races=complete_races,
        skipped_clock_races=skipped,
        usable_scored_history_races=int(history.race_id.nunique()),
        feature_nonmissing_rate={
            key: float(result[key].notna().mean()) for key in FEATURES
        },
        par_minimum_prior_races=MIN_PAR_RACES,
        same_day_violations=0,
        future_violations=0,
    )
    return result


def read_clocks(frame, binding, progress):
    snapshot = Path(binding["path"])
    stat = snapshot.stat()
    e.require(
        stat.st_size == binding["size"] and stat.st_mtime_ns == binding["mtime_ns"],
        "Frozen clock snapshot changed",
    )
    ids = sorted(frame.race_id.unique())
    pieces = []
    with sqlite3.connect(snapshot.as_uri() + "?mode=ro&immutable=1", uri=True) as conn:
        conn.execute("PRAGMA query_only=ON")
        for offset in range(0, len(ids), 5000):
            batch = ids[offset : offset + 5000]
            placeholders = ",".join("?" for _ in batch)
            pieces.append(
                pd.read_sql_query(
                    f"SELECT race_id,umaban,horse_id,time FROM race_results WHERE race_id IN ({placeholders})",
                    conn,
                    params=batch,
                )
            )
            progress(
                dict(
                    phase="historical_clock_read",
                    races_read=min(offset + len(batch), len(ids)),
                    total_races=len(ids),
                )
            )
    after = snapshot.stat()
    e.require(
        after.st_size == stat.st_size and after.st_mtime_ns == stat.st_mtime_ns,
        "Frozen clock snapshot changed during read",
    )
    raw = pd.concat(pieces, ignore_index=True)
    numbers = pd.to_numeric(raw.umaban, errors="coerce")
    e.require(
        numbers.between(1, 99).all() and numbers.mod(1).eq(0).all(),
        "Invalid clock source participant number",
    )
    raw["umaban"] = numbers.astype(int)
    for key in ("race_id", "horse_id"):
        raw[key] = raw[key].fillna("").astype(str)
    e.require(not raw.duplicated(e.KEYS).any(), "Duplicate clock source identity")
    matched = frame[e.KEYS].merge(
        raw, on=e.KEYS, how="outer", validate="one_to_one", indicator=True
    )
    bad = set(matched.loc[matched._merge.ne("both"), "race_id"])
    raw.loc[raw.race_id.isin(bad), "time"] = None
    history = frame[e.KEYS + ["race_date", "finish_position"] + CONTEXT].merge(
        raw, on=e.KEYS, how="left", validate="one_to_one"
    )
    history.loc[history.race_id.isin(bad), "time"] = None
    e.require(len(history) == len(frame), "Clock join changed the target universe")
    return history, dict(
        source_rows=len(raw),
        source_identity_mismatched_races=len(bad),
        joined_clock_sha256=digest(history),
        snapshot_size=stat.st_size,
        snapshot_mtime_ns=stat.st_mtime_ns,
    )


def prepare(root):
    out = root / "research/active" / EXPERIMENT
    e.require(not out.exists(), "Experiment exists; no automatic retry")
    ref, previous = e.read(root / REFERENCE), e.read(root / PREVIOUS)
    e.require(
        previous["status"] == "COMPLETE" and previous["decision"] == "DROP",
        "Finish the first renewed historical hypothesis",
    )
    e.require(
        ref["gate"] == t.GATE and ref["fold_boundaries"] == [list(x) for x in e.FOLDS],
        "Fold/gate drift",
    )
    for name, binding in ref["source_bindings"].items():
        if name not in ("champion_search.py", "champion_transfer.py"):
            e.require(
                e.sha(binding["path"]) == binding["sha256"],
                "Frozen reference implementation changed: " + name,
            )
    for key in ("feature_binding", "label_binding", "baseline_prediction"):
        e.require(e.sha(ref[key]["path"]) == ref[key]["sha256"], "Frozen data changed")
    manifest = copy.deepcopy(ref["fitted_manifest"])
    e.require(len(manifest["feature_columns"]) == 91, "Unexpected base input contract")
    forbidden = set(
        s.FEATURES
        + s.DISTANCE_FEATURES
        + s.CONTEXT_FEATURES
        + s.UNCERTAINTY_FEATURES
        + s.ACTOR_FEATURES
        + previous["added_features"]
    )
    e.require(
        not forbidden.intersection(manifest["feature_columns"]),
        "Rejected components combined",
    )
    names = [
        "champion_speed_context.py",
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
        authorization="User requested continuing historical-only improvements on 2026-10-24; second distinct one-shot hypothesis, no old search extension or parameter rescue",
        hypothesis="Previous race clocks normalized by strictly earlier course/distance winner clocks provide a comparable ability signal beyond raw prior time means",
        primary_change="Two prior-day course-normalized clock features only; no model, calibration, stack, weighting or gate changes",
        hypothesis_family="COURSE_NORMALIZED_PAST_CLOCK",
        family_attempt=1,
        renewed_search_attempt=2,
        maximum_renewed_trials=2,
        prior_validation_exposure=19,
        validation_role="EXPOSED_EXPLORATORY_NOT_UNTOUCHED",
        tuning=False,
        baseline="Frozen strict chronological 91-input Champion-compatible refit, NOT exact Production replay",
        baseline_prediction=ref["baseline_prediction"],
        feature_binding=ref["feature_binding"],
        label_binding=ref["label_binding"],
        history_snapshot=ref["history_snapshot"],
        fitted_manifest=manifest,
        added_features=FEATURES,
        clock_contract=dict(
            context=CONTEXT,
            reference="All strictly earlier-date winners within the same venue/surface/exact distance",
            minimum_races=MIN_PAR_RACES,
            score="(prior winner mean clock_per100 - past runner clock_per100) / prior winner std",
            target_features="last available score; mean of at most five prior scores",
            current_clock_used=False,
            same_day_course_reference=False,
            missing="Preserve missing support; no backfill from later context or results",
            whole_race="Missing/invalid clocks or source roster mismatch exclude the entire historical source race, never individual favorable rows",
            sanity_seconds=[30, 600],
            sanity_distance=[500, 6000],
            no_weather_or_going=True,
            no_unversioned_course_layout=True,
        ),
        gate=t.GATE,
        fold_boundaries=e.FOLDS,
        internal_validation_contract=ref["internal_validation_contract"],
        seed=42,
        threads=2,
        historical_cutoff_exclusive=CUTOFF,
        prospective_rows_used=0,
        saved261_role="DIAGNOSTIC_ONLY_NOT_USED",
        previous_hypothesis=e.record(root / PREVIOUS),
        temperature_evidence_used=False,
        source_bindings={
            name: e.record(root / "raceai_system" / name) for name in names
        },
        code_commit=subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip(),
        track_a_frozen=previous["track_a_frozen"],
        expected_validation_races=29200,
        expected_validation_rows=409028,
        dataset_copy=False,
        per_fold_model_dumps=False,
        production_changed=False,
        folds=[],
        limitations="Historical full-listed-field reconstruction assumption remains. No original 149-feature replay or untouched confirmation is claimed.",
        if_drop="Close this two-hypothesis historical continuation; do not tune thresholds, combine DROPs, or rescan the same exposed folds",
    )
    for key in ("feature_columns", "numeric_columns"):
        manifest[key] += FEATURES
    out.mkdir(parents=True)
    s.protected(root, state)
    e.save(out / "experiment.json", state)
    (out / "decision.md").write_text(
        "# Historical Course Clock\n\nRUNNING. Fixed historical-only conditions; no Production changes.\n",
        encoding="utf-8",
    )
    return state


def run(root):
    import psutil

    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    state = prepare(root)
    out = root / "research/active" / EXPERIMENT
    state.update(status="RUNNING", worker_pid=os.getpid(), started_at=e.timestamp())

    def progress(value):
        state["progress"] = dict(updated_at=e.timestamp(), **value)
        e.save(out / "experiment.json", state)
        print(state["progress"], flush=True)

    try:
        frame = t.load(state)
        history, state["clock_source_quality"] = read_clocks(
            frame, state["history_snapshot"], progress
        )
        derived = clock_features(frame, history)
        state["derived_feature_sha256"] = digest(derived)
        state["data_quality"] = dict(
            derived.attrs["quality"],
            rows=len(frame),
            races=int(frame.race_id.nunique()),
            added_features=2,
            features=93,
            prospective_rows=0,
        )
        frame = frame.merge(
            derived,
            on=e.KEYS + ["race_date"],
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        e.require(
            frame._merge.eq("both").all() and len(frame) == len(derived),
            "Clock identity alignment failed",
        )
        frame = frame.drop(columns="_merge")
        reference = pd.read_parquet(state["baseline_prediction"]["path"])
        for fid, (start, end) in enumerate(e.FOLDS):
            s.protected(root, state)
            masks, ranges = t.partitions(frame, start, end)
            validation = frame.loc[masks["validation"]]

            def fold_progress(value):
                progress(dict(value, fold=fid + 1))

            fitted, records, binding = t.fit_recipe(
                frame,
                masks,
                state["fitted_manifest"],
                fold_progress,
                "control",
                strict_temporal=True,
            )
            base = reference.loc[reference.fold_id.eq(fid), e.KEYS + ["baseline"]]
            aligned = validation[e.KEYS].merge(
                base, on=e.KEYS, how="left", validate="one_to_one"
            )
            e.require(
                len(aligned) == len(base) and aligned.baseline.notna().all(),
                "Frozen baseline alignment failed",
            )
            values = dict(
                baseline=aligned.baseline.to_numpy(), candidate=fitted["baseline"]
            )
            fold = dict(
                fold=fid,
                ranges=ranges,
                candidate_recipe_binding=binding,
                model_records=records,
                baseline_source=state["baseline_prediction"],
                **{arm: e.race_metrics(validation, p) for arm, p in values.items()},
            )
            prediction = validation[e.KEYS + ["race_date"]].copy()
            prediction["fold_id"] = fid
            for arm, p in values.items():
                prediction[arm] = p
            path = out / "predictions.parquet"
            old = pd.read_parquet(path) if path.exists() else None
            e.require(
                old is None or not old.race_id.isin(prediction.race_id).any(),
                "Overlapping evaluation races",
            )
            combined = (
                pd.concat([old, prediction], ignore_index=True)
                if old is not None
                else prediction
            )
            temporary = path.with_suffix(".tmp.parquet")
            combined.to_parquet(temporary, index=False)
            os.replace(temporary, path)
            fold["error_analysis"] = s.error_analysis(validation, values)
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
                {k: v for k, v in fold.items() if k != "model_records"}
                for fold in state["folds"]
            ],
            prediction_binding=e.record(out / "predictions.parquet"),
            prospective_rows_used=0,
            interpretation="Exploratory comparison against the 91-input historical refit, not actual Production superiority",
        )
        s.protected(root, state)
        e.save(out / "metrics.json", metrics)
        state.update(
            status="COMPLETE", decision=metrics["decision"], completed_at=e.timestamp()
        )
        e.save(out / "experiment.json", state)
        pooled = metrics["pooled"]
        lines = [
            "# Historical Course Clock",
            "",
            metrics["decision"],
            "",
            state["hypothesis"],
            "",
            "One fixed historical-only hypothesis. No opponent-rating/DROP combination, parameter rescue or prospective selection.",
            "",
            "| Metric | Frozen 91-input Refit | Candidate |",
            "| --- | ---: | ---: |",
        ]
        for key in ("top1", "nll", "brier", "top3_all", "top3_mean_coverage"):
            lines.append(
                f"| {key} | {pooled['baseline'][key]:.9f} | {pooled['candidate'][key]:.9f} |"
            )
        lines += [
            "",
            "Fixed gates: " + str(metrics["gates"]),
            "",
            state["limitations"],
            "",
            state["if_drop"],
            "If KEEP, independent verification and an actually untouched confirmation are still required before Level2. No Promotion.",
        ]
        (out / "decision.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("DECISION", metrics["decision"], flush=True)
    except Exception as error:
        state.update(
            status="FAILED",
            decision="BLOCKED",
            error=dict(type=type(error).__name__, message=str(error), at=e.timestamp()),
        )
        e.save(out / "experiment.json", state)
        (out / "decision.md").write_text(
            "# Historical Course Clock\n\nBLOCKED\n\n"
            + str(error)
            + "\nNo completed performance decision or Production change.\n",
            encoding="utf-8",
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve())
