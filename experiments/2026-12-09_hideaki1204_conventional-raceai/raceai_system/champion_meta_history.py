"""Expand meta training using only earlier, unchanged out-of-fit forecasts."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from raceai_system import champion_exploration as e
from raceai_system import champion_graded_aux as g
from raceai_system import champion_search as s
from raceai_system import champion_speed_context as c
from raceai_system import champion_transfer as t
from raceai_system.champion_historical import CUTOFF

EXPERIMENT = "champion_cumulative_oof_meta_pit93_v1"
REFERENCE = "research/active/champion_graded_rank_aux_pit93_v1"
CACHE = "research/active/champion_race_conditional_stack_pit93_v1"
METADATA = e.KEYS + ["race_date", "field_size", "fold_id", "phase", "row_index"]
SELECTION_SHA = "C06FFA8BFF4AA33758D81258C9979518FE15C48F84FD909B9547C01E929F3F8F"


def indexed_digest(matrix):
    return (
        hashlib.sha256(pd.util.hash_pandas_object(matrix, index=True).values.tobytes())
        .hexdigest()
        .upper()
    )


def read_reference(root):
    ref = e.read(root / REFERENCE / "experiment.json")
    recipe = e.read(root / REFERENCE / "candidate_recipe.json")
    parent = e.read(root / CACHE / "experiment.json")
    verified = e.read(root / CACHE / "verification.json")
    e.require(
        ref["status"] == "COMPLETE"
        and ref["decision"] == "KEEP"
        and e.read(root / REFERENCE / "verification.json")["status"] == "PASS",
        "Verified retained KEEP required",
    )
    e.require(
        parent["status"] == "COMPLETE"
        and verified["status"] == "PASS"
        and verified["reference_bases_and_calibrations_exact"],
        "Unqualified original forecast cache",
    )
    for name in (
        "source_experiment",
        "verification",
        "metrics",
        "base_output_binding",
        "auxiliary_output_binding",
        "prediction_binding",
        "feature_binding",
        "label_binding",
    ):
        e.require(
            e.sha(recipe[name]["path"]) == recipe[name]["sha256"],
            "Reference changed: " + name,
        )
    e.require(
        len(recipe["candidate_stack"]["feature_keys"]) == 44,
        "Unexpected retained stack",
    )
    return ref, recipe, parent


def qualify_metadata(base, auxiliary, frame, ref, parent):
    pd.testing.assert_frame_equal(base[METADATA], auxiliary[METADATA])
    e.require(
        not base.duplicated(["fold_id", "phase"] + e.KEYS).any(),
        "Duplicate cached snapshot identity",
    )
    expected = {
        (fid, phase) for fid in range(len(e.FOLDS)) for phase in ("meta", "validation")
    }
    e.require(set(zip(base.fold_id, base.phase)) == expected, "Unexpected cache origin")
    sources = []
    for fid, (start, end) in enumerate(e.FOLDS):
        masks, ranges = t.partitions(frame, start, end)
        fold = ref["folds"][fid]
        e.require(
            ranges == fold["ranges"] == parent["folds"][fid]["ranges"],
            "Source calendar drift",
        )
        records = fold["auxiliary_records"]
        e.require(
            records["initial"]["date_max"] == ranges["train"]["date_max"]
            and records["calibration_date_max"] == ranges["calibration"]["date_max"]
            and records["final"]["date_max"] == ranges["final_train"]["date_max"]
            and records["original_experts_unchanged"],
            "Auxiliary fit chronology drift",
        )
        for phase in ("meta", "validation"):
            block = base.loc[base.fold_id.eq(fid) & base.phase.eq(phase)].set_index(
                "row_index"
            )
            e.require(
                block.index.equals(frame.index[masks[phase]]), "Cached row/order drift"
            )
            pd.testing.assert_frame_equal(
                block[e.KEYS + ["race_date", "field_size"]],
                frame.loc[block.index, e.KEYS + ["race_date", "field_size"]],
                check_names=False,
            )
            g.validate_races(block)
            end_date = ranges["calibration" if phase == "meta" else "final_train"][
                "date_max"
            ]
            sources.append(
                dict(
                    source_fold=fid,
                    source_phase=phase,
                    information_end_date=pd.Timestamp(end_date),
                )
            )
    snapshots = base[
        ["race_id", "race_date", "field_size", "fold_id", "phase"]
    ].drop_duplicates()
    snapshots = snapshots.rename(
        columns={"fold_id": "source_fold", "phase": "source_phase"}
    )
    snapshots = snapshots.merge(
        pd.DataFrame(sources),
        on=["source_fold", "source_phase"],
        validate="many_to_one",
    )
    e.require(
        not snapshots.duplicated(["race_id", "source_fold", "source_phase"]).any(),
        "Incoherent whole-race snapshot",
    )
    e.require(
        snapshots.information_end_date.lt(snapshots.race_date).all(),
        "Source forecast fit/calibration self-use",
    )
    return snapshots


def select_history(snapshots, boundaries=e.FOLDS):
    required = [
        "race_id",
        "race_date",
        "field_size",
        "source_fold",
        "source_phase",
        "information_end_date",
    ]
    e.require(
        not snapshots.duplicated(["race_id", "source_fold", "source_phase"]).any(),
        "Duplicate race snapshot",
    )
    e.require(
        snapshots.information_end_date.lt(snapshots.race_date).all(),
        "Forecast information is not strictly earlier",
    )
    e.require(
        snapshots.source_phase.isin(["meta", "validation"]).all(),
        "Unknown source phase",
    )
    chosen = []
    for fid, (start, _) in enumerate(boundaries):
        eligible = snapshots.loc[
            snapshots.source_fold.le(fid) & snapshots.race_date.lt(start), required
        ]
        # Select one entire field; never choose runners or sources by their outcomes.
        selected = eligible.sort_values(
            ["information_end_date", "source_fold", "source_phase"], kind="stable"
        )
        selected = selected.drop_duplicates("race_id", keep="last").sort_values(
            ["race_date", "race_id"], kind="stable"
        )
        e.require(len(selected) > 0, "Empty historical meta population")
        selected = selected.assign(evaluation_fold=fid)
        current = snapshots.loc[
            snapshots.source_fold.eq(fid) & snapshots.source_phase.eq("meta"), required
        ]
        pd.testing.assert_frame_equal(
            selected.set_index("race_id").loc[current.race_id, required[1:]],
            current.set_index("race_id")[required[1:]],
            check_names=False,
        )
        chosen.append(selected[["evaluation_fold"] + required])
    return pd.concat(chosen, ignore_index=True)


def history_matrix(cache, selected, keys):
    origin = selected[["race_id", "source_fold", "source_phase"]].rename(
        columns={"source_fold": "fold_id", "source_phase": "phase"}
    )
    rows = cache.merge(
        origin, on=["race_id", "fold_id", "phase"], how="inner", validate="many_to_one"
    )
    rows = rows.sort_values("row_index", kind="stable").set_index("row_index")
    e.require(
        rows.index.is_unique
        and len(rows) == int(selected.field_size.sum())
        and rows.race_id.nunique() == len(selected),
        "Incomplete/duplicate meta history",
    )
    g.validate_races(rows)
    values = rows[keys].to_numpy(float)
    known = np.isfinite(values)
    e.require(
        not np.isinf(values).any()
        and ((values[known] >= 0) & (values[known] <= 1)).all(),
        "Invalid cached forecast",
    )
    return rows[keys]


def fit_meta(matrix, validation, frame):
    g.validate_races(frame.loc[matrix.index], labels=True)
    g.validate_races(frame.loc[validation.index])
    e.require(
        frame.loc[matrix.index, "race_date"].max()
        < frame.loc[validation.index, "race_date"].min(),
        "Meta fit/inference overlap",
    )
    e.require(list(matrix) == list(validation), "Meta forecast schema drift")
    target = frame.loc[matrix.index, "is_win"].astype(int)
    e.require(
        target.eq(frame.loc[matrix.index, "finish_position"].eq(1).astype(int)).all(),
        "WIN label mismatch",
    )
    model = t.disable_internal_holdout(t.stack_pipeline("histgb", 42))
    with threadpool_limits(limits=2):
        model.fit(matrix, target)
        probability = t.normalize(
            frame.loc[validation.index], model.predict_proba(validation)[:, 1]
        )
    return probability, model


def preflight(root):
    ref, recipe, parent = read_reference(root)
    frame = pd.read_parquet(
        recipe["feature_binding"]["path"], columns=e.KEYS + ["race_date", "field_size"]
    )
    keys = recipe["candidate_stack"]["feature_keys"][:-1]
    base = pd.read_parquet(
        recipe["base_output_binding"]["path"], columns=METADATA + keys
    )
    auxiliary = pd.read_parquet(
        recipe["auxiliary_output_binding"]["path"], columns=METADATA
    )
    selection = select_history(qualify_metadata(base, auxiliary, frame, ref, parent))
    for fid in range(len(e.FOLDS)):
        for phase in ("meta", "validation"):
            matrix = base.loc[base.fold_id.eq(fid) & base.phase.eq(phase)].set_index(
                "row_index"
            )[keys]
            e.require(
                indexed_digest(matrix)
                == parent["folds"][fid]["saved_matrices"][phase]["matrix_sha256"],
                "Original43 numerical matrix changed",
            )
    return ref, recipe, parent, selection


def prepare(root):
    out = root / "research/active" / EXPERIMENT
    e.require(not out.exists(), "Experiment exists; never rerun or overwrite")
    ref, recipe, parent, selection = preflight(root)
    e.require(
        c.digest(selection) == SELECTION_SHA, "Label-free selection preflight drift"
    )
    state = dict(
        experiment_id=EXPERIMENT,
        status="PREPARED",
        created_at=e.timestamp(),
        authorization="Continue historical-only simulation accuracy goal; no purchase analysis",
        hypothesis="More strictly earlier honest forecasts reduce final-stack estimation error without changing any expert or current meta forecast",
        changed_element="Expand meta training dates with unchanged original43 plus retained graded auxiliary cached forecasts",
        hypothesis_family="CUMULATIVE_OUT_OF_FIT_META_HISTORY",
        family_attempt=1,
        parameter_search=False,
        reference_experiment=e.record(root / REFERENCE / "experiment.json"),
        reference_recipe=e.record(root / REFERENCE / "candidate_recipe.json"),
        reference_verification=e.record(root / REFERENCE / "verification.json"),
        cache_experiment=e.record(root / CACHE / "experiment.json"),
        cache_verification=e.record(root / CACHE / "verification.json"),
        baseline_prediction=recipe["prediction_binding"],
        base_output_binding=recipe["base_output_binding"],
        auxiliary_output_binding=recipe["auxiliary_output_binding"],
        feature_binding=recipe["feature_binding"],
        label_binding=recipe["label_binding"],
        stack_keys=recipe["candidate_stack"]["feature_keys"],
        source_bindings={
            **recipe["source_bindings"],
            Path(__file__).name: e.record(Path(__file__)),
        },
        track_a_frozen=ref["track_a_frozen"],
        selection_contract=dict(
            unit="One whole race snapshot, no duplicate training rows",
            eligibility="source_fold <= evaluation_fold; race_date < outer_start; all source fit/calibration end dates < race_date",
            priority="Latest information_end_date; tie highest source_fold then lexical source_phase (validation after meta)",
            current_meta="Preserve every current meta row and all 44 forecast values exactly",
            history_extent="All eligible cached dates, uniform original row weights; no window/decay/subset scan",
            validation_inputs="Unchanged current-fold 44 forecasts",
            selection_content_sha256=SELECTION_SHA,
            estimator_parameters=t.disable_internal_holdout(
                t.stack_pipeline("histgb", 42)
            )
            .named_steps["model"]
            .get_params(),
            chronology_scope="Retrospective fit-label chronology only; not actual historical artifact publication or prestart commitment proof",
        ),
        gate=t.GATE,
        fold_boundaries=e.FOLDS,
        folds=[],
        seed=42,
        threads=2,
        historical_cutoff_exclusive=CUTOFF,
        prospective_rows_used=0,
        temperature_evidence_used=False,
        production_changed=False,
        purchase_analysis=False,
        original_experts_refitted=False,
        calibrations_changed=False,
        validation_role="EXPOSED_EXPLORATORY_NOT_UNTOUCHED",
        limitations=ref["limitations"],
        code_commit=subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip(),
        stop_rule="One fixed cumulative training-population change only; no window, recency weight, refresh, model, subset or rejected-model mixture scan",
    )
    s.protected(root, state)
    out.mkdir(parents=True)
    selection.to_parquet(out / "training_selection.parquet", index=False)
    state["selection_binding"] = e.record(out / "training_selection.parquet")
    state["selection_frozen_before_label_load_at"] = e.timestamp()
    e.save(out / "experiment.json", state)
    return state, selection


def run(root, recovered_state=None):
    import psutil

    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    out = root / "research/active" / EXPERIMENT
    if recovered_state is None:
        state, selection = prepare(root)
    else:
        state = recovered_state
        e.require(
            state["status"] == "FAILED"
            and not state["folds"]
            and state["error"]["message"] == "Original43 numerical matrix changed"
            and not state.get("progress")
            and not list(out.glob("*.joblib"))
            and not (out / "predictions.parquet").exists()
            and not (out / "metrics.json").exists(),
            "Only untouched pre-fit validation recovery is permitted",
        )
        e.require(
            not (out / "pre_fit_validation_failure.json").exists(),
            "Recovery already attempted",
        )
        _, _, _, selection = preflight(root)
        pd.testing.assert_frame_equal(
            selection, pd.read_parquet(state["selection_binding"]["path"])
        )
        e.require(
            c.digest(selection) == SELECTION_SHA
            and e.sha(state["selection_binding"]["path"])
            == state["selection_binding"]["sha256"],
            "Pre-fit selection changed",
        )
        e.save(out / "pre_fit_validation_failure.json", state)
        state["pre_fit_recovery"] = dict(
            at=e.timestamp(),
            previous_commit=state["code_commit"],
            scope="Align matrix hash with the original index-inclusive hash; no fit or performance existed; identical frozen selection",
        )
        state["source_bindings"][Path(__file__).name] = e.record(Path(__file__))
        state["code_commit"] = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
        state.pop("error")
        s.protected(root, state)
    state.update(status="RUNNING", worker_pid=os.getpid(), started_at=e.timestamp())

    def progress(value):
        state["progress"] = dict(updated_at=e.timestamp(), **value)
        e.save(out / "experiment.json", state)
        print(state["progress"], flush=True)

    try:
        frame = t.load(state)
        ref = e.read(state["reference_experiment"]["path"])
        parent = e.read(state["cache_experiment"]["path"])
        base = pd.read_parquet(state["base_output_binding"]["path"])
        auxiliary = pd.read_parquet(state["auxiliary_output_binding"]["path"])
        pd.testing.assert_frame_equal(
            select_history(qualify_metadata(base, auxiliary, frame, ref, parent)),
            selection,
        )
        keys = state["stack_keys"]
        cache = base[METADATA + keys[:-1]].copy()
        cache[keys[-1]] = auxiliary[keys[-1]].to_numpy()
        frozen = pd.read_parquet(state["baseline_prediction"]["path"])
        predictions = []
        for fid, (start, end) in enumerate(e.FOLDS):
            s.protected(root, state)
            _, ranges = t.partitions(frame, start, end)
            matrices = {
                phase: cache.loc[
                    cache.fold_id.eq(fid) & cache.phase.eq(phase)
                ].set_index("row_index")[keys]
                for phase in ("meta", "validation")
            }
            for phase, matrix in matrices.items():
                e.require(
                    indexed_digest(matrix[keys[:-1]])
                    == parent["folds"][fid]["saved_matrices"][phase]["matrix_sha256"],
                    "Original43 numerical matrix changed",
                )
            chosen = selection.loc[selection.evaluation_fold.eq(fid)]
            expanded = history_matrix(cache, chosen, keys)
            pd.testing.assert_frame_equal(
                expanded.loc[matrices["meta"].index], matrices["meta"]
            )
            progress(
                dict(
                    fold=fid + 1,
                    phase="META_HISTORY_FIT",
                    training_rows=len(expanded),
                    training_races=len(chosen),
                )
            )
            baseline, _ = fit_meta(matrices["meta"], matrices["validation"], frame)
            candidate, model = fit_meta(expanded, matrices["validation"], frame)
            validation = frame.loc[matrices["validation"].index]
            saved = frozen.loc[frozen.fold_id.eq(fid), e.KEYS + ["candidate"]]
            aligned = validation[e.KEYS].merge(
                saved, on=e.KEYS, how="left", validate="one_to_one"
            )
            error = float(np.abs(baseline - aligned.candidate.to_numpy()).max())
            e.require(
                len(aligned) == len(saved) and error < 1e-12,
                "Retained reference failed to reproduce",
            )
            baseline = aligned.candidate.to_numpy()
            path = out / f"fold_{fid}_meta.joblib"
            joblib.dump(model, path)
            values = dict(baseline=baseline, candidate=candidate)
            fold = dict(
                fold=fid,
                ranges=ranges,
                checkpoint=e.record(path),
                reference_probability_max_difference=error,
                training=dict(
                    rows=len(expanded),
                    races=len(chosen),
                    date_min=str(frame.loc[expanded.index, "race_date"].min().date()),
                    date_max=str(frame.loc[expanded.index, "race_date"].max().date()),
                    matrix_sha256=c.digest(expanded),
                    original_meta_rows=len(matrices["meta"]),
                    current_meta_exact=True,
                    source_counts=chosen.groupby(["source_fold", "source_phase"])
                    .size()
                    .rename("races")
                    .reset_index()
                    .to_dict("records"),
                ),
                **{arm: e.race_metrics(validation, p) for arm, p in values.items()},
            )
            pred = validation[e.KEYS + ["race_date"]].copy()
            pred["fold_id"] = fid
            for arm, p in values.items():
                pred[arm] = p
            predictions.append(pred)
            state["folds"].append(fold)
            progress(dict(fold=fid + 1, phase="FOLD_COMPLETE"))
        pred = pd.concat(predictions, ignore_index=True)
        e.require(
            len(pred) == 409028
            and pred.race_id.nunique() == 29200
            and not pred.duplicated(e.KEYS).any(),
            "Incomplete historical evaluation",
        )
        pred.to_parquet(out / "predictions.parquet", index=False)
        metrics = e.adjudicate(state["folds"])
        metrics.pop("historical_decision")
        metrics.update(
            decision="KEEP" if all(metrics["gates"].values()) else "DROP",
            gate=t.GATE,
            prediction_binding=e.record(out / "predictions.parquet"),
            prospective_rows_used=0,
        )
        s.protected(root, state)
        for name in (
            "base_output_binding",
            "auxiliary_output_binding",
            "reference_recipe",
            "reference_experiment",
            "reference_verification",
            "cache_experiment",
            "cache_verification",
            "selection_binding",
        ):
            e.require(
                e.sha(state[name]["path"]) == state[name]["sha256"],
                "Historical source changed during run: " + name,
            )
        e.save(out / "metrics.json", metrics)
        state.update(
            status="COMPLETE", decision=metrics["decision"], completed_at=e.timestamp()
        )
        e.save(out / "experiment.json", state)
        print("DECISION", metrics["decision"], flush=True)
    except Exception as error:
        state.update(
            status="FAILED",
            error=dict(type=type(error).__name__, message=str(error), at=e.timestamp()),
        )
        e.save(out / "experiment.json", state)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.preflight:
        _, _, _, chosen = preflight(root)
        print(
            dict(
                selection_sha256=c.digest(chosen),
                pools=chosen.groupby("evaluation_fold")
                .agg(
                    races=("race_id", "size"),
                    rows=("field_size", "sum"),
                    date_min=("race_date", "min"),
                    date_max=("race_date", "max"),
                )
                .astype(str)
                .reset_index()
                .to_dict("records"),
            ),
            flush=True,
        )
    else:
        run(root)
