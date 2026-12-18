"""One historical graded-top3 expert added to the unchanged WIN stack."""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from raceai_system import champion_exploration as e
from raceai_system import champion_search as s
from raceai_system import champion_speed_context as c
from raceai_system import champion_transfer as t
from raceai_system import order_models
from raceai_system.champion_historical import CUTOFF

EXPERIMENT = "champion_graded_rank_aux_pit93_v1"
CACHE = "research/active/champion_race_conditional_stack_pit93_v1"
AUX = "aux_graded_top3"


def validate_races(frame, *, labels=False):
    dates = pd.to_datetime(frame.race_date, errors="coerce")
    e.require(
        len(frame) > 0 and dates.notna().all() and dates.lt(CUTOFF).all(),
        "Invalid graded-expert dates",
    )
    e.require(
        not frame.duplicated(e.KEYS).any()
        and not frame.duplicated(["race_id", "umaban"]).any(),
        "Duplicate graded-expert identity",
    )
    e.require(
        dates.groupby(frame.race_id).nunique().eq(1).all(),
        "Multi-date graded-expert query",
    )
    count = frame.groupby("race_id").race_id.transform("size")
    e.require(
        count.ge(3).all() and count.eq(frame.field_size).all(),
        "Incomplete graded-expert query",
    )
    if labels:
        e.require(frame.finish_position.notna().all(), "Missing graded training label")
        for place in (1, 2, 3):
            e.require(
                frame.finish_position.eq(place)
                .groupby(frame.race_id)
                .sum()
                .eq(1)
                .all(),
                "Ambiguous graded top3",
            )


def relevance(frame):
    return np.select(
        [frame.finish_position.eq(k) for k in (1, 2, 3)], [3, 2, 1], default=0
    ).astype(int)


class GradedExpert:
    def __init__(self, manifest):
        self.manifest = manifest

    def fit(self, frame):
        validate_races(frame, labels=True)
        data = frame.sort_values(["race_id", "umaban"], kind="stable")
        features = self.manifest["feature_columns"]
        e.require(
            not {"is_win", "finish_position", "row_num"}.intersection(features),
            "Outcome in expert inputs",
        )
        self.pipeline = t._pipeline(
            "lgbm",
            self.manifest["numeric_columns"],
            self.manifest["categorical_columns"],
            42,
            device="cpu",
        )
        self.pipeline.set_params(
            model=order_models._lgbm_ranker("cpu", 42).set_params(n_jobs=2)
        )
        groups = data.groupby("race_id", sort=False).size().to_numpy()
        target = relevance(data)
        with threadpool_limits(limits=2):
            self.pipeline.fit(data[features], target, model__group=groups)
        self.fit_end_ = pd.to_datetime(data.race_date).max()
        self.record_ = dict(
            rows=len(data),
            races=len(groups),
            date_min=str(pd.to_datetime(data.race_date).min().date()),
            date_max=str(self.fit_end_.date()),
            relevance_counts=pd.Series(target).value_counts().sort_index().to_dict(),
            target_sha256=hashlib.sha256(
                pd.util.hash_pandas_object(
                    pd.Series(target, index=data.index), index=True
                ).values.tobytes()
            )
            .hexdigest()
            .upper(),
            internal_random_holdout=False,
            early_stopping=False,
        )
        return self

    def predict(self, frame):
        validate_races(frame)
        e.require(
            self.fit_end_ < pd.to_datetime(frame.race_date).min(),
            "Graded-expert inference overlaps fit dates",
        )
        with threadpool_limits(limits=2):
            scores = self.pipeline.predict(frame[self.manifest["feature_columns"]])
        e.require(np.isfinite(scores).all(), "Invalid graded ranking scores")
        return pd.DataFrame(
            {
                "rank_score": scores,
                "rank_probability": e._softmax_by_race(frame, scores, temperature=1.0),
            },
            index=frame.index,
        )


def fit_fold(frame, masks, meta, validation, manifest, progress):
    e.require(
        frame.index[masks["meta"]].equals(meta.index)
        and frame.index[masks["validation"]].equals(validation.index),
        "Cached meta identities differ",
    )
    features = manifest["stacking"]["targets"]["win"]["feature_keys"]
    e.require(
        list(meta) == features and list(validation) == features and AUX not in features,
        "Unexpected original stack schema",
    )
    e.require(
        frame.loc[masks["train"], "race_date"].max()
        < frame.loc[masks["calibration"], "race_date"].min()
        and frame.loc[masks["calibration"], "race_date"].max()
        < frame.loc[masks["meta"], "race_date"].min(),
        "Graded calibration leakage",
    )
    progress(dict(phase="GRADED_INITIAL_FIT"))
    initial = GradedExpert(manifest).fit(frame.loc[masks["train"]])
    calibration_frame = frame.loc[masks["calibration"]]
    raw = initial.predict(calibration_frame).rank_probability.to_numpy()
    calibration = t.fit_platt(raw, calibration_frame.is_win)
    auxiliary_meta = initial.predict(frame.loc[masks["meta"]])
    initial_record = initial.record_
    del initial
    gc.collect()
    progress(dict(phase="GRADED_FINAL_FIT"))
    final = GradedExpert(manifest).fit(frame.loc[masks["final_train"]])
    auxiliary_validation = final.predict(frame.loc[masks["validation"]])
    final_record = final.record_
    del final
    gc.collect()
    for auxiliary in (auxiliary_meta, auxiliary_validation):
        auxiliary[AUX] = t._apply_calibration(
            auxiliary.rank_probability.to_numpy(), calibration
        )
    x = meta.copy()
    x[AUX] = auxiliary_meta[AUX]
    inference = validation.copy()
    inference[AUX] = auxiliary_validation[AUX]
    progress(dict(phase="UNCHANGED_HISTGB_STACK_FIT"))
    stack = t.disable_internal_holdout(t.stack_pipeline("histgb", 42))
    with threadpool_limits(limits=2):
        stack.fit(x, frame.loc[masks["meta"], "is_win"].astype(int))
        p = t.normalize(
            frame.loc[masks["validation"]], stack.predict_proba(inference)[:, 1]
        )
    records = dict(
        initial=initial_record,
        final=final_record,
        calibration=calibration,
        calibration_date_min=str(calibration_frame.race_date.min().date()),
        calibration_date_max=str(calibration_frame.race_date.max().date()),
        original_experts_unchanged=True,
        original_keys=features,
        added_key=AUX,
        stack_features=len(features) + 1,
    )
    return p, records, {"meta": auxiliary_meta, "validation": auxiliary_validation}


def prepare(root):
    out = root / "research/active" / EXPERIMENT
    e.require(not out.exists(), "Experiment exists; do not rerun or overwrite")
    cache = e.read(root / CACHE / "experiment.json")
    audit = e.read(root / CACHE / "verification.json")
    e.require(
        cache["status"] == "COMPLETE"
        and audit["status"] == "PASS"
        and audit["reference_bases_and_calibrations_exact"],
        "Verified original base cache required",
    )
    s.protected(root, cache)
    for name in (
        "base_output_binding",
        "prior_experiment",
        "baseline_prediction",
        "feature_binding",
        "label_binding",
    ):
        e.require(
            e.sha(cache[name]["path"]) == cache[name]["sha256"],
            "Cached research input changed: " + name,
        )
    ref = e.read(cache["prior_experiment"]["path"])
    manifest = copy.deepcopy(ref["fitted_manifest"])
    e.require(
        len(manifest["feature_columns"]) == 93
        and len(manifest["stacking"]["targets"]["win"]["feature_keys"]) == 43,
        "Unexpected retained input recipe",
    )
    params = order_models._lgbm_ranker("cpu", 42).set_params(n_jobs=2).get_params()
    state = dict(
        experiment_id=EXPERIMENT,
        status="PREPARED",
        created_at=e.timestamp(),
        authorization="Continue historical-only simulation accuracy goal; no purchase analysis",
        hypothesis="One graded top3 expert learns competitive non-winner structure absent from binary WIN supervision and adds information to unchanged original experts",
        changed_element="One added global graded-top3 rank expert; all original 43 expert predictions and HistGB stack configuration remain unchanged",
        hypothesis_family="GRADED_OUTCOME_AUXILIARY_SUPERVISION",
        family_attempt=1,
        parameter_search=False,
        baseline="Verified exploratory retained 93-input HistGB recipe, not actual Production replay",
        baseline_prediction=cache["baseline_prediction"],
        prior_experiment=cache["prior_experiment"],
        feature_binding=cache["feature_binding"],
        label_binding=cache["label_binding"],
        history_snapshot=cache["history_snapshot"],
        base_output_binding=cache["base_output_binding"],
        cache_experiment=e.record(root / CACHE / "experiment.json"),
        cache_verification=e.record(root / CACHE / "verification.json"),
        fitted_manifest=manifest,
        expected_clock_digest=ref["derived_feature_sha256"],
        source_bindings={
            **cache["source_bindings"],
            Path(__file__).name: e.record(Path(__file__)),
            "order_models.py": e.record(root / "raceai_system/order_models.py"),
        },
        track_a_frozen=cache["track_a_frozen"],
        auxiliary_contract=dict(
            key=AUX,
            parameters=params,
            relevance="first=3, second=2, third=1, all others=0",
            provenance="Existing order_models._lgbm_ranker CPU recipe; original train._pipeline feature preprocessing",
            score_probability="Existing per-race softmax at fixed T=1, then original Platt fit on the earlier calibration partition",
            initial_fit="Original base train dates only; calibration and meta strictly later",
            final_fit="All dates strictly before each outer evaluation start; no early stopping or validation callback",
            original_experts="Verified cached original 93-input bases only, never final forecasts from rejected candidates",
            stack="Same HistGB estimator and earlier meta dates; append one auxiliary probability, no explicit blending or selection",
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
        validation_role="EXPOSED_EXPLORATORY_NOT_UNTOUCHED",
        prior_validation_exposure=29,
        limitations=cache["limitations"],
        code_commit=subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip(),
        stop_rule="One fixed existing graded expert only; no target/gain/tree/temperature scan, no dropped weights/features, no post-result auxiliary variants",
    )
    s.protected(root, state)
    out.mkdir(parents=True)
    e.save(out / "experiment.json", state)
    return state


def run(root):
    import psutil

    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    state = prepare(root)
    out = root / "research/active" / EXPERIMENT
    state.update(status="RUNNING", worker_pid=os.getpid(), started_at=e.timestamp())
    writer = None

    def progress(value):
        state["progress"] = dict(updated_at=e.timestamp(), **value)
        e.save(out / "experiment.json", state)
        print(state["progress"], flush=True)

    try:
        frame = t.load(state)
        history, state["clock_source_quality"] = c.read_clocks(
            frame, state["history_snapshot"], progress
        )
        clock = c.clock_features(frame, history)
        state["clock_feature_sha256"] = c.digest(clock)
        e.require(
            state["clock_feature_sha256"] == state["expected_clock_digest"],
            "Original clock feature drift",
        )
        frame = frame.merge(
            clock,
            on=e.KEYS + ["race_date"],
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        e.require(frame._merge.eq("both").all(), "Clock alignment failed")
        frame = frame.drop(columns="_merge")
        del history, clock
        gc.collect()
        base = pd.read_parquet(state["base_output_binding"]["path"])
        cache = e.read(state["cache_experiment"]["path"])
        reference = e.read(state["prior_experiment"]["path"])
        frozen = pd.read_parquet(state["baseline_prediction"]["path"])
        keys = state["fitted_manifest"]["stacking"]["targets"]["win"]["feature_keys"]
        predictions = []
        for fid, (start, end) in enumerate(e.FOLDS):
            s.protected(root, state)
            masks, ranges = t.partitions(frame, start, end)
            e.require(
                ranges == reference["folds"][fid]["ranges"],
                "Original partitions changed",
            )
            matrices = {}
            for phase in ("meta", "validation"):
                block = base.loc[base.fold_id.eq(fid) & base.phase.eq(phase)].set_index(
                    "row_index"
                )
                pd.testing.assert_frame_equal(
                    block[e.KEYS + ["race_date", "field_size"]],
                    frame.loc[block.index, e.KEYS + ["race_date", "field_size"]],
                    check_names=False,
                )
                matrix = block[keys]
                digest = (
                    hashlib.sha256(
                        pd.util.hash_pandas_object(matrix, index=True).values.tobytes()
                    )
                    .hexdigest()
                    .upper()
                )
                e.require(
                    digest
                    == cache["folds"][fid]["saved_matrices"][phase]["matrix_sha256"],
                    "Original base matrix changed",
                )
                matrices[phase] = matrix
            p, records, auxiliary = fit_fold(
                frame,
                masks,
                matrices["meta"],
                matrices["validation"],
                state["fitted_manifest"],
                lambda v: progress(dict(v, fold=fid + 1)),
            )
            for phase, values in auxiliary.items():
                payload = frame.loc[
                    values.index, e.KEYS + ["race_date", "field_size"]
                ].copy()
                payload["fold_id"], payload["phase"], payload["row_index"] = (
                    fid,
                    phase,
                    values.index.to_numpy(),
                )
                table = pa.Table.from_pandas(
                    pd.concat([payload, values], axis=1), preserve_index=False
                )
                if writer is None:
                    writer = pq.ParquetWriter(
                        out / "auxiliary_outputs.tmp.parquet",
                        table.schema,
                        compression="zstd",
                    )
                writer.write_table(table)
            validation = frame.loc[masks["validation"]]
            original = frozen.loc[
                frozen.fold_id.eq(fid), e.KEYS + ["candidate"]
            ].rename(columns={"candidate": "baseline"})
            pred = validation[e.KEYS + ["race_date"]].merge(
                original, on=e.KEYS, how="left", validate="one_to_one"
            )
            e.require(
                len(pred) == len(original) and pred.baseline.notna().all(),
                "Frozen control alignment failed",
            )
            pred["candidate"], pred["fold_id"] = p, fid
            state["folds"].append(
                dict(
                    fold=fid,
                    ranges=ranges,
                    auxiliary_records=records,
                    **{
                        arm: e.race_metrics(validation, pred[arm])
                        for arm in ("baseline", "candidate")
                    },
                )
            )
            predictions.append(pred)
            progress(dict(fold=fid + 1, phase="FOLD_COMPLETE"))
        writer.close()
        writer = None
        (out / "auxiliary_outputs.tmp.parquet").replace(
            out / "auxiliary_outputs.parquet"
        )
        state["auxiliary_output_binding"] = e.record(out / "auxiliary_outputs.parquet")
        pred = pd.concat(predictions, ignore_index=True)
        e.require(
            len(pred) == 409028
            and pred.race_id.nunique() == 29200
            and not pred.duplicated(e.KEYS).any(),
            "Incomplete fixed graded evaluation",
        )
        pred.to_parquet(out / "predictions.tmp.parquet", index=False)
        (out / "predictions.tmp.parquet").replace(out / "predictions.parquet")
        metrics = e.adjudicate(state["folds"])
        metrics.pop("historical_decision")
        metrics.update(
            decision="KEEP" if all(metrics["gates"].values()) else "DROP",
            gate=t.GATE,
            prediction_binding=e.record(out / "predictions.parquet"),
            prospective_rows_used=0,
        )
        s.protected(root, state)
        for name in ("base_output_binding", "cache_experiment", "cache_verification"):
            e.require(
                e.sha(state[name]["path"]) == state[name]["sha256"],
                "Graded input changed during run",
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
    finally:
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root.resolve())
