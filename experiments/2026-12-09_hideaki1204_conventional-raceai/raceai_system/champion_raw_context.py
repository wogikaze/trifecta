"""Fixed raw-input DeepSets auxiliary, trained strictly before calibration/meta."""

from __future__ import annotations

import argparse
import gc
import os
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from threadpoolctl import threadpool_limits

from raceai_system import champion_deepsets_meta as adapter
from raceai_system import champion_exploration as e
from raceai_system import champion_search as s
from raceai_system import champion_speed_context as c
from raceai_system import champion_transfer as t
from raceai_system import full_history_pl as engine
from raceai_system import race_context_pl as context
from raceai_system.champion_historical import CUTOFF

EXPERIMENT = "champion_raw_context_aux_pit93_v1"
REFERENCE = "research/active/champion_graded_rank_aux_pit93_v1"
AUX = "aux_raw_context_pl"


def preprocessing(frame, manifest):
    numeric = adapter.preprocessor().fit(frame[manifest["numeric_columns"]])
    template = t._pipeline(
        "lgbm",
        manifest["numeric_columns"],
        manifest["categorical_columns"],
        42,
        device="cpu",
    )
    categorical = next(
        transformer
        for name, transformer, _ in template.named_steps["preprocessor"].transformers
        if name == "cat"
    )
    categorical.fit(frame[manifest["categorical_columns"]])
    return dict(numeric=numeric, categorical=categorical)


def pack(frame, manifest, prep, *, labels=False):
    numeric_columns, categorical_columns = (
        manifest["numeric_columns"],
        manifest["categorical_columns"],
    )
    e.require(
        not set(e.KEYS + ["finish_position", "is_win", "row_num"]).intersection(
            manifest["feature_columns"]
        ),
        "Identity/outcome in raw network inputs",
    )
    finish = frame.finish_position if labels else None
    cache, order = adapter.pack(frame[numeric_columns], frame, prep["numeric"], finish)
    encoded = prep["categorical"].transform(frame.loc[order, categorical_columns])
    cache.categorical = np.ascontiguousarray(encoded + 1, dtype=np.int64)
    categories = prep["categorical"].named_steps["encoder"].categories_
    e.require(
        all(
            np.all(
                (cache.categorical[:, i] >= 0)
                & (cache.categorical[:, i] <= len(values))
            )
            for i, values in enumerate(categories)
        ),
        "Invalid raw embedding code",
    )
    cache.manifest = dict(
        categorical_columns=categorical_columns,
        statistics=dict(
            categorical_vocabularies={
                column: values.tolist()
                for column, values in zip(categorical_columns, categories)
            }
        ),
    )
    return cache, order


def utilities(model, cache):
    model.eval()
    result = np.empty(len(cache.numeric), dtype=np.float64)
    with torch.no_grad():
        for batch in engine._race_batches(np.arange(len(cache.dates)), None):
            lengths = cache.offsets[batch + 1] - cache.offsets[batch]
            width = int(lengths.max())
            numeric = np.zeros(
                (len(batch), width, cache.numeric.shape[1]), dtype=np.float32
            )
            categorical = np.zeros(
                (len(batch), width, cache.categorical.shape[1]), dtype=np.int64
            )
            valid = np.zeros((len(batch), width), dtype=bool)
            for row, (race, length) in enumerate(zip(batch, lengths)):
                start, end = cache.offsets[race], cache.offsets[race + 1]
                (
                    numeric[row, :length],
                    categorical[row, :length],
                    valid[row, :length],
                ) = cache.numeric[start:end], cache.categorical[start:end], True
            values = engine._model_utilities(
                model,
                torch.from_numpy(numeric),
                torch.from_numpy(categorical),
                torch.from_numpy(valid),
            ).numpy()
            for row, (race, length) in enumerate(zip(batch, lengths)):
                result[cache.offsets[race] : cache.offsets[race + 1]] = values[
                    row, :length
                ]
    e.require(np.isfinite(result).all(), "Nonfinite raw-context utility")
    return result


class RawContextExpert:
    def __init__(self, manifest, max_epochs=60, patience=8):
        self.manifest = manifest
        self.max_epochs, self.patience = max_epochs, patience

    def fit(self, frame, output, *, fixed_epochs=None):
        torch.set_num_threads(2)
        dates = pd.to_datetime(frame.race_date)
        history = []
        selection = {}
        if fixed_epochs is None:
            days = pd.Index(dates.unique()).sort_values()
            e.require(len(days) >= 5, "Insufficient raw training dates")
            boundary = days[int(len(days) * 0.8)]
            before = dates.lt(boundary)
            prep = preprocessing(frame.loc[before], self.manifest)
            cache, _ = pack(frame, self.manifest, prep, labels=True)
            cutoff = np.datetime64(boundary.date(), "D").astype(np.int64)
            train, heldout = (
                np.flatnonzero(cache.dates < cutoff),
                np.flatnonzero(cache.dates >= cutoff),
            )
            e.require(len(train) > 0 and len(heldout) > 0, "Empty raw inner holdout")
            _, epochs, history, device = engine._fit_validation(
                cache,
                train,
                heldout,
                42,
                "cpu",
                output,
                self.max_epochs,
                self.patience,
                model_factory=context._new_model,
            )
            selection = dict(
                inner_train_date_min=str(dates.loc[before].min().date()),
                inner_train_date_max=str(dates.loc[before].max().date()),
                inner_holdout_date_min=str(dates.loc[~before].min().date()),
                inner_holdout_date_max=str(dates.loc[~before].max().date()),
                inner_train_races=len(train),
                inner_holdout_races=len(heldout),
            )
            del cache, prep
            gc.collect()
        else:
            epochs = int(fixed_epochs)
        e.require(1 <= epochs <= self.max_epochs, "Invalid fixed raw epoch count")
        self.prep = preprocessing(frame, self.manifest)
        cache, _ = pack(frame, self.manifest, self.prep, labels=True)
        self.model, device = engine._fit_fixed(
            cache,
            np.arange(len(cache.dates)),
            42,
            "cpu",
            epochs,
            output,
            model_factory=context._new_model,
        )
        self.model.eval()
        e.require(
            device == "cpu" and next(self.model.parameters()).device.type == "cpu",
            "Raw-context model left CPU",
        )
        self.fit_end = dates.max()
        self.record = dict(
            rows=len(frame),
            races=len(cache.dates),
            date_min=str(dates.min().date()),
            date_max=str(self.fit_end.date()),
            selected_epochs=int(epochs),
            history=history,
            selection=selection,
            numeric_count=cache.numeric.shape[1],
            category_sizes=self.model.category_sizes,
            device=device,
            epoch_selection_performed=fixed_epochs is None,
            context_gate_weight_norm=float(
                self.model.context_gate.weight.detach().norm()
            ),
            outer_labels_used=False,
        )
        return self

    def predict(self, frame):
        e.require(
            self.fit_end < pd.to_datetime(frame.race_date).min(),
            "Raw-context inference overlaps fitting",
        )
        cache, order = pack(frame, self.manifest, self.prep)
        score = (
            pd.Series(utilities(self.model, cache), index=order)
            .reindex(frame.index)
            .to_numpy()
        )
        p = e._softmax_by_race(frame, score, temperature=1.0)
        return pd.DataFrame(
            dict(raw_context_score=score, raw_context_probability=p), index=frame.index
        )

    def save(self, output, name):
        model_path, prep_path = output / f"{name}.pt", output / f"{name}.joblib"
        temporary = model_path.with_suffix(".tmp.pt")
        schema = {
            key: self.manifest[key]
            for key in ("feature_columns", "numeric_columns", "categorical_columns")
        }
        torch.save(
            dict(
                state_dict=self.model.state_dict(),
                schema=schema,
                record=self.record,
                fit_end=self.fit_end.isoformat(),
            ),
            temporary,
        )
        temporary.replace(model_path)
        temporary = prep_path.with_suffix(".tmp.joblib")
        joblib.dump(self.prep, temporary)
        temporary.replace(prep_path)
        return dict(model=e.record(model_path), preprocessor=e.record(prep_path))

    @classmethod
    def load(cls, binding):
        for item in binding.values():
            e.require(
                e.sha(item["path"]) == item["sha256"], "Raw-context checkpoint drift"
            )
        payload = torch.load(
            binding["model"]["path"], map_location="cpu", weights_only=True
        )
        fitted = cls(payload["schema"])
        fitted.prep = joblib.load(binding["preprocessor"]["path"])
        record = payload["record"]
        fitted.model = context.DeepSetsContextPLNetwork(
            record["numeric_count"], record["category_sizes"]
        )
        fitted.model.load_state_dict(payload["state_dict"])
        fitted.model.eval()
        fitted.fit_end, fitted.record = pd.Timestamp(payload["fit_end"]), record
        return fitted


def prepare(root):
    out = root / "research/active" / EXPERIMENT
    e.require(not out.exists(), "Experiment exists; do not rerun or overwrite")
    ref = e.read(root / REFERENCE / "experiment.json")
    recipe = e.read(root / REFERENCE / "candidate_recipe.json")
    audit = e.read(root / REFERENCE / "verification.json")
    e.require(
        ref["status"] == "COMPLETE"
        and ref["decision"] == "KEEP"
        and audit["status"] == "PASS",
        "Verified graded research KEEP required",
    )
    s.protected(root, ref)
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
            "Reference drift: " + name,
        )
    manifest = ref["fitted_manifest"]
    e.require(
        len(manifest["feature_columns"]) == 93
        and len(recipe["candidate_stack"]["feature_keys"]) == 44,
        "Unexpected retained recipe",
    )
    state = dict(
        experiment_id=EXPERIMENT,
        status="PREPARED",
        created_at=e.timestamp(),
        authorization="Continue historical-only simulation accuracy goal; no purchase analysis",
        hypothesis="A joint set model trained on raw PIT93 inputs and the larger earlier base population contributes information absent from compressed meta predictions",
        changed_element="One additional global raw-input DeepSets PL expert; unchanged original 44 expert predictions and HistGB stack configuration",
        hypothesis_family="RAW_INPUT_SET_EXPERT",
        family_attempt=1,
        parameter_search=False,
        prior_negative_evidence="Meta-only DeepSets used 44 compressed predictions and 2.8k-5.1k races; no rejected weights or forecasts are reused here",
        reference_recipe=e.record(root / REFERENCE / "candidate_recipe.json"),
        reference_experiment=e.record(root / REFERENCE / "experiment.json"),
        reference_verification=e.record(root / REFERENCE / "verification.json"),
        baseline_prediction=recipe["prediction_binding"],
        base_output_binding=recipe["base_output_binding"],
        auxiliary_output_binding=recipe["auxiliary_output_binding"],
        feature_binding=recipe["feature_binding"],
        label_binding=recipe["label_binding"],
        history_snapshot=recipe["history_snapshot"],
        fitted_manifest=manifest,
        stack_keys=recipe["candidate_stack"]["feature_keys"],
        candidate_stack_keys=recipe["candidate_stack"]["feature_keys"] + [AUX],
        expected_clock_digest=recipe["clock_feature_sha256"],
        track_a_frozen=ref["track_a_frozen"],
        source_bindings={
            **recipe["source_bindings"],
            Path(__file__).name: e.record(Path(__file__)),
            "champion_deepsets_meta.py": e.record(Path(adapter.__file__)),
            "full_history_pl.py": e.record(Path(engine.__file__)),
            "race_context_pl.py": e.record(Path(context.__file__)),
            "plackett_luce.py": e.record(Path(adapter.plackett_luce.__file__)),
        },
        neural_contract=dict(
            architecture="Unchanged existing DeepSetsContextPLNetwork and top3 PL engine; original categorical embeddings",
            hyperparameters=dict(engine.HYPERPARAMETERS),
            seed=42,
            device="cpu",
            torch_threads=2,
            torch_version=str(torch.__version__),
            preprocessing="Numeric median/indicators/StandardScaler and existing categorical imputer/OrdinalEncoder fitted on the exact training subset; unknown category=0, observed codes start at 1",
            selection="Last 20% of unique initial-base training dates only; initial base refit on all train dates, final base refit on all pre-evaluation dates for the same chosen epoch count",
            calibration="Existing Platt calibration fitted to WIN labels in the strictly later calibration partition; reused for meta and outer inference",
            integration="Append calibrated new expert probability to unchanged 44-column HistGB stack trained only on earlier meta dates",
            outer_evaluation_used_for_selection=False,
            legacy_cache_and_date_selectors_used=False,
            dependency_note="Existing user-modified race_context_pl.py is not edited or committed; SHA-bound together with reused packing/training code",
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
        prior_validation_exposure=32,
        limitations=ref["limitations"],
        code_commit=subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip(),
        stop_rule="One fixed raw-input set expert only; no architecture/width/loss/seed/lr/epoch-cap/temperature scan or mixture with rejected candidates",
    )
    s.protected(root, state)
    out.mkdir(parents=True)
    e.save(out / "experiment.json", state)
    return state


def run(root):
    import psutil

    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(2)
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
            "Frozen raw clock feature drift",
        )
        frame = frame.merge(
            clock,
            on=e.KEYS + ["race_date"],
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        e.require(frame._merge.eq("both").all(), "Raw clock input alignment failed")
        frame = frame.drop(columns="_merge")
        del history, clock
        gc.collect()
        base = pd.read_parquet(state["base_output_binding"]["path"])
        auxiliary = pd.read_parquet(state["auxiliary_output_binding"]["path"])
        frozen = pd.read_parquet(state["baseline_prediction"]["path"])
        ref = e.read(state["reference_experiment"]["path"])
        predictions = []
        for fid, (start, end) in enumerate(e.FOLDS):
            s.protected(root, state)
            masks, ranges = t.partitions(frame, start, end)
            e.require(
                ranges == ref["folds"][fid]["ranges"], "Raw-context partition drift"
            )
            progress(dict(fold=fid + 1, phase="RAW_CONTEXT_INITIAL_FIT"))
            initial = RawContextExpert(state["fitted_manifest"]).fit(
                frame.loc[masks["train"]], out
            )
            epochs = initial.record["selected_epochs"]
            calibration_frame = frame.loc[masks["calibration"]]
            calibration = t.fit_platt(
                initial.predict(calibration_frame).raw_context_probability.to_numpy(),
                calibration_frame.is_win,
            )
            new_meta = initial.predict(frame.loc[masks["meta"]])
            initial_record, initial_checkpoint = (
                initial.record,
                initial.save(out, f"fold_{fid}_initial"),
            )
            del initial
            gc.collect()
            progress(
                dict(
                    fold=fid + 1, phase="RAW_CONTEXT_FINAL_FIT", selected_epochs=epochs
                )
            )
            final = RawContextExpert(state["fitted_manifest"]).fit(
                frame.loc[masks["final_train"]], out, fixed_epochs=epochs
            )
            new_validation = final.predict(frame.loc[masks["validation"]])
            final_record, final_checkpoint = (
                final.record,
                final.save(out, f"fold_{fid}_final"),
            )
            del final
            gc.collect()
            matrices = {}
            for phase, new in (("meta", new_meta), ("validation", new_validation)):
                block = base.loc[base.fold_id.eq(fid) & base.phase.eq(phase)].set_index(
                    "row_index"
                )
                old_aux = auxiliary.loc[
                    auxiliary.fold_id.eq(fid) & auxiliary.phase.eq(phase)
                ].set_index("row_index")
                e.require(
                    block.index.equals(new.index)
                    and old_aux.index.equals(new.index)
                    and new.index.equals(frame.index[masks[phase]]),
                    "Raw-context expert row mismatch",
                )
                for old in (block, old_aux):
                    pd.testing.assert_frame_equal(
                        old[e.KEYS + ["race_date", "field_size"]],
                        frame.loc[new.index, e.KEYS + ["race_date", "field_size"]],
                        check_names=False,
                    )
                new[AUX] = t._apply_calibration(
                    new.raw_context_probability.to_numpy(), calibration
                )
                matrix = block[state["stack_keys"][:-1]].copy()
                matrix[state["stack_keys"][-1]], matrix[AUX] = (
                    old_aux[state["stack_keys"][-1]],
                    new[AUX],
                )
                matrices[phase] = matrix
                payload = frame.loc[
                    new.index, e.KEYS + ["race_date", "field_size"]
                ].copy()
                payload["fold_id"], payload["phase"], payload["row_index"] = (
                    fid,
                    phase,
                    new.index.to_numpy(),
                )
                table = pa.Table.from_pandas(
                    pd.concat([payload, new], axis=1), preserve_index=False
                )
                if writer is None:
                    writer = pq.ParquetWriter(
                        out / "new_expert_outputs.tmp.parquet",
                        table.schema,
                        compression="zstd",
                    )
                writer.write_table(table)
            progress(dict(fold=fid + 1, phase="UNCHANGED_HISTGB_META_FIT"))
            stack = t.disable_internal_holdout(t.stack_pipeline("histgb", 42))
            with threadpool_limits(limits=2):
                stack.fit(
                    matrices["meta"], frame.loc[masks["meta"], "is_win"].astype(int)
                )
                p = t.normalize(
                    frame.loc[masks["validation"]],
                    stack.predict_proba(matrices["validation"])[:, 1],
                )
            validation = frame.loc[masks["validation"]]
            old = frozen.loc[frozen.fold_id.eq(fid), e.KEYS + ["candidate"]].rename(
                columns={"candidate": "baseline"}
            )
            pred = validation[e.KEYS + ["race_date"]].merge(
                old, on=e.KEYS, how="left", validate="one_to_one"
            )
            e.require(
                len(pred) == len(old) and pred.baseline.notna().all(),
                "Raw-context baseline mismatch",
            )
            pred["candidate"], pred["fold_id"] = p, fid
            state["folds"].append(
                dict(
                    fold=fid,
                    ranges=ranges,
                    initial=initial_record,
                    final=final_record,
                    initial_checkpoint=initial_checkpoint,
                    final_checkpoint=final_checkpoint,
                    calibration=calibration,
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
        (out / "new_expert_outputs.tmp.parquet").replace(
            out / "new_expert_outputs.parquet"
        )
        state["new_expert_output_binding"] = e.record(
            out / "new_expert_outputs.parquet"
        )
        pred = pd.concat(predictions, ignore_index=True)
        e.require(
            len(pred) == 409028
            and pred.race_id.nunique() == 29200
            and not pred.duplicated(e.KEYS).any(),
            "Incomplete raw-context evaluation",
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
        for name in (
            "base_output_binding",
            "auxiliary_output_binding",
            "reference_recipe",
            "reference_experiment",
            "reference_verification",
        ):
            e.require(
                e.sha(state[name]["path"]) == state[name]["sha256"],
                "Raw-context reference changed during fit",
            )
        e.save(out / "metrics.json", metrics)
        state.update(
            status="COMPLETE", decision=metrics["decision"], completed_at=e.timestamp()
        )
        e.save(out / "experiment.json", state)
        engine._status(
            out, "COMPLETE", metrics["decision"], decision=metrics["decision"]
        )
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
