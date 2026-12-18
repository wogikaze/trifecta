"""Fixed existing DeepSets/PL meta model on bound historical expert outputs."""

from __future__ import annotations

import argparse
import gc
import os
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from raceai_system import champion_exploration as e
from raceai_system import champion_search as s
from raceai_system import champion_transfer as t
from raceai_system import full_history_pl as engine
from raceai_system import plackett_luce
from raceai_system import race_context_pl as context
from raceai_system.champion_historical import CUTOFF

EXPERIMENT = "champion_deepsets_meta_pit93_v1"
REFERENCE = "research/active/champion_graded_rank_aux_pit93_v1"


def preprocessor():
    return t.stack_pipeline("logistic", 42)[:-1]


def pack(x, metadata, preprocessing, finish=None):
    block = metadata.loc[x.index, e.KEYS + ["race_date", "field_size"]].copy()
    e.require(
        x.index.is_unique
        and not block.duplicated(e.KEYS).any()
        and not block.duplicated(["race_id", "umaban"]).any(),
        "Duplicate neural query identity",
    )
    dates = pd.to_datetime(block.race_date, errors="coerce")
    e.require(
        dates.notna().all()
        and dates.lt(CUTOFF).all()
        and dates.groupby(block.race_id).nunique().eq(1).all(),
        "Invalid neural query dates",
    )
    count = block.groupby("race_id").race_id.transform("size")
    e.require(
        count.ge(3).all() and count.eq(block.field_size).all(),
        "Incomplete neural query",
    )
    e.require(
        not {"finish_position", "is_win", "row_num"}.intersection(x.columns),
        "Outcome in neural input",
    )
    block = block.sort_values(["race_id", "umaban"], kind="stable")
    numeric = np.ascontiguousarray(
        preprocessing.transform(x.loc[block.index]), dtype=np.float32
    )
    e.require(np.isfinite(numeric).all(), "Nonfinite neural matrix")
    lengths = block.groupby("race_id", sort=False).size().to_numpy()
    offsets = np.r_[0, np.cumsum(lengths)].astype(np.int64)
    top3 = np.zeros((len(lengths), 3), dtype=np.int16)
    if finish is not None:
        e.require(finish.index.equals(x.index), "Neural labels misaligned")
        values = finish.loc[block.index].to_numpy()
        for number, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
            for place in (1, 2, 3):
                positions = np.flatnonzero(values[start:end] == place)
                e.require(len(positions) == 1, "Ambiguous neural training top3")
                top3[number, place - 1] = positions[0]
    day = (
        block.groupby("race_id", sort=False)
        .race_date.first()
        .to_numpy()
        .astype("datetime64[D]")
        .astype(np.int32)
    )
    cache = engine.FullHistoryCache(
        Path("."),
        {"categorical_columns": [], "statistics": {"categorical_vocabularies": {}}},
        numeric,
        np.zeros((len(block), 0), dtype=np.int64),
        offsets,
        day,
        top3,
        {},
    )
    return cache, block.index


def new_model(cache):
    return context.DeepSetsContextPLNetwork(cache.numeric.shape[1], [])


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
            valid = np.zeros((len(batch), width), dtype=bool)
            for row, (race, length) in enumerate(zip(batch, lengths)):
                numeric[row, :length] = cache.numeric[
                    cache.offsets[race] : cache.offsets[race + 1]
                ]
                valid[row, :length] = True
            values = engine._model_utilities(
                model,
                torch.from_numpy(numeric),
                torch.empty((len(batch), width, 0), dtype=torch.long),
                torch.from_numpy(valid),
            ).numpy()
            for row, (race, length) in enumerate(zip(batch, lengths)):
                result[cache.offsets[race] : cache.offsets[race + 1]] = values[
                    row, :length
                ]
    e.require(np.isfinite(result).all(), "Nonfinite neural utilities")
    return result


class ContextMeta:
    def __init__(self, keys, max_epochs=60, patience=8):
        self.keys = list(keys)
        self.max_epochs, self.patience = max_epochs, patience

    def fit(self, x, metadata, finish, output):
        torch.set_num_threads(2)
        e.require(
            list(x) == self.keys and x.index.equals(finish.index),
            "Unexpected neural meta schema",
        )
        dates = pd.to_datetime(metadata.loc[x.index, "race_date"])
        days = pd.Index(dates.unique()).sort_values()
        e.require(len(days) >= 5, "Insufficient meta dates for inner holdout")
        boundary = days[int(len(days) * 0.8)]
        train = dates.lt(boundary)
        inner_preprocessing = preprocessor().fit(x.loc[train])
        inner, order = pack(x, metadata, inner_preprocessing, finish)
        cutoff = np.datetime64(boundary.date(), "D").astype(np.int64)
        train_races, heldout_races = (
            np.flatnonzero(inner.dates < cutoff),
            np.flatnonzero(inner.dates >= cutoff),
        )
        e.require(
            len(train_races) > 0 and len(heldout_races) > 0,
            "Empty inner date partition",
        )
        _, epochs, history, device = engine._fit_validation(
            inner,
            train_races,
            heldout_races,
            42,
            "cpu",
            output,
            self.max_epochs,
            self.patience,
            model_factory=new_model,
        )
        e.require(
            device == "cpu" and 1 <= epochs <= self.max_epochs,
            "Unexpected neural fit policy",
        )
        self.preprocessing = preprocessor().fit(x)
        final, _ = pack(x, metadata, self.preprocessing, finish)
        self.model, device = engine._fit_fixed(
            final,
            np.arange(len(final.dates)),
            42,
            "cpu",
            epochs,
            output,
            model_factory=new_model,
        )
        self.model.eval()
        e.require(
            next(self.model.parameters()).device.type == "cpu", "Neural model left CPU"
        )
        self.fit_end = dates.max()
        self.record = dict(
            rows=len(x),
            races=len(final.dates),
            date_min=str(dates.min().date()),
            date_max=str(self.fit_end.date()),
            inner_train_date_min=str(dates.loc[train].min().date()),
            inner_train_date_max=str(dates.loc[train].max().date()),
            inner_holdout_date_min=str(dates.loc[~train].min().date()),
            inner_holdout_date_max=str(dates.loc[~train].max().date()),
            inner_train_races=len(train_races),
            inner_holdout_races=len(heldout_races),
            selected_epochs=int(epochs),
            history=history,
            numeric_count=final.numeric.shape[1],
            device=device,
            context_gate_weight_norm=float(
                self.model.context_gate.weight.detach().norm()
            ),
            outer_labels_used=False,
        )
        return self

    def predict(self, x, metadata):
        e.require(list(x) == self.keys, "Unexpected neural inference schema")
        e.require(
            self.fit_end < pd.to_datetime(metadata.loc[x.index, "race_date"]).min(),
            "Neural inference overlaps fit dates",
        )
        cache, order = pack(x, metadata, self.preprocessing)
        score = (
            pd.Series(utilities(self.model, cache), index=order)
            .reindex(x.index)
            .to_numpy()
        )
        probability = e._softmax_by_race(metadata.loc[x.index], score, temperature=1.0)
        return t.normalize(metadata.loc[x.index], probability), score

    def save(self, output, fold):
        model_path, prep_path = (
            output / f"fold_{fold}.pt",
            output / f"fold_{fold}.joblib",
        )
        temporary = model_path.with_suffix(".tmp.pt")
        torch.save(
            dict(
                state_dict=self.model.state_dict(),
                keys=self.keys,
                numeric_count=self.record["numeric_count"],
                fit_end=self.fit_end.isoformat(),
                record=self.record,
            ),
            temporary,
        )
        temporary.replace(model_path)
        temporary = prep_path.with_suffix(".tmp.joblib")
        joblib.dump(self.preprocessing, temporary)
        temporary.replace(prep_path)
        return dict(model=e.record(model_path), preprocessor=e.record(prep_path))

    @classmethod
    def load(cls, binding):
        for item in binding.values():
            e.require(
                e.sha(item["path"]) == item["sha256"], "Neural checkpoint changed"
            )
        payload = torch.load(
            binding["model"]["path"], map_location="cpu", weights_only=True
        )
        fitted = cls(payload["keys"])
        fitted.preprocessing = joblib.load(binding["preprocessor"]["path"])
        fitted.model = context.DeepSetsContextPLNetwork(payload["numeric_count"], [])
        fitted.model.load_state_dict(payload["state_dict"])
        fitted.model.eval()
        fitted.fit_end, fitted.record = (
            pd.Timestamp(payload["fit_end"]),
            payload["record"],
        )
        e.require(
            fitted.preprocessing.feature_names_in_.tolist() == fitted.keys,
            "Checkpoint preprocessing schema drift",
        )
        return fitted


def prepare(root):
    out = root / "research/active" / EXPERIMENT
    e.require(not out.exists(), "Experiment exists; do not rerun or overwrite")
    recipe = e.read(root / REFERENCE / "candidate_recipe.json")
    ref = e.read(root / REFERENCE / "experiment.json")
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
            "Reference changed: " + name,
        )
    e.require(
        len(recipe["candidate_stack"]["feature_keys"]) == 44, "Unexpected graded stack"
    )
    hp = dict(engine.HYPERPARAMETERS)
    e.require(
        hp["max_epochs"] == 60 and hp["patience"] == 8 and hp["batch_races"] == 512,
        "Existing neural training policy changed",
    )
    state = dict(
        experiment_id=EXPERIMENT,
        status="PREPARED",
        created_at=e.timestamp(),
        authorization="Continue historical-only simulation accuracy goal; no purchase analysis",
        hypothesis="A permutation-equivariant joint race model can learn opponent-dependent interactions between fixed expert predictions beyond the row-wise HistGB stack",
        changed_element="Final meta-model/loss package only: existing DeepSetsContextPLNetwork and censored-top3 PL engine instead of binary HistGB",
        hypothesis_family="JOINT_DEEPSETS_META_MODEL",
        family_attempt=1,
        parameter_search=False,
        baseline="Verified graded auxiliary historical KEEP, not actual Production replay",
        reference_recipe=e.record(root / REFERENCE / "candidate_recipe.json"),
        reference_experiment=e.record(root / REFERENCE / "experiment.json"),
        reference_verification=e.record(root / REFERENCE / "verification.json"),
        baseline_prediction=recipe["prediction_binding"],
        base_output_binding=recipe["base_output_binding"],
        auxiliary_output_binding=recipe["auxiliary_output_binding"],
        feature_binding=recipe["feature_binding"],
        label_binding=recipe["label_binding"],
        track_a_frozen=ref["track_a_frozen"],
        stack_keys=recipe["candidate_stack"]["feature_keys"],
        source_bindings={
            **recipe["source_bindings"],
            Path(__file__).name: e.record(Path(__file__)),
            "full_history_pl.py": e.record(Path(engine.__file__)),
            "race_context_pl.py": e.record(Path(context.__file__)),
            "plackett_luce.py": e.record(Path(plackett_luce.__file__)),
        },
        neural_contract=dict(
            architecture="Unchanged DeepSetsContextPLNetwork; 256/64 GELU, dropout=.1, zero-initialized masked-mean 64x64 context gate, no categorical embeddings",
            input="The same 44 original and graded expert outputs, not 93 raw variables or rejected candidate forecasts",
            preprocessing="Existing logistic-stack median imputation with missing indicators and keep_empty_features, then StandardScaler; fitted on each exact training subset only",
            hyperparameters=hp,
            seed=42,
            device="cpu",
            torch_threads=2,
            torch_version=str(torch.__version__),
            epoch_selection="Latest 20% of unique meta dates is inner holdout; existing patience/max-epoch policy; refit on all earlier meta races for selected epochs",
            outer_evaluation_used_for_selection=False,
            legacy_cache_and_date_selectors_used=False,
            probability="Fixed T=1 per-race softmax followed by unchanged historical clipping/normalization",
            attribution="Architecture and its existing PL objective are one model package; no claim of isolating either component's causal effect",
            dependency_note="Existing race_context_pl.py has pre-existing user changes; it is not edited or included in this commit and is SHA-bound for this trial",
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
        prior_validation_exposure=31,
        limitations=ref["limitations"],
        code_commit=subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip(),
        stop_rule="One fixed DeepSets meta trial only; no architecture/width/dropout/loss/seed/learning-rate/temperature scan, no dropped clock-state or other feature combination",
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

    def progress(value):
        state["progress"] = dict(updated_at=e.timestamp(), **value)
        e.save(out / "experiment.json", state)
        print(state["progress"], flush=True)

    try:
        frame = t.load(state)
        base = pd.read_parquet(state["base_output_binding"]["path"])
        auxiliary = pd.read_parquet(state["auxiliary_output_binding"]["path"])
        frozen = pd.read_parquet(state["baseline_prediction"]["path"])
        ref = e.read(state["reference_experiment"]["path"])
        predictions = []
        for fid, (start, end) in enumerate(e.FOLDS):
            s.protected(root, state)
            masks, ranges = t.partitions(frame, start, end)
            e.require(
                ranges == ref["folds"][fid]["ranges"],
                "Original calendar partition drift",
            )
            matrices = {}
            for phase in ("meta", "validation"):
                block = base.loc[base.fold_id.eq(fid) & base.phase.eq(phase)].set_index(
                    "row_index"
                )
                added = auxiliary.loc[
                    auxiliary.fold_id.eq(fid) & auxiliary.phase.eq(phase)
                ].set_index("row_index")
                e.require(
                    block.index.equals(added.index)
                    and block.index.equals(frame.index[masks[phase]]),
                    "Expert query alignment drift",
                )
                for part in (block, added):
                    pd.testing.assert_frame_equal(
                        part[e.KEYS + ["race_date", "field_size"]],
                        frame.loc[part.index, e.KEYS + ["race_date", "field_size"]],
                        check_names=False,
                    )
                matrix = block[state["stack_keys"][:-1]].copy()
                matrix[state["stack_keys"][-1]] = added[state["stack_keys"][-1]]
                matrices[phase] = matrix
            progress(dict(fold=fid + 1, phase="NEURAL_META_FIT"))
            model = ContextMeta(state["stack_keys"]).fit(
                matrices["meta"],
                frame,
                frame.loc[masks["meta"], "finish_position"],
                out,
            )
            p, score = model.predict(matrices["validation"], frame)
            checkpoint = model.save(out, fid)
            validation = frame.loc[masks["validation"]]
            original = frozen.loc[
                frozen.fold_id.eq(fid), e.KEYS + ["candidate"]
            ].rename(columns={"candidate": "baseline"})
            pred = validation[e.KEYS + ["race_date"]].merge(
                original, on=e.KEYS, how="left", validate="one_to_one"
            )
            e.require(
                len(pred) == len(original) and pred.baseline.notna().all(),
                "Frozen graded baseline alignment failed",
            )
            pred["candidate"], pred["candidate_utility"], pred["fold_id"] = (
                p,
                score,
                fid,
            )
            state["folds"].append(
                dict(
                    fold=fid,
                    ranges=ranges,
                    training=model.record,
                    checkpoint=checkpoint,
                    **{
                        arm: e.race_metrics(validation, pred[arm])
                        for arm in ("baseline", "candidate")
                    },
                )
            )
            predictions.append(pred)
            progress(dict(fold=fid + 1, phase="FOLD_COMPLETE"))
            del model
            gc.collect()
        pred = pd.concat(predictions, ignore_index=True)
        e.require(
            len(pred) == 409028
            and pred.race_id.nunique() == 29200
            and not pred.duplicated(e.KEYS).any(),
            "Incomplete neural evaluation",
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
                "Neural reference changed during fit",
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
    run(parser.parse_args().root.resolve())
