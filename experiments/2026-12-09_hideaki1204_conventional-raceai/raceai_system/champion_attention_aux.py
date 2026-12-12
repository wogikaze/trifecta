"""One authorized historical raw-input self-attention auxiliary."""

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
from torch import nn

from raceai_system import champion_exploration as e
from raceai_system import champion_meta_history as h
from raceai_system import champion_raw_context as raw
from raceai_system import champion_search as s
from raceai_system import champion_speed_context as c
from raceai_system import champion_transfer as t
from raceai_system import full_history_pl as engine
from raceai_system import race_context_pl as context
from raceai_system.champion_historical import CUTOFF

EXPERIMENT = "champion_raw_self_attention_aux_pit93_v1"
REFERENCE = "research/active/champion_graded_rank_aux_pit93_v1"
AUX = "aux_raw_self_attention_pl"
AUTHORIZATION = "request_user_input_async/call_c9c1536cc8a1433488727de9d8131069/0"
ARCHITECTURE = dict(
    blocks=1,
    width=64,
    heads=4,
    feedforward_width=256,
    dropout=0.1,
    activation="gelu",
    norm_first=False,
    positional_encoding=False,
)


class AttentionNetwork(context.DeepSetsContextPLNetwork):
    """Keep the existing per-horse encoder; replace mean gating with attention."""

    def __init__(self, numeric_count, category_sizes):
        super().__init__(numeric_count, category_sizes)
        del self.context_gate
        self.opponent_attention = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=4,
            dim_feedforward=256,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )

    def forward_race(self, numeric, categorical, valid):
        if (
            numeric.ndim != 3
            or categorical.ndim != 3
            or valid.ndim != 2
            or numeric.shape[:2] != valid.shape
            or categorical.shape[:2] != valid.shape
            or valid.dtype != torch.bool
            or not valid.any(dim=1).all()
        ):
            raise ValueError("Invalid attention race mask or shape")
        # Padded entries cannot contribute as keys, values or input poison.
        mask = ~valid.unsqueeze(-1)
        encoded = self._encode(
            numeric.masked_fill(mask, 0), categorical.masked_fill(mask, 0)
        )
        related = self.opponent_attention(encoded, src_key_padding_mask=~valid)
        return self.utility_head(related).squeeze(-1).masked_fill(~valid, 0)


def new_model(cache):
    vocab = cache.manifest["statistics"]["categorical_vocabularies"]
    return AttentionNetwork(
        cache.numeric.shape[1],
        [len(vocab[key]) for key in cache.manifest["categorical_columns"]],
    )


class AttentionExpert(raw.RawContextExpert):
    def fit(self, frame, output, *, fixed_epochs=None):
        torch.set_num_threads(2)
        dates = pd.to_datetime(frame.race_date)
        history, selection = [], {}
        if fixed_epochs is None:
            days = pd.Index(dates.unique()).sort_values()
            e.require(len(days) >= 5, "Insufficient attention training dates")
            boundary = days[int(len(days) * 0.8)]
            before = dates.lt(boundary)
            prep = raw.preprocessing(frame.loc[before], self.manifest)
            cache, _ = raw.pack(frame, self.manifest, prep, labels=True)
            cutoff = np.datetime64(boundary.date(), "D").astype(np.int64)
            train, heldout = (
                np.flatnonzero(cache.dates < cutoff),
                np.flatnonzero(cache.dates >= cutoff),
            )
            e.require(
                len(train) > 0 and len(heldout) > 0, "Empty attention inner split"
            )
            _, epochs, history, device = engine._fit_validation(
                cache,
                train,
                heldout,
                42,
                "cpu",
                output,
                self.max_epochs,
                self.patience,
                model_factory=new_model,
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
            e.require(
                isinstance(fixed_epochs, int), "Attention epochs must be an integer"
            )
            epochs = fixed_epochs
        e.require(1 <= epochs <= self.max_epochs, "Invalid fixed attention epochs")
        self.prep = raw.preprocessing(frame, self.manifest)
        cache, _ = raw.pack(frame, self.manifest, self.prep, labels=True)
        self.model, device = engine._fit_fixed(
            cache,
            np.arange(len(cache.dates)),
            42,
            "cpu",
            epochs,
            output,
            model_factory=new_model,
        )
        self.model.eval()
        e.require(
            device == "cpu" and next(self.model.parameters()).device.type == "cpu",
            "Attention model left CPU",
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
            architecture=ARCHITECTURE,
            outer_labels_used=False,
        )
        return self

    def predict(self, frame):
        return (
            super()
            .predict(frame)
            .rename(
                columns={
                    "raw_context_score": "attention_score",
                    "raw_context_probability": "attention_probability",
                }
            )
        )

    @classmethod
    def load(cls, binding):
        for item in binding.values():
            e.require(
                e.sha(item["path"]) == item["sha256"], "Attention checkpoint drift"
            )
        payload = torch.load(
            binding["model"]["path"], map_location="cpu", weights_only=True
        )
        fitted = cls(payload["schema"])
        fitted.prep = joblib.load(binding["preprocessor"]["path"])
        record = payload["record"]
        e.require(
            record["architecture"] == ARCHITECTURE, "Attention architecture drift"
        )
        fitted.model = AttentionNetwork(
            record["numeric_count"], record["category_sizes"]
        )
        fitted.model.load_state_dict(payload["state_dict"])
        fitted.model.eval()
        fitted.fit_end, fitted.record = pd.Timestamp(payload["fit_end"]), record
        return fitted


def prepare(root):
    out = root / "research/active" / EXPERIMENT
    e.require(not out.exists(), "Experiment exists; do not overwrite or rerun")
    ref, recipe, _ = h.read_reference(root)
    s.protected(root, ref)
    hp = dict(engine.HYPERPARAMETERS)
    e.require(
        hp["max_epochs"] == 60 and hp["patience"] == 8 and hp["batch_races"] == 512,
        "Existing neural policy changed",
    )
    manifest = ref["fitted_manifest"]
    e.require(len(manifest["feature_columns"]) == 93, "Unexpected raw input schema")
    state = dict(
        experiment_id=EXPERIMENT,
        status="PREPARED",
        created_at=e.timestamp(),
        authorization="Human approved one separate self-attention experiment; preserve old DROP decisions",
        authorization_item=AUTHORIZATION,
        hypothesis="Runner-specific attention to each opponent may capture relationships lost by a shared mean context gate",
        changed_element="One raw93 self-attention PL auxiliary appended to unchanged44 and identical HistGB",
        hypothesis_family="AUTHORIZED_RUNNER_SPECIFIC_OPPONENT_ATTENTION",
        family_attempt=1,
        parameter_search=False,
        architecture=ARCHITECTURE,
        reference_experiment=e.record(root / REFERENCE / "experiment.json"),
        reference_recipe=e.record(root / REFERENCE / "candidate_recipe.json"),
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
            **{
                Path(module.__file__).name: e.record(Path(module.__file__))
                for module in (
                    raw,
                    h,
                    raw.adapter,
                    engine,
                    context,
                    raw.adapter.plackett_luce,
                )
            },
        },
        neural_contract=dict(
            architecture=ARCHITECTURE,
            hyperparameters=hp,
            per_horse_encoder="Existing category embeddings, 256/64 GELU encoder, dropout .1 and utility head",
            attention="One PyTorch TransformerEncoderLayer, padding-mask keys, no positional encoding, no mean gate",
            reference="https://proceedings.mlr.press/v97/lee19d.html",
            note="Attention-inspired equivariant encoder, not an exact reproduction of the full Set Transformer",
            seed=42,
            device="cpu",
            torch_threads=2,
            torch_version=str(torch.__version__),
            preprocessing="Reuse training-only numeric median/indicators/scaling and category vocabularies",
            selection="Last20% unique initial base dates only; refit initial and final for selected epochs",
            calibration="Existing WIN Platt on strictly later original calibration dates; fixed T1 race softmax",
            integration="One newly trained expert plus unchanged44 and unchanged meta dates/HistGB",
            rejected_models_weights_forecasts_reused=False,
            outer_selection=False,
        ),
        diagnosis=dict(
            role="POSTHOC_EXPOSED_DIAGNOSTIC_NOT_AN_ACCURACY_CEILING_OR_MODEL",
            races=29200,
            channels=44,
            available_channels_per_race=8,
            baseline_hits=8026,
            oracle_any_expert_top1=11829,
            baseline_wrong_expert_correct=3907,
            no_expert_top1_correct=17371,
            all_agree_races=12900,
            all_agree_wrong=8704,
            note="Outcome-assisted upper bound for choosing existing expert top1 choices only; never a deployable forecast or a bound on all learning",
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
        limitations=ref["limitations"],
        original_experts_refitted=False,
        code_commit=subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip(),
        stop_rule="One authorized fixed attention package; no width/head/block/loss/seed/lr/epoch-cap/feature/calibration/temperature/mixture/threshold rescue",
    )
    s.protected(root, state)
    out.mkdir(parents=True)
    e.save(out / "experiment.json", state)
    return state


def run(root):
    import psutil

    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(2)
    out = root / "research/active" / EXPERIMENT
    state = e.read(out / "experiment.json")
    e.require(
        state["status"] == "PREPARED" and state["authorization_item"] == AUTHORIZATION,
        "Attention trial is not prepared or already ran",
    )
    s.protected(root, state)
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
            "Raw clock input drift",
        )
        frame = frame.merge(
            clock,
            on=e.KEYS + ["race_date"],
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        e.require(frame._merge.eq("both").all(), "Raw clock alignment failed")
        frame = frame.drop(columns="_merge")
        del history, clock
        gc.collect()
        base = pd.read_parquet(state["base_output_binding"]["path"])
        auxiliary = pd.read_parquet(state["auxiliary_output_binding"]["path"])
        frozen = pd.read_parquet(state["baseline_prediction"]["path"])
        ref = e.read(state["reference_experiment"]["path"])
        parent = e.read(ref["cache_experiment"]["path"])
        h.qualify_metadata(base, auxiliary, frame, ref, parent)
        predictions = []
        for fid, (start, end) in enumerate(e.FOLDS):
            s.protected(root, state)
            masks, ranges = t.partitions(frame, start, end)
            e.require(ranges == ref["folds"][fid]["ranges"], "Attention calendar drift")
            progress(dict(fold=fid + 1, phase="ATTENTION_INITIAL_FIT"))
            initial = AttentionExpert(state["fitted_manifest"]).fit(
                frame.loc[masks["train"]], out
            )
            epochs = initial.record["selected_epochs"]
            calibration_frame = frame.loc[masks["calibration"]]
            calibration = t.fit_platt(
                initial.predict(calibration_frame).attention_probability.to_numpy(),
                calibration_frame.is_win,
            )
            new_meta = initial.predict(frame.loc[masks["meta"]])
            initial_record = initial.record
            initial_checkpoint = initial.save(out, f"fold_{fid}_initial")
            del initial
            gc.collect()
            progress(
                dict(fold=fid + 1, phase="ATTENTION_FINAL_FIT", selected_epochs=epochs)
            )
            final = AttentionExpert(state["fitted_manifest"]).fit(
                frame.loc[masks["final_train"]], out, fixed_epochs=epochs
            )
            new_validation = final.predict(frame.loc[masks["validation"]])
            final_record = final.record
            final_checkpoint = final.save(out, f"fold_{fid}_final")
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
                    "Attention output row drift",
                )
                new[AUX] = t._apply_calibration(
                    new.attention_probability.to_numpy(), calibration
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
            path = out / f"fold_{fid}_stack.joblib"
            temporary = path.with_suffix(".tmp.joblib")
            joblib.dump(stack, temporary)
            temporary.replace(path)
            validation = frame.loc[masks["validation"]]
            old = frozen.loc[frozen.fold_id.eq(fid), e.KEYS + ["candidate"]].rename(
                columns={"candidate": "baseline"}
            )
            pred = validation[e.KEYS + ["race_date"]].merge(
                old, on=e.KEYS, how="left", validate="one_to_one"
            )
            e.require(
                len(pred) == len(old) and pred.baseline.notna().all(),
                "Attention reference mismatch",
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
                    stack_checkpoint=e.record(path),
                    calibration=calibration,
                    matrices={
                        key: h.indexed_digest(value) for key, value in matrices.items()
                    },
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
            "Incomplete attention evaluation",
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
                "Reference changed during attention fit",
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
    parser.add_argument("--stage", choices=("prepare", "evaluate"), required=True)
    arguments = parser.parse_args()
    root = arguments.root.resolve()
    prepare(root) if arguments.stage == "prepare" else run(root)
