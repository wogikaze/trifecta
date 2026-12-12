"""Prior-day Gaussian skill beliefs from the existing complete historical cohort."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import trueskill
from scipy.special import ndtr, ndtri
from trueskill.backends import pdf

from raceai_system import champion_exploration as e
from raceai_system import champion_graded_aux as g
from raceai_system import champion_meta_history as history
from raceai_system import champion_search as s
from raceai_system import champion_speed_context as c
from raceai_system import champion_transfer as t
from raceai_system.champion_historical import CUTOFF

EXPERIMENT = "champion_bayesian_skill_meta_pit93_v1"
REFERENCE = history.REFERENCE
FEATURES = ["belief_skill_mu", "belief_skill_sigma", "belief_skill_field_gap"]
ASOF = "belief_information_end_date"
PARAMETERS = dict(
    mu=trueskill.MU,
    sigma=trueskill.SIGMA,
    beta=trueskill.BETA,
    tau=trueskill.TAU,
    draw_probability=trueskill.DRAW_PROBABILITY,
)


def environment():
    e.require(trueskill.__version__ == "0.4.5", "Pinned TrueSkill version required")
    return trueskill.TrueSkill(**PARAMETERS, backend=(ndtr, pdf, ndtri))


def belief_features(frame, progress=None):
    progress = progress or (lambda value: None)
    columns = e.KEYS + ["race_date", "field_size", "finish_position"]
    data = frame[columns].copy()
    g.validate_races(data, labels=True)
    dates = pd.to_datetime(data.race_date)
    e.require(dates.eq(dates.dt.normalize()).all(), "Intraday skill source date")
    e.require(
        data.horse_id.notna().all()
        and data.horse_id.astype(str).str.strip().ne("").all(),
        "Missing skill identity",
    )
    e.require(
        not data.duplicated(["race_id", "horse_id"]).any()
        and not data.duplicated(["race_date", "horse_id"]).any(),
        "Repeated skill identity in race/day",
    )
    finish = pd.to_numeric(data.finish_position, errors="coerce")
    e.require(
        np.isfinite(finish).all()
        and finish.ge(1).all()
        and finish.le(data.field_size).all()
        and finish.mod(1).eq(0).all(),
        "Invalid full-ranking skill outcome",
    )
    data["finish_position"] = finish.astype(int)
    data["_row"] = np.arange(len(data))
    ordered = data.sort_values(["race_date", "race_id", "umaban"], kind="stable")
    env = environment()
    states = {}
    mu, sigma = np.empty(len(data)), np.empty(len(data))
    asof = np.full(len(data), np.datetime64("NaT"), dtype="datetime64[ns]")
    last_day = pd.NaT
    cold_rows = updated_races = 0
    day_count = ordered.race_date.nunique()
    for number, (day, today) in enumerate(ordered.groupby("race_date", sort=False)):
        positions = today._row.to_numpy(int)
        prior = [
            states[horse] if horse in states else env.create_rating()
            for horse in today.horse_id
        ]
        mu[positions] = [float(rating.mu) for rating in prior]
        sigma[positions] = [float(rating.sigma) for rating in prior]
        cold_rows += sum(horse not in states for horse in today.horse_id)
        if pd.notna(last_day):
            e.require(last_day < day, "Same-day skill outcome leakage")
            asof[positions] = last_day.to_datetime64()
        # Every target on this date is emitted before any result on this date updates a belief.
        for _, race in today.groupby("race_id", sort=False):
            horses = race.horse_id.tolist()
            groups = [
                (states[horse] if horse in states else env.create_rating(),)
                for horse in horses
            ]
            updated = env.rate(
                groups, ranks=race.finish_position.to_numpy(int) - 1, min_delta=0.0001
            )
            for horse, (rating,) in zip(horses, updated):
                e.require(
                    np.isfinite(rating.mu)
                    and np.isfinite(rating.sigma)
                    and rating.sigma > 0,
                    "Nonfinite skill update",
                )
                states[horse] = rating
            updated_races += 1
        last_day = day
        if number % 100 == 0 or number + 1 == day_count:
            progress(
                dict(
                    phase="SKILL_BELIEF_FEATURES",
                    day=number + 1,
                    days=int(day_count),
                    date=str(day.date()),
                    races=updated_races,
                    horses=len(states),
                )
            )
    result = data[e.KEYS + ["race_date"]].copy().reset_index(drop=True)
    result[FEATURES[0]], result[FEATURES[1]] = mu, sigma
    result[FEATURES[2]] = mu - pd.Series(mu).groupby(
        result.race_id, sort=False
    ).transform("mean")
    result[ASOF] = asof
    observed = result[ASOF].notna()
    e.require(
        result.loc[observed, ASOF].lt(result.loc[observed, "race_date"]).all(),
        "Skill belief PIT failure",
    )
    e.require(
        np.isfinite(result[FEATURES].to_numpy()).all()
        and result[FEATURES[1]].gt(0).all(),
        "Invalid skill features",
    )
    result.attrs["quality"] = dict(
        rows=len(data),
        races=updated_races,
        race_days=int(day_count),
        horses=len(states),
        cold_history_rows=int(cold_rows),
        skipped_history_races=0,
        duplicate_horse_day_rows=0,
        same_day_violations=0,
        future_violations=0,
    )
    return result


def prepare(root):
    out = root / "research/active" / EXPERIMENT
    e.require(not out.exists(), "Experiment exists; never rerun or overwrite")
    ref, recipe, _ = history.read_reference(root)
    library = Path(trueskill.__file__).parent
    bindings = {
        **recipe["source_bindings"],
        Path(history.__file__).name: e.record(Path(history.__file__)),
        Path(__file__).name: e.record(Path(__file__)),
    }
    bindings.update(
        {
            "trueskill/" + path.name: e.record(path)
            for path in sorted(library.glob("*.py"))
        }
    )
    state = dict(
        experiment_id=EXPERIMENT,
        status="PREPARED",
        created_at=e.timestamp(),
        authorization="Continue historical-only simulation accuracy goal; no purchase analysis",
        hypothesis="Opponent-conditioned Gaussian skill mean and uncertainty add information beyond existing raw-form and expert forecasts",
        changed_element="Three strictly prior-day TrueSkill belief inputs appended to unchanged44 and fixed HistGB; no base refitting or new outcome forecast head",
        hypothesis_family="GAUSSIAN_FULL_RANKING_SKILL_BELIEFS",
        family_attempt=1,
        parameter_search=False,
        reference_experiment=e.record(root / REFERENCE / "experiment.json"),
        reference_recipe=e.record(root / REFERENCE / "candidate_recipe.json"),
        reference_verification=e.record(root / REFERENCE / "verification.json"),
        baseline_prediction=recipe["prediction_binding"],
        base_output_binding=recipe["base_output_binding"],
        auxiliary_output_binding=recipe["auxiliary_output_binding"],
        feature_binding=recipe["feature_binding"],
        label_binding=recipe["label_binding"],
        stack_keys=recipe["candidate_stack"]["feature_keys"],
        candidate_stack_keys=recipe["candidate_stack"]["feature_keys"] + FEATURES,
        source_bindings=bindings,
        track_a_frozen=ref["track_a_frozen"],
        skill_contract=dict(
            parameters=PARAMETERS,
            convergence_min_delta=0.0001,
            version=trueskill.__version__,
            scipy_version=scipy.__version__,
            backend="scipy.special.ndtr / unchanged trueskill.backends.pdf / scipy.special.ndtri; no hand-rolled rating inference",
            original_sdist_sha256="9D62B48D2428369D712BD9BECFF9F9A2CAA325E1A2AB5F9392D34BFF757867BB",
            updates="One full-field TrueSkill rate call per historical race, horse as one-member team; tied ranks retained; default prior/dynamics/draw settings",
            timing="Emit every target day from earlier completed days only, then update that entire day; conservative global information-end date is strictly earlier",
            features=FEATURES,
            cold_start="Library prior, not certified debut; no history before the existing 2008 cohort is invented",
            prequential_scope="Earlier evaluation-day results may update later-day features, as with existing prior-result form; final HistGB never fits its current outer labels",
            distinction="New full-ranking Gaussian belief inference and uncertainty, not a parameter rescue, coefficient reuse or feature mixture from the closed paired-logit SGD trial",
            assumptions="Generic game-derived defaults are fixed and uncalibrated for horses; belief parameters are predictors, not WIN probabilities; no elapsed-calendar-time dynamics added",
        ),
        older_point_estimate=e.record(
            root / "research/active/champion_opponent_strength_pit91_v1/experiment.json"
        ),
        sources=[
            "https://www.microsoft.com/en-us/research/wp-content/uploads/2007/01/NIPS2006_0688.pdf",
            "https://trueskill.readthedocs.io/en/latest/",
            "https://pypi.org/project/trueskill/0.4.5/",
        ],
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
        code_commit=subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip(),
        stop_rule="One default full-ranking Gaussian belief package only; no prior/draw/noise/dynamics/convergence/window/feature/layer/learner scan or rejected-model mixture; no smoothing with future outcomes",
    )
    environment()
    s.protected(root, state)
    out.mkdir(parents=True)
    e.save(out / "experiment.json", state)
    return state


def freeze_features(root):
    import psutil

    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    state = prepare(root)
    out = root / "research/active" / EXPERIMENT
    state.update(
        status="GENERATING_FEATURES",
        worker_pid=os.getpid(),
        feature_started_at=e.timestamp(),
    )

    def progress(value):
        state["progress"] = dict(updated_at=e.timestamp(), **value)
        e.save(out / "experiment.json", state)
        print(state["progress"], flush=True)

    try:
        frame = t.load(state)
        derived = belief_features(frame, progress)
        pd.testing.assert_frame_equal(
            derived[e.KEYS + ["race_date"]], frame[e.KEYS + ["race_date"]]
        )
        temporary = out / "skill_features.tmp.parquet"
        derived.to_parquet(temporary, index=False)
        temporary.replace(out / "skill_features.parquet")
        state.update(
            status="FEATURES_FROZEN",
            features_frozen_before_meta_fits_at=e.timestamp(),
            derived_feature_binding=e.record(out / "skill_features.parquet"),
            derived_feature_content_sha256=c.digest(derived),
            feature_quality=derived.attrs["quality"],
        )
        s.protected(root, state)
        e.save(out / "experiment.json", state)
        print(
            "FEATURES_FROZEN",
            state["derived_feature_content_sha256"],
            state["feature_quality"],
            flush=True,
        )
    except Exception as error:
        state.update(
            status="FAILED",
            error=dict(type=type(error).__name__, message=str(error), at=e.timestamp()),
        )
        e.save(out / "experiment.json", state)
        raise


def evaluate(root):
    import psutil

    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    out = root / "research/active" / EXPERIMENT
    state = e.read(out / "experiment.json")
    e.require(
        state["status"] == "FEATURES_FROZEN"
        and not state["folds"]
        and not list(out.glob("*.joblib"))
        and not (out / "predictions.parquet").exists(),
        "Only one untouched feature-frozen evaluation permitted",
    )
    checked = state.get("feature_preflight", {})
    e.require(
        checked.get("status") == "PASS"
        and checked["feature_sha256"] == state["derived_feature_binding"]["sha256"]
        and checked["content_sha256"] == state["derived_feature_content_sha256"],
        "Independent prior-day feature preflight required",
    )
    s.protected(root, state)
    state.update(
        status="RUNNING_EVALUATION", worker_pid=os.getpid(), started_at=e.timestamp()
    )

    def progress(value):
        state["progress"] = dict(updated_at=e.timestamp(), **value)
        e.save(out / "experiment.json", state)
        print(state["progress"], flush=True)

    try:
        frame = t.load(state)
        derived = pd.read_parquet(state["derived_feature_binding"]["path"])
        e.require(
            c.digest(derived) == state["derived_feature_content_sha256"],
            "Skill feature content drift",
        )
        pd.testing.assert_frame_equal(
            derived[e.KEYS + ["race_date"]], frame[e.KEYS + ["race_date"]]
        )
        frame[FEATURES] = derived[FEATURES]
        ref = e.read(state["reference_experiment"]["path"])
        parent = e.read(ref["cache_experiment"]["path"])
        base = pd.read_parquet(state["base_output_binding"]["path"])
        aux = pd.read_parquet(state["auxiliary_output_binding"]["path"])
        history.qualify_metadata(base, aux, frame, ref, parent)
        keys, expanded = state["stack_keys"], state["candidate_stack_keys"]
        frozen = pd.read_parquet(state["baseline_prediction"]["path"])
        predictions = []
        for fid, (start, end) in enumerate(e.FOLDS):
            s.protected(root, state)
            _, ranges = t.partitions(frame, start, end)
            e.require(
                ranges == ref["folds"][fid]["ranges"], "Skill meta calendar drift"
            )
            matrices = {}
            for phase in ("meta", "validation"):
                mask = base.fold_id.eq(fid) & base.phase.eq(phase)
                block = base.loc[mask].set_index("row_index")
                e.require(
                    history.indexed_digest(block[keys[:-1]])
                    == parent["folds"][fid]["saved_matrices"][phase]["matrix_sha256"],
                    "Original expert matrix changed",
                )
                x = block[keys[:-1]].copy()
                x[keys[-1]] = aux.loc[mask, keys[-1]].to_numpy()
                matrices[phase] = pd.concat([x, frame.loc[x.index, FEATURES]], axis=1)
            progress(dict(fold=fid + 1, phase="SKILL_BELIEF_META_FIT"))
            baseline, _ = history.fit_meta(
                matrices["meta"][keys], matrices["validation"][keys], frame
            )
            candidate, model = history.fit_meta(
                matrices["meta"][expanded], matrices["validation"][expanded], frame
            )
            validation = frame.loc[matrices["validation"].index]
            saved = frozen.loc[frozen.fold_id.eq(fid), e.KEYS + ["candidate"]]
            aligned = validation[e.KEYS].merge(
                saved, on=e.KEYS, how="left", validate="one_to_one"
            )
            error = float(np.abs(baseline - aligned.candidate.to_numpy()).max())
            e.require(
                len(aligned) == len(saved) and error < 1e-12,
                "Skill meta reference failed to reproduce",
            )
            values = dict(baseline=aligned.candidate.to_numpy(), candidate=candidate)
            path = out / f"fold_{fid}_meta.joblib"
            joblib.dump(model, path)
            fold = dict(
                fold=fid,
                ranges=ranges,
                checkpoint=e.record(path),
                reference_probability_max_difference=error,
                matrices={
                    phase: dict(
                        rows=len(matrix),
                        columns=len(matrix.columns),
                        original44_sha256=history.indexed_digest(matrix[keys]),
                        skill3_sha256=history.indexed_digest(matrix[FEATURES]),
                        combined47_sha256=history.indexed_digest(matrix),
                    )
                    for phase, matrix in matrices.items()
                },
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
            "Incomplete skill belief evaluation",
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
        ):
            e.require(
                e.sha(state[name]["path"]) == state[name]["sha256"],
                "Skill source changed during run",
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
    parser.add_argument("--stage", choices=["features", "evaluate"], required=True)
    args = parser.parse_args()
    (freeze_features if args.stage == "features" else evaluate)(args.root.resolve())
