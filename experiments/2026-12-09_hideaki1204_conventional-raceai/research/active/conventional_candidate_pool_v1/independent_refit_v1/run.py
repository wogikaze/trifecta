"""Fresh historical reproduction of the frozen candidate pool.
Only prior artifact metadata, cohort keys and qualified feature matrices are reused.
All forecast columns and learned coefficients are generated in this directory.
"""

import gc
import hashlib
import importlib.util
import json
import os
import sys
import time  # noqa: F401
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

D = Path(__file__).resolve().parent
P = D.parent
B = P.parent
R = B.parents[1]
sys.path.insert(0, str(R))


def imp(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(name, x):
    p = D / name
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(x, indent=2, allow_nan=False), encoding="utf-8")
    t.replace(p)


v3 = imp("v3fresh", B / "conventional_historical_learning_v3/run.py")
s = v3.s
K = s.K
e = imp("contextfresh", B / "conventional_context_ensemble_v2/run.py")
deep = imp("deepfresh", B / "conventional_legacy_reuse_v1/deepsets_extension_v1/run.py")
hier = imp("hierfresh", B / "conventional_hierarchical_actors_v1/run.py")
h = hier.h
pool = imp("poolfresh", P / "run.py")
from raceai_system import champion_meta_history as meta  # noqa: E402
from raceai_system import champion_skill_belief as skill  # noqa: E402


def sort(a):
    return a.sort_values(["race_date", "race_id", "num"]).reset_index(drop=True)


def scores(a, n):
    return h.measure(a, n)[0]


def qualify(a, cols):
    assert set(cols).isdisjoint(
        K
        + [
            "race_date",
            "finish_position",
            "y",
            "started",
            "is_win",
            "outer_fold",
            "time",
            "pass_first",
            "pass_last",
            "odds",
            "popularity",
            "horse_weight",
        ]
    )
    assert not a.duplicated(K).any()


def frame(a, fold):
    t = a[a.outer_fold.eq(fold)].copy()
    assert len(t) > 0
    return sort(t)


def emit(n, t):
    p = D / n
    t.to_parquet(p, index=False)
    return sha(p)


def record(state, phase, **extra):
    state.update(phase=phase, **extra)
    save("progress.json", state)
    print(phase, extra, flush=True)


def main(pilot=False):
    assert not (D / "experiment.json").exists(), "fresh build only; do not overwrite"
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    orig = read(P / "experiment.json")
    manifest = read(s.M)
    rp = read(B / "conventional_rank_extension_v1/experiment.json")["rank_parameters"]
    featurepaths = {n: B / ("conventional_" + folder + "_v1") / file for n, (folder, file) in e.COMP.items()}
    # Freeze the original source hashes for non-prediction feature inputs.
    recipepaths = [
        s.F,
        s.V,
        s.M,
        B / "conventional_stage4_joint_v1/win_predictions.parquet",
        *featurepaths.values(),
        B / "conventional_ability_variation_stage2/inputs.parquet",
    ]
    paths = recipepaths + [
        Path(__file__),
        P / "run.py",
        B / "conventional_historical_learning_v3/run.py",
        B / "conventional_stage3_learning_v1/run.py",
        B / "conventional_context_ensemble_v2/run.py",
        B / "conventional_legacy_reuse_v1/deepsets_extension_v1/run.py",
        B / "conventional_hierarchical_actors_v1/run.py",
        hier.O / "run.py",
        h.OUT / "run.py",
    ]
    paths += (
        list((R / "raceai_system").glob("champion_skill_belief.py"))
        + list((R / "raceai_system").glob("champion_meta_history.py"))
        + [
            R / "raceai_system" / x
            for x in [
                "research_inputs/history.py",
                "full_history_pl.py",
                "race_context_pl.py",
                "champion_raw_context.py",
                "champion_transfer.py",
                "champion_graded_aux.py",
            ]
        ]
    )
    sources = {str(p.relative_to(R)): sha(p) for p in paths}
    original_sources = {k.replace(chr(92), "/"): v for k, v in orig["sources"].items()}
    for p in recipepaths:
        k = str(p.relative_to(R))
        # Source may be absent from pool manifest for a key-only reference; bind current bytes anyway.
        if p.relative_to(R).as_posix() in original_sources:
            assert sources[k] == original_sources[p.relative_to(R).as_posix()], k
    protected = {
        str(p.relative_to(R)): sha(p)
        for p in [P / "experiment.json", B / "conventional_rank_extension_v1/experiment.json", hier.O / "metrics.json"]
    }
    cfg = {
        "status": "RUNNING",
        "sources": sources,
        "protected": protected,
        "old_prediction_values_used": False,
        "fold_keys_only": "research/active/conventional_stage4_joint_v1/win_predictions.parquet",
        "folds": list(range(1, 12)),
        "eval_folds": list(range(3, 12)),
        "seed": 42,
        "epochs": 25,
        "rank_parameters": rp,
        "softmax_parameters": manifest["parameters"],
        "gate": orig["gate"],
        "scope": "historical actual-starter reconstruction, strict previous-day histories; not original prestart capture certification or novel period",
        "unknown_status": "HOLD: 696 recovered historical races and 34 existing forward receipts for different candidate do not establish full independent prospective input availability; require frozen full pipeline and separately qualified post-freeze test",
    }
    save("experiment.json", cfg)
    prog = {
        "status": "RUNNING",
        "completed_base_folds": [],
        "completed_deep_folds": [],
        "completed_meta_folds": [],
    }
    f = s.keys(pd.read_parquet(s.F))
    v = s.keys(
        pd.read_parquet(
            s.V,
            columns=K
            + [
                "race_date",
                "finish_position",
                "started",
                "race_kind",
                "jockey_id",
                "trainer_id",
                "course_domain",
            ],
        )
    )
    a = f.merge(v, on=K + ["race_date"], validate="one_to_one")
    a = a[a.started & a.race_kind.eq("FLAT")].copy()
    a["num"] = a.umaban.astype(int)
    a["y"] = a.finish_position.eq(1).astype(int)
    a = sort(a)
    assert len(a) == 792186 and a.race_id.nunique() == 55375
    hist = v[v.started & v.race_kind.eq("FLAT")].copy()
    hist["win"] = hist.finish_position.eq(1).astype(float)
    hist["place"] = hist.finish_position.le(3).astype(float)
    cols = manifest["feature_columns"] + s.actor_features(hist, a)
    cats = manifest["categorical_columns"]
    assert len(cols) == 89
    qualify(a, cols)
    # Read the original fold assignment only, never historical predictions.
    fk = s.keys(
        pd.read_parquet(
            B / "conventional_stage4_joint_v1/win_predictions.parquet",
            columns=K + ["outer_fold"],
        )
    )
    a = a.merge(fk, on=K, how="left", validate="one_to_one")
    a = sort(a)
    assert (
        a.outer_fold.notna().sum() == 565601
        and a.loc[a.outer_fold.ge(3), "race_id"].nunique() == 32479
        and a.outer_fold.ge(3).sum() == 458339
    )
    if not pilot:
        # Expanded rank uses the original, separately qualified extra population, NOT pedigree recovery.
        ex = s.keys(pd.read_parquet(featurepaths["expanded_rank"])).merge(v, on=K + ["race_date"], validate="one_to_one")
        assert len(ex) == 82611 and ex.started.all() and ex.race_kind.eq("FLAT").all() and set(ex.race_id).isdisjoint(a.race_id)
        ex["num"] = ex.umaban.astype(int)
        ex["y"] = ex.finish_position.eq(1).astype(int)
        both = sort(pd.concat([a.drop(columns=cols[-10:]), ex], ignore_index=True))
        assert len(both) == 874797
        assert s.actor_features(hist, both) == cols[-10:]
        del ex, f, v, hist
        gc.collect()
    else:
        del f, v, hist
        gc.collect()
    # Base softmax and all rank variants; fit each feature block once per fold.
    blocks = {}
    for fold in range(1, 12):
        te = frame(a, fold)
        tr = a[a.race_date.lt(te.race_date.min())]
        assert tr.race_date.max() < te.race_date.min()
        z = te[
            K
            + [
                "race_date",
                "num",
                "y",
                "finish_position",
                "horse_starts",
                "course_domain",
                "outer_fold",
            ]
        ].copy()
        z["race_softmax"] = s.fit(tr, te, cols, cats, manifest["parameters"], "race_softmax")
        z["rank_raw"] = v3.fit_rank(tr, te, cols, cats, rp)
        blocks[fold] = z
        digest = emit(f"base_{fold:02}.parquet", z)
        prog["completed_base_folds"].append(fold)
        record(
            prog,
            "BASE_FIT",
            fold=fold,
            train_rows=len(tr),
            train_max=str(tr.race_date.max().date()),
            test_min=str(te.race_date.min().date()),
            sha256=digest,
        )
        del tr, te
        if pilot:
            cfg["status"] = "PILOT_ONLY"
            save("experiment.json", cfg)
            record(prog, "PILOT_COMPLETE", status="PILOT_ONLY", fold=fold)
            return
    prior = []
    cal = {}
    for fold, z in blocks.items():
        if prior:
            tr = pd.concat(prior, ignore_index=True)
            assert tr.race_date.max() < z.race_date.min()
            z["rank_aux"], cal[fold] = v3.pool(tr, z, True)
        prior.append(z)
    save("rank_calibration.json", cal)
    for name, path in featurepaths.items():
        if name == "expanded_rank":
            data = both
            newcols = cols
        else:
            z = s.keys(pd.read_parquet(path))
            extra = [c for c in z.columns if c not in K + ["race_date"]]
            assert set(extra).isdisjoint(cols)
            data = sort(a.merge(z, on=K + ["race_date"], validate="one_to_one"))
            assert len(data) == len(a)
            newcols = cols + extra
            del z
        qualify(data, newcols)
        for fold in range(2, 12):
            z = blocks[fold]
            te = frame(data, fold)
            assert te[K].equals(z[K].reset_index(drop=True))
            tr = data[data.race_date.lt(te.race_date.min())]
            assert tr.race_date.max() < te.race_date.min()
            raw = v3.fit_rank(tr, te, newcols, cats, rp)
            w = cal[fold]
            z[name] = s.soft(w[0] * np.log(z.race_softmax.to_numpy()) + w[1] * raw, s.layout(z))
            q = z[K + [name]].copy()
            q["raw"] = raw
            digest = emit(f"{name}_{fold:02}.parquet", q)
            record(
                prog,
                "EXPERT_FIT",
                expert=name,
                fold=fold,
                train_rows=len(tr),
                train_max=str(tr.race_date.max().date()),
                test_min=str(te.race_date.min().date()),
                sha256=digest,
            )
            del tr, te, raw, q
        del data
        if name == "expanded_rank":
            del both
        gc.collect()
    names = e.NAMES
    rows = []
    meta_weights = {}
    for fold in range(3, 12):
        z = blocks[fold]
        tr = pd.concat([blocks[i] for i in range(2, fold)], ignore_index=True)
        w = e.optimize(
            tr.loc[tr.y.eq(1), names].to_numpy(),
            np.full(len(names), 1 / len(names)),
            0.01,
        )
        z["fixed"] = z[names].to_numpy() @ w
        meta_weights[str(fold)] = w.tolist()
        rows.append(z.copy())
    fresh = pd.concat(rows, ignore_index=True)
    save("fixed_weights.json", meta_weights)
    emit("fresh_fixed.parquet", fresh)
    record(prog, "FIXED_READY", races=int(fresh.race_id.nunique()))
    # Fresh DeepSets; unchanged network, seed, preprocessing and top3 objective.
    raw = deep.raw
    engine = deep.engine
    ctx = deep.ctx
    mf = {
        "feature_columns": cols,
        "categorical_columns": cats,
        "numeric_columns": [c for c in cols if c not in cats],
    }
    eligible = pd.Series(True, index=a.index)
    for i in (1, 2, 3):
        eligible &= a.finish_position.eq(i).groupby(a.race_id).transform("sum").eq(1)
    ds = []
    for fold in range(3, 12):
        te = frame(a, fold)
        tr = a[a.race_date.lt(te.race_date.min()) & eligible].copy()
        prep = raw.preprocessing(tr, mf)
        cache, _block = deep.pack(tr, mf, prep, True)
        test, block = deep.pack(te, mf, prep, False)
        assert block[K].equals(te[K])
        del _block
        model, device = engine._fit_fixed(
            cache,
            np.arange(len(cache.dates)),
            42,
            "gpu",
            25,
            D,
            model_factory=ctx._new_model,
        )
        model.eval()
        u = raw.utilities(model, test)
        q = te[K + ["outer_fold"]].copy()
        q["deepsets"] = s.soft(u, s.layout(te))
        ds.append(q)
        digest = emit(f"deepsets_{fold:02}.parquet", q)
        prog["completed_deep_folds"].append(fold)
        record(
            prog,
            "DEEP_FIT",
            fold=fold,
            train_races=len(cache.dates),
            train_max=str(tr.race_date.max().date()),
            sha256=digest,
        )
        del model, cache, test, prep, tr, te, block
        torch.cuda.empty_cache()
        gc.collect()
    fresh = fresh.merge(pd.concat(ds, ignore_index=True), on=K + ["outer_fold"], validate="one_to_one")
    z = skill.belief_features(
        a.assign(field_size=a.groupby("race_id").race_id.transform("size")),
        lambda x: print("SKILL", x, flush=True),
    )
    assert len(z) == len(a) and z.loc[z[skill.ASOF].notna(), skill.ASOF].lt(z.loc[z[skill.ASOF].notna(), "race_date"]).all()
    emit("skill_features_fresh.parquet", z)
    p = sort(fresh.merge(z, on=K + ["race_date"], validate="one_to_one"))
    p["field_size"] = p.groupby("race_id").race_id.transform("size")
    p["is_win"] = p.y
    C = names + ["deepsets"]
    p["meta_skill"] = p.fixed
    for fold in range(4, 12):
        tr = p[p.outer_fold.lt(fold)]
        te = p[p.outer_fold.eq(fold)]
        prob, _model = meta.fit_meta(tr[C + skill.FEATURES], te[C + skill.FEATURES], p)
        p.loc[te.index, "meta_skill"] = prob
        prog["completed_meta_folds"].append(fold)
        record(
            prog,
            "META_FIT",
            fold=fold,
            train_rows=len(tr),
            train_max=str(tr.race_date.max().date()),
        )
        del _model
    # Reuse original history construction with fresh fixed OOF, then exact crossed-context state features.
    h.P = D / "fresh_fixed.parquet"
    ha = h.data(11)
    ha = ha.merge(
        a[
            K
            + [
                "jockey_id",
                "trainer_id",
                "distance",
                "age",
                "class_change_from_previous",
                "venue_switch",
                "track_type",
            ]
        ],
        on=K,
        validate="one_to_one",
    ).rename(columns={"class_change_from_previous": "class_shift"})
    ha = ha.merge(
        h.load(B / "conventional_ability_variation_stage2/inputs.parquet", K + ["is_turf"]),
        on=K,
        validate="one_to_one",
    )
    fc = [
        "style_front_position",
        "style_support",
        "field_clock_delta",
        "field_finish_delta",
        "pace_other_front_share",
        "pace_own_front_pressure",
        "pace_front_position_pressure",
    ]
    ha = ha.merge(h.load(hier.FIELD, K + fc), on=K, validate="one_to_one").merge(
        h.load(hier.PACE, K + ["pace_opponents_prior_early_z"]),
        on=K,
        validate="one_to_one",
    )
    ha["pace_proxy"] = ha.groupby("race_id").pace_opponents_prior_early_z.transform("mean")
    ha = ha.sort_values(["date", "race_id", "num"]).reset_index(drop=True)
    yy = ha[["rank_error", "win_error"]].to_numpy(float)
    groups = list(hier.PRIOR)
    state, support = hier.state(ha, groups, yy)
    statecols = []
    replay = hier.replay(ha, groups, yy, state, support)
    cut = ha.date.drop_duplicates().sort_values().iloc[len(ha.date.unique()) // 2]
    changed = yy.copy()
    changed[ha.date.ge(cut)] += 2
    pert, _ = hier.state(ha, groups, changed)
    assert np.array_equal(pert[ha.date.le(cut)], state[ha.date.le(cut)])
    del pert, changed
    for i, g in enumerate(groups):
        for k, t in enumerate(["rank", "win"]):
            n = "crossed_" + g + "_" + t
            ha[n] = state[:, i, k]
            statecols.append(n)
        n = "crossed_" + g + "_support"
        ha[n] = np.log1p(support[:, i])
        statecols.append(n)
    extra = []
    for g in groups:
        for target in ["rank", "win"]:
            n = "crossed_" + g + "_" + target
            rel = ha[n] - ha.groupby("race_id")[n].transform("mean")
            for ctxname in [
                "pace_other_front_share",
                "field_finish_delta",
                "surface_switch",
            ]:
                dest = n + "_x_" + ctxname
                ha[dest] = rel * ha[ctxname].fillna(0)
                extra.append(dest)
    hc = h.CONTROL + h.HISTORY + hier.CONTEXT + statecols + extra
    # Validate frozen column contract without using old forecast values.
    oldcols = read(hier.O / "metrics.json")["folds"][0]["fits"]["crossed_context"]["columns"]
    assert hc == oldcols
    ha["crossed_context"] = ha.fixed
    for fold in range(4, 12):
        tr = ha[ha.outer_fold.lt(fold)]
        te = ha[ha.outer_fold.eq(fold)]
        assert tr.date.max() < te.date.min()
        ha.loc[te.index, "crossed_context"], _ = h.fit(tr, te, hc)
        record(prog, "HIERARCHY_FIT", fold=fold, train_max=str(tr.date.max().date()))
    p = p.merge(ha[K + ["crossed_context"]], on=K, validate="one_to_one")
    p = sort(p)
    weights = {}
    p["pool_all"] = p.fixed
    for fold in range(5, 12):
        tr = p[p.outer_fold.between(4, fold - 1)]
        te = p[p.outer_fold.eq(fold)]
        assert tr.race_date.max() < te.race_date.min()
        w = pool.weights(tr, pool.COMP)
        p.loc[te.index, "pool_all"] = te[pool.COMP].to_numpy() @ w
        weights[fold] = dict(zip(pool.COMP, w.tolist()))
    p["date"] = p.race_date
    assert len(p) == 458339 and p.race_id.nunique() == 32479
    # Full historical scores only after all new forecasts are frozen.
    path = D / "fresh_predictions.parquet"
    p[K + ["outer_fold", "date", "num", "y"] + pool.COMP + ["pool_all"]].to_parquet(path, index=False)
    p = pd.read_parquet(path)
    b = scores(p, "fixed")
    m = scores(p, "pool_all")
    fixedref = {
        "top1": 9378 / 32479,
        "nll": 2.0989797790488365,
        "brier": 0.8302048236676614,
    }
    checks = {
        "top1": 100 * (m["top1"] - fixedref["top1"]) >= 0.300,
        "nll": 100 * (1 - m["nll"] / fixedref["nll"]) >= 0.500,
        "brier": m["brier"] <= fixedref["brier"],
    }
    byfold = {str(i): {n: scores(t, n) for n in ["fixed", "pool_all"]} for i, t in p.groupby("outer_fold")}
    stable = sum(x["pool_all"]["hits"] >= x["fixed"]["hits"] for x in byfold.values())
    assert all(sha(R / k) == v for k, v in {**sources, **protected}.items())
    result = {
        "status": "HISTORICAL_REFIT_COMPLETE",
        "baseline": b,
        "candidate": m,
        "numeric_gate_vs_original_fixed": checks,
        "delta_pp": 100 * (m["top1"] - fixedref["top1"]),
        "nll_gain_pct": 100 * (1 - m["nll"] / fixedref["nll"]),
        "nonworse_folds": stable,
        "folds": byfold,
        "weights": weights,
        "fresh_predictions_sha256": sha(path),
        "audit": {
            "previous_forecast_values_used": False,
            "strict_training_dates": True,
            "hierarchy_replay_rows": replay,
            "future_outcome_perturbation": "PASS",
            "protected_hashes": "PASS",
            "historical_roster_and_publication_proof": "NOT_CERTIFIED",
            "feature_matrix_provenance": "existing historical reconstructed inputs, not independent feature rebuild",
        },
        "unknown_period": "NOT_RUN_NO_FULLY_QUALIFIED_FROZEN_FORWARD_INPUT",
        "promotion": "NO_GO_PENDING_STRICT_PIT_AND_UNKNOWN",
    }
    save("metrics.json", result)
    cfg["status"] = "HISTORICAL_REFIT_COMPLETE"
    save("experiment.json", cfg)
    record(prog, "COMPLETE", status="COMPLETE")
    print(json.dumps(result), flush=True)


def preflight():
    import pyarrow.parquet as pq

    s.test_objective()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the original DeepSets recipe")
    print(
        json.dumps(
            {
                "status": "REFIT_PREFLIGHT_OK",
                "feature_rows": pq.ParquetFile(s.F).metadata.num_rows,
                "result_rows": pq.ParquetFile(s.V).metadata.num_rows,
                "device": torch.cuda.get_device_name(0),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        if sys.argv[1:] == ["--check"]:
            preflight()
        elif sys.argv[1:] in ([], ["--pilot"]):
            main(pilot=sys.argv[1:] == ["--pilot"])
        else:
            raise SystemExit("Use --check, --pilot or no arguments")
