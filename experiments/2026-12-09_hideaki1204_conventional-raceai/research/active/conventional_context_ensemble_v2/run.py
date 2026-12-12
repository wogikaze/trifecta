"""Expand unchanged context-gated arithmetic pools to all remaining historical folds."""

import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BASE = OUT.parent
S = BASE / "conventional_historical_learning_v3"
R = BASE / "conventional_rank_extension_v1"
sp = importlib.util.spec_from_file_location("v3", S / "run.py")
v3 = importlib.util.module_from_spec(sp)
sp.loader.exec_module(v3)
s = v3.s
K = s.K
COMP = {
    "expanded_rank": ("training_population", "extra_features79.parquet"),
    "ordered_rank": ("ordered_history", "sequence_features.parquet"),
    "field_context": ("field_context", "field_features.parquet"),
    "pace_rank": ("lap_pace", "pace_features.parquet"),
    "actor_context": ("actor_context", "actor_features.parquet"),
    "transition": ("condition_transition", "features.parquet"),
}
NAMES = ["rank_aux"] + list(COMP)
NEW = [4, 6, 8, 9, 10]
ALL = list(range(2, 12))
EVAL = list(range(3, 12))
OLD = BASE / "conventional_context_ensemble_v1"


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def save(n, x):
    p = OUT / n
    t = p.with_suffix(".tmp")
    t.write_text(
        json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    t.replace(p)


def load_verified(d, files, sources):
    v = read(d / "verification.json")
    assert v["status"] == "PASS"
    for n in files:
        p = d / n
        h = s.sha(p)
        assert h == v["outputs"][n], str(p)
        sources[str(p.relative_to(ROOT))] = h
    for n in ["verification.json", "experiment.json"]:
        p = d / n
        sources[str(p.relative_to(ROOT))] = s.sha(p)


def optimize(x, prior, penalty):
    prior = np.asarray(prior, float)

    def obj(w):
        p = x @ w
        return float(-np.log(p).mean() + penalty * np.sum((w - prior) ** 2) / 2), -(
            x / p[:, None]
        ).mean(0) + penalty * (w - prior)

    fit = minimize(
        obj,
        prior,
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * len(prior),
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: w.sum() - 1,
                "jac": lambda w: np.ones(len(w)),
            }
        ],
        options={"maxiter": 200, "ftol": 1e-12},
    )
    assert fit.success, fit.message
    w = np.maximum(fit.x, 0)
    w /= w.sum()
    return w


def main():
    sources = {
        str(p.relative_to(ROOT)): s.sha(p)
        for p in [
            s.F,
            s.V,
            s.M,
            S / "run.py",
            v3.S3 / "run.py",
            ROOT / "raceai_system/research_inputs/history.py",
        ]
    }
    load_verified(R, ["predictions.parquet", "metrics.json", "run.py"], sources)
    load_verified(
        OLD,
        [
            "component_predictions.parquet",
            "predictions.parquet",
            "metrics.json",
            "run.py",
            "verify.py",
        ],
        sources,
    )
    for name, (folder, file) in COMP.items():
        load_verified(
            BASE / ("conventional_" + folder + "_v1"),
            ["predictions.parquet", "metrics.json", file, "run.py"],
            sources,
        )
    fw = BASE / "conventional_stage5_forward_v1"
    protected = {
        str(p.relative_to(ROOT)): s.sha(p)
        for p in s.PTR
        + [fw / "manifest.json", fw / "candidate.txt"]
        + list(fw.glob("????-??-??/receipt.json"))
        + list(fw.glob("????-??-??/predictions.parquet"))
    }
    rp = read(R / "experiment.json")["rank_parameters"]
    prev = read(R / "metrics.json")
    mf = read(s.M)
    cols = mf["feature_columns"]
    cats = mf["categorical_columns"]
    cfg = {
        "status": "RUNNING",
        "sources": sources,
        "protected": protected,
        "new_folds": NEW,
        "all_folds": ALL,
        "eval_folds": EVAL,
        "components": COMP,
        "rank_parameters": rp,
        "gate": "existing A +.5pp NLL degradation <=.2% or B +.3pp NLL improvement >=.5%; Brier nonworse; >=7/9 nonworse folds (same 75% requirement); conditional also beats fixed mixture Top1 and NLL",
        "policy": "No selection of experts by results. Existing folds 2,3,5,7,11 reused exactly; add 4,6,8,9,10 from exact saved feature blocks and unchanged fit. Fold2 calibration only; nine scored periods. Expanded historical evaluation, no independent prospective confirmation. Fixed arithmetic pool weights learned using all earlier available folds, L2 .01 toward equal. Conditional weights grouped by surface (turf/dirt) and proportion of field with <=1 recorded start >=.5; shrink toward global weights L2 .05; if group prior <300 races, fallback global. No hyperparameter search. All historical, previously exposed dates; no prospective proof.",
    }
    if (OUT / "experiment.json").exists():
        before = read(OUT / "experiment.json")
        assert (
            before["sources"] == cfg["sources"]
            and before["protected"] == cfg["protected"]
            and before["rank_parameters"] == cfg["rank_parameters"]
        )
    save("experiment.json", cfg)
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
    a = a.sort_values(["race_date", "race_id", "num"]).reset_index(drop=True)
    assert len(a) == 792186 and a.groupby("race_id").y.sum().eq(1).all()
    h = v[v.started & v.race_kind.eq("FLAT")].copy()
    h["win"] = h.finish_position.eq(1).astype(float)
    h["place"] = h.finish_position.le(3).astype(float)
    # For expanded population compute actor rates on the same historical source in one call, as original.
    exdir = BASE / "conventional_training_population_v1"
    ex = s.keys(pd.read_parquet(exdir / "extra_features79.parquet")).merge(
        v, on=K + ["race_date"], validate="one_to_one"
    )
    assert (
        len(ex) == 82611
        and ex.started.all()
        and ex.race_kind.eq("FLAT").all()
        and set(ex.race_id).isdisjoint(a.race_id)
    )
    ex["num"] = ex.umaban.astype(int)
    ex["y"] = ex.finish_position.eq(1).astype(int)
    both = (
        pd.concat([a, ex], ignore_index=True)
        .sort_values(["race_date", "race_id", "num"])
        .reset_index(drop=True)
    )
    assert len(both) == 874797 and both.groupby("race_id").y.sum().eq(1).all()
    cols = cols + s.actor_features(h, both)
    actors = cols[-10:]
    a = a.merge(both[K + actors], on=K, validate="one_to_one")
    del h, v, f, ex
    ref = s.keys(
        pd.read_parquet(
            R / "predictions.parquet",
            columns=K + ["outer_fold", "race_softmax", "rank_raw", "rank_aux"],
        )
    )
    ref = ref[ref.outer_fold.isin(ALL)]
    ref = (
        a[K + ["race_date", "num", "y", "horse_starts", "course_domain"]]
        .merge(ref, on=K, validate="one_to_one")
        .sort_values(["race_date", "race_id", "num"])
        .reset_index(drop=True)
    )
    assert not ref.duplicated(K).any()
    frac = ref.horse_starts.le(1).groupby(ref.race_id).transform("mean")
    assert ref.course_domain.isin(["FLAT_TURF", "FLAT_DIRT"]).all()
    ref["context"] = (
        ref.course_domain.astype(str)
        + "_"
        + np.where(frac.ge(0.5), "sparse", "experienced")
    )
    assert ref.groupby("race_id").context.nunique().eq(1).all()
    # Reuse all five previously computed periods from the verified artifact.
    old = ref[~ref.outer_fold.isin(NEW)].merge(
        s.keys(pd.read_parquet(OLD / "component_predictions.parquet")),
        on=K + ["outer_fold", "context"],
        validate="one_to_one",
        suffixes=("", "_check"),
    )
    assert (
        len(old) == 256734
        and old.race_id.nunique() == 18020
        and np.array_equal(old.rank_aux, old.rank_aux_check)
    )
    old = old.drop(columns="rank_aux_check")
    a_new = {i: ref[ref.outer_fold.eq(i)].copy() for i in NEW}
    # Fit one block at a time to bound RAM, save each completed fold/variant.
    for name, (folder, file) in COMP.items():
        if name == "expanded_rank":
            data = both
            newcols = cols
        else:
            z = s.keys(
                pd.read_parquet(BASE / ("conventional_" + folder + "_v1") / file)
            )
            # Source order matters for deterministic learner column ordering: artifact stores original order.
            extra = [c for c in z.columns if c not in K + ["race_date"]]
            assert set(extra).isdisjoint(cols)
            data = a.merge(z, on=K + ["race_date"], validate="one_to_one")
            assert len(data) == len(a) == 792186
            newcols = cols + extra
        data = data.sort_values(["race_date", "race_id", "num"]).reset_index(drop=True)
        for i in NEW:
            dest = OUT / f"{name}_fold_{i:02}.parquet"
            te = (
                data.merge(
                    a_new[i][K + ["race_softmax", "rank_raw", "rank_aux"]],
                    on=K,
                    validate="one_to_one",
                )
                .sort_values(["race_date", "race_id", "num"])
                .reset_index(drop=True)
            )
            assert len(te) == len(a_new[i]) and te[K].equals(
                a_new[i][K].reset_index(drop=True)
            )
            tr = data[data.race_date.lt(te.race_date.min())]
            assert tr.race_date.max() < te.race_date.min()
            w = next(j for j in prev["folds"] if j["fold"] == i)["coefficients"][
                "rank_aux"
            ]
            lay = s.layout(te)

            def pool(x):
                return s.soft(w[0] * np.log(te.race_softmax.to_numpy()) + w[1] * x, lay)

            assert (
                np.max(np.abs(pool(te.rank_raw.to_numpy()) - te.rank_aux.to_numpy()))
                < 1e-12
            )
            receipt = dest.with_suffix(".json")
            if dest.exists():
                q = pd.read_parquet(dest)
                assert (
                    q[K].equals(te[K])
                    and np.max(np.abs(pool(q.raw.to_numpy()) - q[name].to_numpy()))
                    < 1e-12
                )
                saved = read(receipt)
                assert (
                    saved["sha256"] == s.sha(dest)
                    and saved["train_rows"] == len(tr)
                    and saved["train_max"] == str(tr.race_date.max().date())
                    and saved["test_min"] == str(te.race_date.min().date())
                )
            else:
                start = time.monotonic()
                raw = v3.fit_rank(tr, te, newcols, cats, rp)
                p = pool(raw)
                q = te[K].copy()
                q["raw"] = raw
                q[name] = p
                q.to_parquet(dest, index=False)
                save(
                    receipt.name,
                    {
                        "arm": name,
                        "fold": i,
                        "train_rows": len(tr),
                        "train_max": str(tr.race_date.max().date()),
                        "test_min": str(te.race_date.min().date()),
                        "test_rows": len(te),
                        "sha256": s.sha(dest),
                    },
                )
                print(
                    "FIT",
                    name,
                    i,
                    "rows",
                    len(tr),
                    "seconds",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
            a_new[i] = a_new[i].merge(q[K + [name]], on=K, validate="one_to_one")
            save(
                "progress.json",
                {
                    "completed": sorted(p.name for p in OUT.glob("*_fold_*.parquet")),
                    "total_fits": 30,
                },
            )
        del data
        if name == "expanded_rank":
            del both
    full = (
        pd.concat([old, *a_new.values()], ignore_index=True)
        .sort_values(["race_date", "race_id", "num"])
        .reset_index(drop=True)
    )
    assert len(full) == len(ref) and full.race_id.nunique() == ref.race_id.nunique()
    for name in NAMES:
        assert (
            full[name].gt(0).all()
            and full.groupby("race_id")[name].sum().sub(1).abs().max() < 1e-10
        )
    full[K + ["outer_fold", "context"] + NAMES].to_parquet(
        OUT / "component_predictions.parquet", index=False
    )
    print(
        "COMPONENTS_READY",
        len(full),
        full.race_id.nunique(),
        full[full.y.eq(1)].groupby(["outer_fold", "context"]).size().to_dict(),
        flush=True,
    )
    rows = []
    pred = []
    for i in EVAL:
        tr = full[full.outer_fold.lt(i)]
        te = full[full.outer_fold.eq(i)].copy()
        assert tr.race_date.max() < te.race_date.min()
        wins = tr[tr.y.eq(1)]
        prior = np.full(len(NAMES), 1 / len(NAMES))
        globalw = optimize(wins[NAMES].to_numpy(), prior, 0.01)
        te["equal"] = te[NAMES].mean(axis=1)
        te["fixed"] = te[NAMES].to_numpy() @ globalw
        te["conditional"] = te.fixed
        groups = {}
        for ctx, subset in wins.groupby("context"):
            n = len(subset)
            w = (
                optimize(subset[NAMES].to_numpy(), globalw, 0.05)
                if n >= 300
                else globalw
            )
            m = te.context.eq(ctx)
            te.loc[m, "conditional"] = te.loc[m, NAMES].to_numpy() @ w
            groups[ctx] = {"train_races": n, "weights": w.tolist(), "fallback": n < 300}
        row = {
            "fold": i,
            "train_folds": sorted(tr.outer_fold.unique().tolist()),
            "train_races": len(wins),
            "global_weights": globalw.tolist(),
            "groups": groups,
            "metrics": {
                n: s.metric(te, te[n].to_numpy())
                for n in ["rank_aux", "equal", "fixed", "conditional"]
            },
        }
        rows.append(row)
        pred.append(te)
        print("EVAL", json.dumps(row), flush=True)
    p = pd.concat(pred, ignore_index=True)
    b = s.metric(p, p.rank_aux.to_numpy())
    arms = {}
    for n in ["equal", "fixed", "conditional"]:
        v = s.metric(p, p[n].to_numpy())
        dp = 100 * (v["top1"] - b["top1"])
        dn = 100 * (1 - v["nll"] / b["nll"])
        stable = sum(
            z["metrics"][n]["top1"] >= z["metrics"]["rank_aux"]["top1"] for z in rows
        )
        keep = (
            ((dp >= 0.5 and dn >= -0.2) or (dp >= 0.3 and dn >= 0.5))
            and v["brier"] <= b["brier"]
            and stable >= 7
        )
        if n == "conditional":
            keep = (
                keep
                and v["top1"] > arms["fixed"]["metrics"]["top1"]
                and v["nll"] < arms["fixed"]["metrics"]["nll"]
            )
        arms[n] = {
            "metrics": v,
            "delta_pp": dp,
            "nll_improvement_pct": dn,
            "nonworse_folds": stable,
            "decision": "EXPLORATORY_KEEP" if keep else "DROP",
        }
    assert all(s.sha(ROOT / r) == h for r, h in {**sources, **protected}.items())
    p[
        K + ["outer_fold", "context"] + NAMES + ["equal", "fixed", "conditional"]
    ].to_parquet(OUT / "predictions.parquet", index=False)
    result = {
        "status": "EXPLORATION_COMPLETE",
        "component_names": NAMES,
        "common_races": full.race_id.nunique(),
        "evaluation_races": p.race_id.nunique(),
        "baseline": b,
        "arms": arms,
        "folds": rows,
    }
    save("metrics.json", result)
    cfg["status"] = "EXPLORATION_COMPLETE"
    save("experiment.json", cfg)
    print(
        "FINAL",
        json.dumps({k: v for k, v in result.items() if k != "folds"}),
        flush=True,
    )


if __name__ == "__main__":
    main()
