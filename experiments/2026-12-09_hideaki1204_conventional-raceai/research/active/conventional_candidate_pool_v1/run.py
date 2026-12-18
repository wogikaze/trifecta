"""Chronological candidate pool: strict user gate; reuse only verified OOF scores."""

import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

O = Path(__file__).resolve().parent
R = O.parents[2]
B = O.parent
H = B / "conventional_law_discovery_v1/stage7/horse_residual_history"
D = B / "conventional_legacy_reuse_v1/deepsets_extension_v1"
S = B / "conventional_legacy_reuse_v1/skill_retrain_v1"
L = B / "conventional_rank_extension_v1"
C = B / "conventional_hierarchical_full_recheck_v1"
sp = importlib.util.spec_from_file_location("history", H / "run.py")
sp.loader.exec_module(h := importlib.util.module_from_spec(sp))
K = h.K
FOLDS = list(range(3, 12))
COMP = ["fixed", "deepsets", "meta_skill", "rank_aux", "crossed_context"]
PLANS = {
    "pool_no_rank": ["fixed", "deepsets", "meta_skill", "crossed_context"],
    "pool_no_hierarchy": ["fixed", "deepsets", "meta_skill", "rank_aux"],
    "pool_all": COMP,
}
DIRECT = [
    "fixed",
    "deepsets",
    "deep_pool",
    "meta_control",
    "meta_skill",
    "rank_aux",
    "crossed_context",
]
ARMS = DIRECT + list(PLANS)


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(n, x):
    q = O / n
    t = q.with_suffix(".tmp")
    t.write_text(json.dumps(x, indent=2, allow_nan=False), encoding="utf-8")
    t.replace(q)


def metrics(z, arms=ARMS):
    b, bh = h.measure(z, "fixed")
    out = {"fixed": b}
    for k in arms:
        if k == "fixed":
            continue
        m, wh = h.measure(z, k)
        wh = wh.reindex(bh.index)
        m.update(
            delta_pp=100 * (m["top1"] - b["top1"]),
            nll_gain_pct=100 * (1 - m["nll"] / b["nll"]),
            rescued=int((wh.eq(1) & bh.eq(0)).sum()),
            lost=int((wh.eq(0) & bh.eq(1)).sum()),
        )
        out[k] = m
    return out


def weights(tr, cols):
    X = tr.loc[tr.y.eq(1), cols].to_numpy(float)
    n = len(cols)
    prior = np.ones(n) / n

    def fun(w):
        p = X @ w
        return float(-np.log(p).mean() + 0.01 * np.sum((w - prior) ** 2) / 2), -(
            X / p[:, None]
        ).mean(0) + 0.01 * (w - prior)

    m = minimize(
        fun,
        prior,
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: w.sum() - 1,
                "jac": lambda w: np.ones_like(w),
            }
        ],
        options={"maxiter": 200, "ftol": 1e-12},
    )
    assert m.success, m.message
    w = np.maximum(m.x, 0)
    w /= w.sum()
    return w


def main():
    t = time.monotonic()
    assert not (O / "experiment.json").exists()
    sources = {}
    protected = {}
    for d, ns in [
        (D, ["predictions.parquet", "component_predictions.parquet"]),
        (S, ["predictions.parquet", "skill_features.parquet"]),
        (L, ["predictions.parquet"]),
        (C, ["predictions.parquet"]),
    ]:
        v = read(d / "verification.json")
        assert v["status"] == "PASS"
        e = read(d / "experiment.json")
        # Use exact verified dependencies and no re-training of prior models.
        for p, x in e.get("sources", {}).items():
            if p in sources:
                assert sources[p] == x, p
            sources[p] = x
        protected.update(e.get("protected", {}))
        for n in ns:
            assert sha(d / n) == v["outputs"][n]
            sources[str((d / n).relative_to(R))] = v["outputs"][n]
        for n in ["verification.json", "experiment.json", "metrics.json"]:
            sources[str((d / n).relative_to(R))] = sha(d / n)
    assert all(sha(R / p) == x for p, x in {**sources, **protected}.items())
    cfg = {
        "status": "RUNNING",
        "sources": sources,
        "protected": protected,
        "folds": FOLDS,
        "primary": "pool_all",
        "policy": "Exact verified historical OOF candidate probabilities, no lower-level refit. Rank_aux already a component of fixed seven; include only as reweighting candidate, with matched no-rank ablation. Raw DeepSets probability, raw skill HistGB probability and hierarchical crossed_context combined with fixed. Arithmetic simplex weights fit to previous available common OOF periods only, fixed L2 .01 toward uniform. Fold3/4 pool falls back to fixed: no previous complete meta_skill OOF. Primary all 32479 with explicit fallback, active folds5-11 reported separately; direct candidates missing fold3 fallback fixed. No selection among ablations, no new tune, no promotion. Historical actual starters, prior research exposed.",
        "gate": "Primary +0.300pp AND NLL gain >=0.500%, Brier nonworse; >=7/9 folds nonworse and >=6/7 active folds nonworse. Secondary matched ablations descriptive only.",
        "plans": PLANS,
    }
    save("experiment.json", cfg)
    a = h.load(
        C / "predictions.parquet",
        K + ["outer_fold", "date", "num", "y", "fixed", "crossed_context"],
    )
    assert len(a) == 458339 and a.race_id.nunique() == 32479
    rank = h.load(L / "predictions.parquet", K + ["outer_fold", "rank_aux"])
    a = a.merge(rank, on=K + ["outer_fold"], validate="one_to_one")
    ref = h.load(h.P, K + ["outer_fold", "fixed", "rank_aux"])
    chk = a.merge(
        ref, on=K + ["outer_fold"], validate="one_to_one", suffixes=("", "_ref")
    )
    assert (
        len(chk) == len(a)
        and np.array_equal(chk.fixed, chk.fixed_ref)
        and np.array_equal(chk.rank_aux, chk.rank_aux_ref)
    )
    deep = h.load(
        D / "component_predictions.parquet", K + ["outer_fold", "fixed", "deepsets"]
    ).rename(columns={"fixed": "fixed_d"})
    a = a.merge(deep, on=K + ["outer_fold"], validate="one_to_one")
    assert np.array_equal(a.fixed, a.fixed_d)
    a = a.drop(columns="fixed_d")
    skill = h.load(
        S / "predictions.parquet",
        K + ["outer_fold", "fixed", "deep_pool", "meta_control", "meta_skill"],
    ).rename(columns={"fixed": "fixed_s"})
    a = a.merge(skill, on=K + ["outer_fold"], how="left", validate="one_to_one")
    f3 = a.outer_fold.eq(3)
    assert (
        a.loc[f3, "meta_skill"].isna().all()
        and a.loc[~f3, "meta_skill"].notna().all()
        and np.array_equal(a.loc[~f3, "fixed"], a.loc[~f3, "fixed_s"])
    )
    a.loc[f3, ["deep_pool", "meta_control", "meta_skill"]] = np.repeat(
        a.loc[f3, "fixed"].to_numpy()[:, None], 3, axis=1
    )
    a = (
        a.drop(columns="fixed_s")
        .sort_values(["date", "race_id", "num"])
        .reset_index(drop=True)
    )
    a["date"] = pd.to_datetime(a.date)
    assert set(a.outer_fold) == set(FOLDS) and a.groupby("race_id").y.sum().eq(1).all()
    for n in DIRECT:
        assert (
            np.isfinite(a[n]).all()
            and a[n].gt(0).all()
            and a.groupby("race_id")[n].sum().sub(1).abs().max() < 1e-8
        ), n
    # Prior information cutoff from saved skill inputs checked independently against runner dates.
    sf = pd.read_parquet(
        S / "skill_features.parquet",
        columns=K + ["race_date", "belief_information_end_date"],
    )
    for k in K:
        sf[k] = sf[k].astype(str)
    tcheck = a[K + ["date"]].merge(sf, on=K, validate="one_to_one")
    assert (
        len(tcheck) == len(a)
        and pd.to_datetime(tcheck.race_date).eq(pd.to_datetime(tcheck.date)).all()
    )
    end = pd.to_datetime(tcheck.belief_information_end_date, errors="raise")
    known = end.notna()
    assert (end[known] < pd.to_datetime(tcheck.date)[known]).all()
    print(
        "DATA",
        len(a),
        a.race_id.nunique(),
        "skill prior rows",
        int(known.sum()),
        flush=True,
    )
    parts = []
    rows = []
    for f in FOLDS:
        te = a[a.outer_fold.eq(f)].copy()
        tr = a[a.outer_fold.between(4, f - 1)]
        infos = {}
        if f <= 4:
            for c in PLANS:
                te[c] = te.fixed
        else:
            assert len(tr) > 0 and tr.date.max() < te.date.min()
            for name, cols in PLANS.items():
                w = weights(tr, cols)
                te[name] = te[cols].to_numpy() @ w
                infos[name] = dict(zip(cols, w.tolist()))
        m = metrics(te)
        rows.append(
            {
                "fold": f,
                "fallback": f <= 4,
                "train_races": int(tr.race_id.nunique()),
                "train_max": str(tr.date.max().date()) if len(tr) else None,
                "test_min": str(te.date.min().date()),
                "test_max": str(te.date.max().date()),
                "weights": infos,
                "metrics": m,
            }
        )
        parts.append(te)
        print(
            "FOLD",
            f,
            "fixed",
            m["fixed"]["hits"],
            "pool_all",
            m["pool_all"]["hits"],
            "weights",
            infos.get("pool_all"),
            flush=True,
        )
        save(
            "progress.json",
            {"status": "RUNNING", "completed_folds": [r["fold"] for r in rows]},
        )
    z = pd.concat(parts, ignore_index=True)
    m = metrics(z)
    active = metrics(z[z.outer_fold.ge(5)])
    common = z[z.outer_fold.ge(4)].copy()
    assert m["fixed"]["hits"] == 9378 and m["fixed"]["races"] == 32479
    # Correlation on complete common candidate coverage, no fallback rows.
    p = common[COMP].sub(
        1 / common.groupby("race_id").race_id.transform("size"), axis=0
    )
    corr = p.corr()
    hits = {}
    picks = {}
    for n in COMP:
        sel = (
            common.sort_values(["race_id", n, "num"], ascending=[True, False, True])
            .drop_duplicates("race_id")
            .set_index("race_id")
        )
        hits[n] = sel.y
        picks[n] = sel.num
    hitcorr = pd.DataFrame(hits).corr()
    agreement = {
        k: {j: float(picks[k].eq(picks[j]).mean()) for j in COMP} for k in COMP
    }
    q = m["pool_all"]
    b = m["fixed"]
    stable = sum(
        r["metrics"]["pool_all"]["hits"] >= r["metrics"]["fixed"]["hits"] for r in rows
    )
    checks = {
        "top1": q["delta_pp"] >= 0.3,
        "nll": q["nll_gain_pct"] >= 0.5,
        "brier": q["brier"] <= b["brier"],
        "stability": stable >= 7,
        "active_stability": stable - 2 >= 6,
    }
    z = z[K + ["outer_fold", "date", "num", "y"] + ARMS]
    z.to_parquet(O / "predictions.parquet", index=False)
    assert metrics(pd.read_parquet(O / "predictions.parquet")) == m
    assert all(sha(R / p) == x for p, x in {**sources, **protected}.items())
    result = {
        "status": "COMPLETE",
        "decision": "HISTORICAL_KEEP" if all(checks.values()) else "DROP",
        "metrics": m,
        "active_fold_metrics": active,
        "folds": rows,
        "correlations": {
            "races": int(common.race_id.nunique()),
            "centered_probability_pearson": corr.to_dict(),
            "top1_hit_pearson": hitcorr.to_dict(),
            "same_pick_fraction": agreement,
        },
        "gate_checks": checks,
        "nonworse_folds": stable,
        "audit": {
            "status": "PASS",
            "skill_information_strictly_earlier_rows": int(known.sum()),
            "exact_reference_and_rank_parity": "PASS",
            "weights_prior_fold_only": "PASS",
            "input_allowlist": "PASS",
            "source_protected_hashes": "PASS",
            "limitations": "Inherited historical OOF provenance, actual-starter roster, no verified publication timestamp for all inputs; all periods exposed. No independent refit.",
        },
        "seconds": time.monotonic() - t,
    }
    save("metrics.json", result)
    cfg["status"] = "COMPLETE"
    save("experiment.json", cfg)
    save("progress.json", {"status": "COMPLETE", "completed_folds": FOLDS})
    (O / "decision.md").write_text(
        "# Candidate pool - "
        + result["decision"]
        + "\n\n"
        + "\n".join(
            f"{n}: {v['hits']}/{v['races']} Top1 {v['top1'] * 100:.4f}% NLL {v['nll']:.6f} Brier {v['brier']:.6f}"
            for n, v in m.items()
        )
        + "\n\nFold3-4 pool fixed fallback. No promotion.\n",
        encoding="utf-8",
    )
    save(
        "verification.json",
        {
            "status": "PASS",
            "audit": result["audit"],
            "saved_metrics": "PASS",
            "outputs": {
                n: sha(O / n)
                for n in [
                    "run.py",
                    "experiment.json",
                    "metrics.json",
                    "predictions.parquet",
                    "decision.md",
                ]
            },
        },
    )
    print("FINAL", result["decision"], json.dumps(m), checks, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
