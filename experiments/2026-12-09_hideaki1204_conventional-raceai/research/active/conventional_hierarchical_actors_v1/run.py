"""Stage 2: crossed, online-shrunk residual states and observable race context.
No current outcomes used in scoring features; no claim of identifiable causal effects."""

import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

O = Path(__file__).resolve().parent
R = O.parents[2]
B = O.parent
P = B / "conventional_hierarchical_variation_v1"
H = B / "conventional_law_discovery_v1/stage7/horse_residual_history"
sp = importlib.util.spec_from_file_location("history", H / "run.py")
h = importlib.util.module_from_spec(sp)
sp.loader.exec_module(h)
K = h.K
FOLDS = [7, 8, 9, 10]
FIELD = B / "conventional_field_context_v1/field_features.parquet"
PACE = B / "conventional_lap_pace_v1/pace_features.parquet"
CONTEXT = [
    "distance",
    "is_turf",
    "age",
    "class_shift",
    "venue_switch",
    "style_front_position",
    "style_support",
    "field_clock_delta",
    "field_finish_delta",
    "pace_other_front_share",
    "pace_own_front_pressure",
    "pace_front_position_pressure",
    "pace_proxy",
]
ARMS = ["fixed", "history", "context", "horse_state", "crossed", "crossed_context"]
PRIOR = {"horse_id": 10.0, "jockey_id": 100.0, "trainer_id": 100.0}


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(n, x):
    p = O / n
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(x, indent=2, allow_nan=False), encoding="utf-8")
    t.replace(p)


def data():
    a = h.data(10)
    ids = h.load(h.V, K + ["jockey_id", "trainer_id"])
    a = a.merge(ids, on=K, validate="one_to_one")
    for c in PRIOR:
        assert (
            a[c].notna().all()
            and ~a[c].astype(str).str.strip().isin(["", "0", "nan", "None"]).any()
        ), c
    f = h.load(
        h.F,
        K
        + [
            "distance",
            "age",
            "class_change_from_previous",
            "venue_switch",
            "track_type",
        ],
    )
    a = a.merge(f, on=K, validate="one_to_one").rename(
        columns={"class_change_from_previous": "class_shift"}
    )
    q = h.load(
        B / "conventional_ability_variation_stage2/inputs.parquet", K + ["is_turf"]
    )
    a = a.merge(q, on=K, validate="one_to_one")
    fc = [
        "style_front_position",
        "style_support",
        "field_clock_delta",
        "field_finish_delta",
        "pace_other_front_share",
        "pace_own_front_pressure",
        "pace_front_position_pressure",
    ]
    a = a.merge(h.load(FIELD, K + fc), on=K, validate="one_to_one")
    a = a.merge(
        h.load(PACE, K + ["pace_opponents_prior_early_z"]), on=K, validate="one_to_one"
    )
    a["pace_proxy"] = a.groupby("race_id").pace_opponents_prior_early_z.transform(
        "mean"
    )
    a = a.sort_values(["date", "race_id", "num"]).reset_index(drop=True)
    assert (
        len(a) == 411636 and a.race_id.nunique() == 29137 and not a.duplicated(K).any()
    )
    assert not a.duplicated(["horse_id", "date"]).any()
    return a


def state(a, groups, obs):
    # Approximate diagonal-information filter with simultaneous day-batch innovations.
    # All predictions for a day use the previous day's posterior state, no within-day outcomes.
    codes = [pd.factorize(a[c], sort=False)[0] for c in groups]
    y = np.asarray(obs, float)
    assert y.ndim == 2 and np.isfinite(y).all()
    bounds = np.r_[
        0, np.flatnonzero(a.date.to_numpy()[1:] != a.date.to_numpy()[:-1]) + 1, len(a)
    ]
    means = [np.zeros((int(g.max()) + 1, y.shape[1])) for g in codes]
    counts = [np.zeros(len(m), int) for m in means]
    out = np.zeros((len(a), len(codes), y.shape[1]))
    support = np.zeros((len(a), len(codes)))
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        ix = slice(lo, hi)
        for j, g in enumerate(codes):
            out[ix, j, :] = means[j][g[ix]]
            support[ix, j] = counts[j][g[ix]]
        err = y[ix] - out[ix].sum(axis=1)
        for j, g in enumerate(codes):
            u, inv = np.unique(g[ix], return_inverse=True)
            n = np.bincount(inv)
            sumerr = np.zeros((len(u), y.shape[1]))
            np.add.at(sumerr, inv, err)
            counts[j][u] += n
            means[j][u] += sumerr / (PRIOR[groups[j]] + counts[j][u])[:, None]
    assert np.isfinite(out).all()
    return out, support


def replay(a, groups, obs, out, support):
    # Small independent dictionary replay on first 20 actual dates; verify per-row scores.
    states = {g: {} for g in groups}
    counts = {g: {} for g in groups}
    n = 0
    for day, t in list(a.groupby("date", sort=True))[:20]:
        updates = {g: {} for g in groups}
        for i in t.index:
            vals = []
            for j, g in enumerate(groups):
                v = a.at[i, g]
                mu = states[g].get(v, np.zeros(obs.shape[1]))
                cnt = counts[g].get(v, 0)
                assert np.allclose(mu, out[i, j], atol=1e-12) and cnt == support[i, j]
                vals.append(mu)
            residual = obs[i] - np.sum(vals, axis=0)
            for g in groups:
                v = a.at[i, g]
                u, k = updates[g].get(v, (np.zeros(obs.shape[1]), 0))
                updates[g][v] = (u + residual, k + 1)
            n += 1
        for g in groups:
            for v, (u, k) in updates[g].items():
                count = counts[g].get(v, 0) + k
                counts[g][v] = count
                states[g][v] = states[g].get(v, np.zeros(obs.shape[1])) + u / (
                    PRIOR[g] + count
                )
    return n


def metric(a):
    b, bh = h.measure(a, "fixed")
    out = {"fixed": b}
    for k in ARMS[1:]:
        m, wh = h.measure(a, k)
        wh = wh.reindex(bh.index)
        m.update(
            delta_pp=100 * (m["top1"] - b["top1"]),
            nll_gain_pct=100 * (1 - m["nll"] / b["nll"]),
            rescued=int((wh.eq(1) & bh.eq(0)).sum()),
            lost=int((wh.eq(0) & bh.eq(1)).sum()),
        )
        out[k] = m
    return out


def main():
    start = time.monotonic()
    assert not (O / "experiment.json").exists()
    e = read(P / "experiment.json")
    v = read(P / "verification.json")
    assert v["status"] == "PASS"
    sources = {
        **e["sources"],
        **{str((P / n).relative_to(R)): x for n, x in v["outputs"].items()},
    }
    for f in [
        h.P,
        h.V,
        h.F,
        H / "run.py",
        H / "predictions.parquet",
        H / "verification.json",
        FIELD,
        PACE,
        B / "conventional_ability_variation_stage2/inputs.parquet",
    ]:
        sources[str(f.relative_to(R))] = sha(f)
    protected = e["protected"]
    assert all(sha(R / k) == x for k, x in {**sources, **protected}.items())
    cfg = {
        "status": "RUNNING",
        "sources": sources,
        "protected": protected,
        "hypothesis": "Crossed horse/jockey/trainer prior residual states separate recurring individual effects and improve winner prediction beyond matched horse-only and context controls.",
        "folds": FOLDS,
        "reserved_fold": 11,
        "prior_pseudo_counts": PRIOR,
        "context": CONTEXT,
        "policy": "Day-batched approximate additive diagonal-information filtering; two observed residuals (rank and WIN) from saved OOF base, simultaneous innovations of shared effects, fixed pseudo-counts, no current-day outcome in features. Compare horse only to horse+jockey+trainer with same shared context and original chronological horse history. Context interaction uses horse/jockey/trainer rank and win effects with prior field pressure; common shift cancels in race softmax. No latent same-day health observation, no causal attribution; historical actual-starter roster. Earlier folds fit race-conditional ridge, evaluation 7-10 only. No tuning.",
        "gate": "Prior exploration rule A +.5pp and NLL degradation <=.2% OR B +.3pp and NLL gain >=.5%; Brier nonworse; >=3/4 folds nonworse; crossed arms must outperform matched horse-state in top1 and NLL.",
    }
    save("experiment.json", cfg)
    a = data()
    print(
        "DATA",
        len(a),
        a.race_id.nunique(),
        {g: int(a[g].nunique()) for g in PRIOR},
        flush=True,
    )
    y = a[["rank_error", "win_error"]].to_numpy(float)
    # Perturb same-day outcomes on a small prefix: same-day features must be identical.
    small = a.iloc[
        : int(np.flatnonzero(a.date.to_numpy() != a.date.iloc[0].to_datetime64())[0])
    ].copy()
    ys = y[: len(small)]
    p1, c1 = state(small, list(PRIOR), ys)
    p2, c2 = state(small, list(PRIOR), ys + 1.0)
    assert np.array_equal(p1, p2) and np.array_equal(c1, c2)
    base = h.CONTROL + h.HISTORY + CONTEXT
    features = {}
    replay_n = 0
    effect_summary = {}
    for name, groups in [("horse_state", ["horse_id"]), ("crossed", list(PRIOR))]:
        out, support = state(a, groups, y)
        replay_n += replay(a, groups, y, out, support)
        cs = []
        for j, g in enumerate(groups):
            for k, target in enumerate(["rank", "win"]):
                c = name + "_" + g + "_" + target
                a[c] = out[:, j, k]
                cs.append(c)
            c = name + "_" + g + "_support"
            a[c] = np.log1p(support[:, j])
            cs.append(c)
        features[name] = cs
        effect_summary[name] = {
            g: {
                "support_fraction": float((support[:, j] > 0).mean()),
                "median_support": float(np.median(support[:, j])),
                "state_std": out[:, j, :].std(0).tolist(),
            }
            for j, g in enumerate(groups)
        }
        print("STATE", name, effect_summary[name], flush=True)
    # Match interaction arm with the same pre-start main effects; center within field.
    extra = []
    for g in PRIOR:
        for yname in ["rank", "win"]:
            c = "crossed_" + g + "_" + yname
            rel = a[c] - a.groupby("race_id")[c].transform("mean")
            for ctx in [
                "pace_other_front_share",
                "field_finish_delta",
                "surface_switch",
            ]:
                dest = c + "_x_" + ctx
                a[dest] = rel * a[ctx].fillna(0)
                extra.append(dest)
    columns = {
        "context": base,
        "horse_state": base + features["horse_state"],
        "crossed": base + features["crossed"],
        "crossed_context": base + features["crossed"] + extra,
    }
    rows = []
    parts = []
    old = h.load(H / "predictions.parquet", K + ["outer_fold", "horse_history"])
    for f in FOLDS:
        tr = a[a.outer_fold.lt(f)]
        te = a[a.outer_fold.eq(f)].copy()
        assert tr.date.max() < te.date.min()
        te["history"], record = h.fit(tr, te, h.CONTROL + h.HISTORY)
        fits = {"history": record}
        for name, cs in columns.items():
            te[name], fits[name] = h.fit(tr, te, cs)
        check = te.merge(
            old[old.outer_fold.eq(f)], on=K + ["outer_fold"], validate="one_to_one"
        )
        assert (
            len(check) == len(te)
            and np.max(np.abs(check.history - check.horse_history)) < 1e-10
        )
        m = metric(te)
        rows.append(
            {
                "fold": f,
                "train_max": str(tr.date.max().date()),
                "test_min": str(te.date.min().date()),
                "metrics": m,
                "fits": fits,
            }
        )
        parts.append(
            te[
                K
                + ["outer_fold", "date", "num", "y"]
                + ARMS
                + features["horse_state"]
                + features["crossed"]
            ]
        )
        print("FOLD", f, {k: v["hits"] for k, v in m.items()}, flush=True)
    z = pd.concat(parts, ignore_index=True)
    m = metric(z)
    assert (
        m["fixed"]["hits"] == 4205
        and m["fixed"]["races"] == 14631
        and m["history"]["hits"] == 4245
    )
    gates = {}
    for k in columns:
        c = m[k]
        b = m["fixed"]
        stable = sum(
            r["metrics"][k]["hits"] >= r["metrics"]["fixed"]["hits"] for r in rows
        )
        keep = (
            (
                (c["delta_pp"] >= 0.5 and c["nll_gain_pct"] >= -0.2)
                or (c["delta_pp"] >= 0.3 and c["nll_gain_pct"] >= 0.5)
            )
            and c["brier"] <= b["brier"]
            and stable >= 3
        )
        comparator = "horse_state" if k.startswith("crossed") else "history"
        keep = (
            keep
            and c["hits"] > m[comparator]["hits"]
            and c["nll"] < m[comparator]["nll"]
        )
        gates[k] = {
            "decision": "EXPLORATORY_KEEP" if keep else "DROP",
            "nonworse_folds": stable,
            "matched_comparator": comparator,
        }
    z.to_parquet(O / "predictions.parquet", index=False)
    assert metric(pd.read_parquet(O / "predictions.parquet")) == m
    assert all(sha(R / k) == x for k, x in {**sources, **protected}.items())
    result = {
        "status": "COMPLETE",
        "metrics": m,
        "folds": rows,
        "decisions": gates,
        "effect_summary": effect_summary,
        "elapsed_seconds": round(time.monotonic() - start, 2),
        "limitations": "Approximate crossed residual filters, fixed shrinkage not exact joint Bayesian posterior; learned residual effects are associational, not causal and not physically identifiable. Current race/health shock unavailable; observable prestart context only. Existing OOF actual-starter cohort, previously exposed historical dates; no fresh holdout or independent refit.",
    }
    save("metrics.json", result)
    cfg["status"] = "COMPLETE"
    save("experiment.json", cfg)
    (O / "decision.md").write_text(
        "# Stage 2: hierarchical crossed residual states\n\n"
        + "\n".join(
            f"{k}: {v['hits']}/{v['races']} Top1 {100 * v['top1']:.4f}% NLL {v['nll']:.6f} {gates.get(k, {}).get('decision', 'reference')}"
            for k, v in m.items()
        )
        + "\n\n"
        + result["limitations"],
        encoding="utf-8",
    )
    save(
        "verification.json",
        {
            "status": "PASS",
            "dictionary_replay_rows": replay_n,
            "same_day_perturbation": "PASS",
            "history_reference_parity": "PASS",
            "saved_metrics": "PASS",
            "source_protected_hashes": "PASS",
            "outputs": {
                k: sha(O / k)
                for k in [
                    "run.py",
                    "experiment.json",
                    "metrics.json",
                    "predictions.parquet",
                    "decision.md",
                ]
            },
        },
    )
    print(
        "FINAL",
        json.dumps({"metrics": m, "decisions": gates, "effects": effect_summary}),
        flush=True,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
