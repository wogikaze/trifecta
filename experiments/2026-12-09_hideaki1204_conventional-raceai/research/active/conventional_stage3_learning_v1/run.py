"""Conventional stage 3: controlled historical learner exploration."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from raceai_system.research_inputs.history import PriorIndex  # noqa: E402

if os.name == "nt":
    import ctypes

    ctypes.windll.kernel32.SetPriorityClass(
        ctypes.windll.kernel32.GetCurrentProcess(), 0x4000
    )
K = ["race_id", "umaban", "horse_id"]
F = ROOT / "data/features/jra79/features.parquet"
V = ROOT / "data/curated/jra_results_v3/corrected_results.parquet"
O = ROOT / "models/research_baseline79/oof.parquet"
S = OUT.parent / "conventional_stage1_actor_card_v1/predictions.parquet"
M = ROOT / "models/research_baseline79/model_manifest.json"
PTR = [
    ROOT / "models/active_bundle.json",
    ROOT / "models/prediction_win_active.json",
    ROOT / "models/operational_heads_active.json",
]
# Chronologically separated existing fold IDs, fixed before evaluating.
FOLDS = [1, 6, 11]


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(name, obj):
    p = OUT / name
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    t.replace(p)


def keys(x):
    for c in K:
        x[c] = x[c].astype(str)
    if "race_date" in x:
        x["race_date"] = pd.to_datetime(x.race_date).dt.normalize()
    return x


def layout(x):
    size = x.groupby("race_id", sort=False).size().to_numpy()
    starts = np.r_[0, np.cumsum(size)[:-1]]
    assert np.array_equal(
        np.repeat(x.race_id.iloc[starts].to_numpy(), size), x.race_id.to_numpy()
    )
    return starts, size


def soft(z, layout_):
    starts, size = layout_
    ex = np.exp(z - np.repeat(np.maximum.reduceat(z, starts), size))
    return ex / np.repeat(np.add.reduceat(ex, starts), size)


def objective(z, y, layout_):
    p = soft(z, layout_)
    return p - y, np.maximum(p * (1 - p), 1e-6)


def test_objective():
    z = np.array([0.1, 0.6, -0.2, 0.3, 0.7])
    y = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
    lay = (np.array([0, 3]), np.array([3, 2]))
    g, h = objective(z, y, lay)
    for i in range(len(z)):
        a = z.copy()
        b = z.copy()
        a[i] += 1e-5
        b[i] -= 1e-5
        loss = lambda x: -np.dot(y, np.log(soft(x, lay)))
        assert abs((loss(a) - loss(b)) / 2e-5 - g[i]) < 1e-8
    assert np.all(h > 0) and np.allclose(np.add.reduceat(g, lay[0]), 0)
    assert np.allclose(soft(z + np.repeat([3.0, -4.0], lay[1]), lay), soft(z, lay))


def metric(a, p):
    lay = layout(a)
    starts, size = lay
    assert (
        np.all(np.isfinite(p))
        and np.all(p > 0)
        and np.allclose(np.add.reduceat(p, starts), 1, atol=1e-10)
    )
    y = a.y.to_numpy(float)
    assert np.all(np.add.reduceat(y, starts) == 1)
    # sorted numeric horse numbers: first max is deterministic, independent of result order
    mx = np.repeat(np.maximum.reduceat(p, starts), size)
    hit = p == mx
    # first tie per group
    idx = np.minimum.reduceat(np.where(hit, np.arange(len(p)), len(p)), starts)
    correct = y[idx]
    nr = len(starts)
    zero = a.horse_starts.to_numpy() == 0
    zero_winners = np.add.reduceat(y * zero, starts) > 0
    tie = np.add.reduceat(hit.astype(int), starts) > 1
    return {
        "races": nr,
        "hits": int(correct.sum()),
        "top1": float(correct.mean()),
        "nll": float(-np.log(p[y == 1]).mean()),
        "brier": float(np.sum((p - y) ** 2) / nr),
        "top_ties": int(tie.sum()),
        "zero_history_winner_races": int(zero_winners.sum()),
        "zero_history_winner_hits": int(correct[zero_winners].sum()),
    }


def actor_features(h, a):
    names = []
    for col in ["jockey_id", "trainer_id"]:
        valid = h[col].astype(str).str.fullmatch(r"[0-9]+") & h[col].astype(
            str
        ).str.strip("0").ne("")
        av = a[col].astype(str).str.fullmatch(r"[0-9]+") & a[col].astype(str).str.strip(
            "0"
        ).ne("")
        ix = PriorIndex(
            h.loc[valid, ["race_date", col, "win", "place"]],
            a[["race_date", col]],
            [col],
        )
        for suffix, val in [
            ("win_rate", (ix.aggregate("win", operation="sum") + 2) / (ix.count + 24)),
            (
                "place_rate",
                (ix.aggregate("place", operation="sum") + 6) / (ix.count + 24),
            ),
            ("log_count", np.log1p(ix.count)),
        ]:
            name = col + "_" + suffix
            a[name] = np.where(av, val, np.nan)
            names.append(name)
    for n in [*names[:2], *names[3:5]]:
        a[n + "_lowhist"] = a[n] * a.horse_starts.le(1).astype(float)
    return names + [n + "_lowhist" for n in [*names[:2], *names[3:5]]]


def encode(train, test, cols, cats):
    tr = train[cols].copy()
    te = test[cols].copy()
    for name in cols:
        if name in cats:
            a = tr[name].fillna("").astype(str)
            b = te[name].fillna("").astype(str)
            mapping = {v: i for i, v in enumerate(sorted(a.unique()))}
            tr[name] = a.map(mapping).fillna(-1).astype("int32")
            te[name] = b.map(mapping).fillna(-1).astype("int32")
        else:
            tr[name] = pd.to_numeric(tr[name], errors="raise").astype("float32")
            te[name] = pd.to_numeric(te[name], errors="raise").astype("float32")
    return tr, te


def fit(tr, te, cols, cats, params, mode):
    x, z = encode(tr, te, cols, cats)
    y = tr.y.to_numpy()
    ll = layout(te)
    if mode == "race_softmax":
        tl = layout(tr)

        def obj(y_true, raw):
            return objective(raw, y_true, tl)

        model = lgb.LGBMRegressor(**params, objective=obj)
        model.fit(x, y)
        p = soft(model.predict(z, raw_score=True), ll)
    else:
        model = lgb.LGBMClassifier(**params)
        weight = None
        if mode == "sparse_weight":
            # Race-level weight depends on prestart history availability, not winner status.
            weight = 1 + tr.horse_starts.le(1).groupby(tr.race_id).transform(
                "mean"
            ).to_numpy(float)
            weight /= weight.mean()
        model.fit(x, y, sample_weight=weight)
        raw = model.predict_proba(z)[:, 1]
        p = raw / np.repeat(np.add.reduceat(raw, ll[0]), ll[1])
    return p


def main():
    test_objective()
    before = {str(p.relative_to(ROOT)): sha(p) for p in PTR}
    sources = {
        str(p.relative_to(ROOT)): sha(p)
        for p in [
            F,
            V,
            O,
            S,
            M,
            OUT.parent / "conventional_stage1_actor_card_v1/run.py",
        ]
    }
    mf = json.loads(M.read_text(encoding="utf-8"))
    cols = mf["feature_columns"]
    cats = mf["categorical_columns"]
    params = mf["parameters"].copy()
    f = keys(pd.read_parquet(F))
    v = keys(
        pd.read_parquet(
            V,
            columns=K
            + [
                "race_date",
                "finish_position",
                "started",
                "race_kind",
                "jockey_id",
                "trainer_id",
            ],
        )
    )
    a = f.merge(v, on=K + ["race_date"], validate="one_to_one")
    assert len(a) == 806859
    a = a[a.race_kind.eq("FLAT") & a.started].copy()
    a["num"] = a.umaban.astype(int)
    a["y"] = a.finish_position.eq(1).astype(int)
    a = a.sort_values(["race_date", "race_id", "num"]).reset_index(drop=True)
    assert a.groupby("race_id").y.sum().eq(1).all()
    h = v[v.started & v.race_kind.eq("FLAT")].copy()
    h["win"] = h.finish_position.eq(1).astype(float)
    h["place"] = h.finish_position.le(3).astype(float)
    actors = actor_features(h, a)
    del h, v, f
    old = keys(pd.read_parquet(O))
    s = keys(pd.read_parquet(S, columns=K + ["outer_fold", "actor_priors"]))
    refs = old.merge(s, on=K + ["outer_fold"], validate="one_to_one")
    refs = refs[refs.outer_fold.isin(FOLDS)].copy()
    assert not refs.duplicated(K).any()
    arms = {
        "refit79": {"cols": cols, "mode": "binary"},
        "actor_direct": {"cols": cols + actors, "mode": "binary"},
        "sparse_weight": {"cols": cols + actors, "mode": "sparse_weight"},
        "race_softmax": {"cols": cols + actors, "mode": "race_softmax"},
    }
    splits = [
        {
            "fold": i,
            "start": str(refs.loc[refs.outer_fold.eq(i), "race_date"].min().date()),
            "end": str(refs.loc[refs.outer_fold.eq(i), "race_date"].max().date()),
        }
        for i in FOLDS
    ]
    config = {
        "status": "RUNNING",
        "scope": "3 fixed representative historic folds; exploratory only; flat-only refit control, previous OOF trained on original cohort",
        "sources": sources,
        "pointers_before": before,
        "folds": splits,
        "arms": arms,
        "params": params,
        "test_objective": "PASS",
        "gate": "vs Stage 1: A +0.5pp and NLL worsening <=0.2% or B +0.3pp and NLL improvement >=0.5%; Brier nonworse and 2/3 folds nonworse. Also require positive Top1 vs refit79.",
        "limitations": "Historical starter-conditioned current assignments; no live qualification. Fold selection fixed early/middle/late rather than independent holdout. No Stage 2 DROP inputs. Sparse weight = 1+race fraction prior starts<=1. Race-softmax diagonal Hessian approximation.",
    }
    save("experiment.json", config)
    print("READY", len(a), splits, flush=True)
    results = []
    preds = []
    for split in splits:
        i = split["fold"]
        start = pd.Timestamp(split["start"])
        r = refs[refs.outer_fold.eq(i)].copy()
        tr = a[a.race_date.lt(start)].copy()
        te = (
            a.merge(
                r[K + ["outer_fold", "prob_win", "actor_priors"]],
                on=K,
                validate="one_to_one",
            )
            .sort_values(["race_date", "race_id", "num"])
            .reset_index(drop=True)
        )
        assert len(te) == len(r) and tr.race_date.max() < te.race_date.min()
        assert tr.race_id.nunique() > 0 and set(te.race_id).isdisjoint(tr.race_id)
        pred = te[K + ["outer_fold", "prob_win", "actor_priors"]].copy()
        row = {
            "fold": i,
            "train_rows": len(tr),
            "original79": metric(te, te.prob_win.to_numpy()),
            "stage1": metric(te, te.actor_priors.to_numpy()),
            "arms": {},
        }
        for name, spec in arms.items():
            t = time.monotonic()
            p = fit(tr, te, spec["cols"], cats, params, spec["mode"])
            pred[name] = p
            row["arms"][name] = metric(te, p)
            print(
                "FIT",
                i,
                name,
                round(row["arms"][name]["top1"] * 100, 4),
                round(time.monotonic() - t, 1),
                flush=True,
            )
            save(
                "progress.json",
                {
                    "completed_folds": len(results),
                    "current_fold": row,
                    "total_folds": len(splits),
                    "completed": results,
                },
            )
        pred.to_parquet(OUT / f"fold_{i}.parquet", index=False)
        results.append(row)
        preds.append(pred)
        save(
            "progress.json",
            {
                "completed_folds": len(results),
                "total_folds": len(splits),
                "completed": results,
            },
        )
    pp = pd.concat(preds, ignore_index=True)
    target = (
        a.merge(pp, on=K, validate="one_to_one")
        .sort_values(["race_date", "race_id", "num"])
        .reset_index(drop=True)
    )
    base = metric(target, target.actor_priors.to_numpy())
    control = metric(target, target.refit79.to_numpy())
    orig = metric(target, target.prob_win.to_numpy())
    summary = {}
    for name in arms:
        m = metric(target, target[name].to_numpy())
        delta = 100 * (m["top1"] - base["top1"])
        nll = 100 * (1 - m["nll"] / base["nll"])
        stable = sum(r["arms"][name]["top1"] >= r["stage1"]["top1"] for r in results)
        keep = (
            ((delta >= 0.5 and nll >= -0.2) or (delta >= 0.3 and nll >= 0.5))
            and m["brier"] <= base["brier"]
            and stable >= 2
            and m["top1"] > control["top1"]
        )
        summary[name] = {
            "metrics": m,
            "top1_delta_stage1_pp": delta,
            "nll_improvement_stage1_pct": nll,
            "top1_delta_refit79_pp": 100 * (m["top1"] - control["top1"]),
            "nonworse_folds": stable,
            "decision": "CONTROL"
            if name == "refit79"
            else ("EXPLORATORY_KEEP" if keep else "DROP"),
        }
    assert before == {str(p.relative_to(ROOT)): sha(p) for p in PTR}
    for p, hsh in sources.items():
        assert sha(ROOT / p) == hsh
    pp.to_parquet(OUT / "predictions.parquet", index=False)
    save(
        "metrics.json",
        {
            "status": "EXPLORATION_COMPLETE",
            "original79": orig,
            "stage1": base,
            "refit79": control,
            "arms": summary,
            "folds": results,
            "source_and_pointers_unchanged": True,
        },
    )
    config["status"] = "EXPLORATION_COMPLETE"
    save("experiment.json", config)
    # Remove only the experiment's own redundant intermediates after consolidated artifact is saved.
    for i in FOLDS:
        (OUT / f"fold_{i}.parquet").unlink()
    print(
        "FINAL",
        json.dumps({"original79": orig, "stage1": base, "arms": summary}),
        flush=True,
    )


if __name__ == "__main__":
    main()
