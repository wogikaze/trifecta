"""Repaired-input legacy neural experts; reuse original network and top3 PL engine."""

import hashlib  # noqa: F401
import importlib.util
import json
import os  # noqa: F401
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
BASE = ROOT / "research/active"
sys.path.insert(0, str(ROOT))
from raceai_system import (  # noqa: E402
    champion_attention_aux as att,  # noqa: F401
)
from raceai_system import (  # noqa: E402
    champion_raw_context as raw,
)
from raceai_system import (  # noqa: E402
    full_history_pl as engine,
)
from raceai_system import (  # noqa: E402
    race_context_pl as ctx,
)

S = BASE / "conventional_stage3_learning_v1"
sp = importlib.util.spec_from_file_location("stage3", S / "run.py")
s = importlib.util.module_from_spec(sp)
sp.loader.exec_module(s)
K = s.K
FOLDS = list(range(3, 12))
OLD_FOLDS = [3, 7, 11]
OLD = OUT.parent / "neural_retrain_v1"
ARMS = {"deepsets": ctx._new_model}
EPOCHS = 25


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def save(n, x):
    p = OUT / n
    t = p.with_suffix(".tmp")
    t.write_text(
        json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    t.replace(p)


def pack(frame, manifest, prep, labels):
    # Adapt existing cache contract to repaired actual-starter cohort, without historic cutoff.
    block = frame.sort_values(["race_date", "race_id", "num"]).copy()
    assert block.index.is_unique and not block.duplicated(K).any()
    nums = np.ascontiguousarray(
        prep["numeric"].transform(block[manifest["numeric_columns"]]), dtype=np.float32
    )
    cats = np.ascontiguousarray(
        prep["categorical"].transform(block[manifest["categorical_columns"]]) + 1,
        dtype=np.int64,
    )
    vocab = prep["categorical"].named_steps["encoder"].categories_
    assert np.isfinite(nums).all() and np.all(cats >= 0)
    for i, v in enumerate(vocab):
        assert cats[:, i].max() <= len(v)
    g = block.groupby("race_id", sort=False)
    sizes = g.size().to_numpy()
    offsets = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    assert g.race_date.nunique().eq(1).all()
    top = np.zeros((len(sizes), 3), dtype=np.int16)
    if labels:
        finish = block.finish_position.to_numpy()
        for i in range(3):
            pos = np.flatnonzero(finish == i + 1)
            assert len(pos) == len(sizes) and np.array_equal(
                np.searchsorted(offsets[1:], pos, side="right"), np.arange(len(sizes))
            )
            top[:, i] = pos - offsets[:-1]
    day = g.race_date.first().to_numpy().astype("datetime64[D]").astype(np.int32)
    m = {
        "categorical_columns": manifest["categorical_columns"],
        "statistics": {
            "categorical_vocabularies": dict(
                zip(manifest["categorical_columns"], [v.tolist() for v in vocab])
            )
        },
    }
    return engine.FullHistoryCache(
        Path("."), m, nums, cats, offsets, day, top, {}
    ), block


def metric(a, q):
    return s.metric(a, q)


def simplex(x, prior):
    def fun(w):
        p = x @ w
        return float(-np.log(p).mean() + 0.01 * ((w - prior) ** 2).sum() / 2), -(
            x / p[:, None]
        ).mean(0) + 0.01 * (w - prior)

    res = minimize(
        fun,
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
        options={"ftol": 1e-12, "maxiter": 200},
    )
    assert res.success, res.message
    w = np.maximum(res.x, 0)
    return w / w.sum()


def main():
    torch.set_num_threads(2)
    # Existing deterministic GPU engine requires CUDA's deterministic workspace.
    assert torch.cuda.is_available()
    E = BASE / "conventional_context_ensemble_v2"
    ev = read(E / "verification.json")
    assert ev["status"] == "PASS"
    for n, h in ev["outputs"].items():
        assert s.sha(E / n) == h, n
    paths = [
        s.F,
        s.V,
        s.M,
        S / "run.py",
        E / "predictions.parquet",
        E / "verification.json",
        BASE / "conventional_legacy_reuse_v1/prediction_screen_v1/summary.json",
    ]
    prior = read(OLD / "verification.json")
    assert prior["status"] == "PASS"
    for n, h in prior["outputs"].items():
        assert s.sha(OLD / n) == h, n
    paths += (
        [OLD / "verification.json", OLD / "experiment.json", OLD / "metrics.json"]
        + [
            OLD / f"deepsets_{i}.{ext}"
            for i in OLD_FOLDS
            for ext in ["parquet", "json", "pt"]
        ]
        + [OLD / f"prep_{i}.joblib" for i in OLD_FOLDS]
    )
    paths += [
        ROOT / "raceai_system" / n
        for n in [
            "champion_raw_context.py",
            "champion_attention_aux.py",
            "race_context_pl.py",
            "full_history_pl.py",
            "champion_deepsets_meta.py",
            "champion_transfer.py",
        ]
    ]
    sources = {str(p.relative_to(ROOT)): s.sha(p) for p in paths}
    fw = BASE / "conventional_stage5_forward_v1"
    protected = {
        str(p.relative_to(ROOT)): s.sha(p)
        for p in s.PTR
        + [fw / "manifest.json", fw / "candidate.txt"]
        + list(fw.glob("????-??-??/receipt.json"))
        + list(fw.glob("????-??-??/predictions.parquet"))
    }
    cfg = {
        "status": "RUNNING",
        "sources": sources,
        "protected": protected,
        "folds": FOLDS,
        "calibration_fold": 3,
        "evaluation_folds": FOLDS[1:],
        "epochs": EPOCHS,
        "policy": "Unchanged DeepSets and top3 PL optimizer, GPU, fixed 25 epochs; repaired 89 inputs; reuse verified folds 3,7,11 exactly; add folds 4,5,6,8,9,10; train before evaluation dates only; exclude ambiguous top3 and incomplete top3 in training, never drop evaluation races; fixed seven-model pool control; blend ratios learned on prior available OOF only, NLL + .01 L2 toward equal; fold3 calibration only, no fold2 fixed-pool predictions available; historical exposed data; no tuning or promotion",
        "gate": "historical screen: A +.5pp NLL degradation <=.2% or B +.3pp NLL improvement >=.5%; Brier nonworse; >=6 of 8 scored folds nonworse (75% consistency)",
    }
    if (OUT / "experiment.json").exists():
        old = read(OUT / "experiment.json")
        assert (
            old["sources"] == sources
            and old["protected"] == protected
            and old["policy"] == cfg["policy"]
        )
    save("experiment.json", cfg)
    mf = read(s.M)
    cols = mf["feature_columns"]
    cats = mf["categorical_columns"]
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
    cols = cols + s.actor_features(h, a)
    del f, v, h
    manifest = {
        "feature_columns": cols,
        "categorical_columns": cats,
        "numeric_columns": [c for c in cols if c not in cats],
    }
    assert len(cols) == 89 and set(cols).isdisjoint(
        K + ["finish_position", "y", "race_date"]
    )
    ref = s.keys(
        pd.read_parquet(E / "predictions.parquet", columns=K + ["outer_fold", "fixed"])
    )
    ref = (
        a.merge(ref[ref.outer_fold.isin(FOLDS)], on=K, validate="one_to_one")
        .sort_values(["race_date", "race_id", "num"])
        .reset_index(drop=True)
    )
    assert ref.race_id.nunique() == 32479
    feats = a[["race_id", "finish_position"]]  # noqa: F841
    eligible = pd.Series(True, index=a.index)
    for i in [1, 2, 3]:
        eligible &= a.finish_position.eq(i).groupby(a.race_id).transform("sum").eq(1)
    print(
        "READY",
        len(a),
        len(cols),
        "eligible training races",
        a.loc[eligible, "race_id"].nunique(),
        flush=True,
    )
    rows = []
    for fold in FOLDS:
        te = ref[ref.outer_fold.eq(fold)].copy()
        before = a.race_date.lt(te.race_date.min())
        tr = a[before & eligible].copy()
        assert tr.race_date.max() < te.race_date.min()
        if fold in OLD_FOLDS:
            dest = OLD / f"deepsets_{fold}.parquet"
            r = read(dest.with_suffix(".json"))
            q = pd.read_parquet(dest)
            assert s.sha(dest) == r["sha256"] and q[K].equals(
                te[K].reset_index(drop=True)
            )
            assert (
                r["train_races"] == tr.race_id.nunique()
                and r["train_max"] == str(tr.race_date.max().date())
                and r["test_min"] == str(te.race_date.min().date())
            )
            rows.append(te.merge(q[K + ["deepsets"]], on=K, validate="one_to_one"))
            print("REUSED", fold, flush=True)
            continue
        prep = raw.preprocessing(tr, manifest)
        cache, block = pack(tr, manifest, prep, True)
        test, z = pack(te, manifest, prep, False)
        assert z[K].equals(te[K])
        del block
        p = te[K + ["outer_fold", "fixed"]].copy()
        for name, factory in ARMS.items():
            dest = OUT / f"{name}_{fold}.parquet"
            receipt = dest.with_suffix(".json")
            if dest.exists():
                r = read(receipt)
                assert (
                    s.sha(dest) == r["sha256"]
                    and r["train_max"] == str(tr.race_date.max().date())
                    and r["test_min"] == str(te.race_date.min().date())
                )
                q = pd.read_parquet(dest)
                assert q[K].equals(te[K].reset_index(drop=True))
                p[name] = q[name].to_numpy()
            else:
                t = time.monotonic()
                model, device = engine._fit_fixed(
                    cache,
                    np.arange(len(cache.dates)),
                    42,
                    "gpu",
                    EPOCHS,
                    OUT,
                    model_factory=factory,
                )
                model.eval()
                score = raw.utilities(model, test)
                prob = s.soft(score, s.layout(te))
                assert np.isfinite(prob).all() and (prob > 0).all()
                q = te[K].reset_index(drop=True).copy()
                q["raw"] = score
                q[name] = prob
                q.to_parquet(dest, index=False)
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "manifest": manifest,
                        "numeric_count": cache.numeric.shape[1],
                        "category_sizes": model.category_sizes,
                    },
                    OUT / f"{name}_{fold}.pt",
                )
                r = {
                    "arm": name,
                    "fold": fold,
                    "train_races": len(cache.dates),
                    "excluded_train_races": int(
                        a.loc[before, "race_id"].nunique() - len(cache.dates)
                    ),
                    "train_max": str(tr.race_date.max().date()),
                    "test_min": str(te.race_date.min().date()),
                    "test_races": te.race_id.nunique(),
                    "sha256": s.sha(dest),
                    "device": device,
                    "epochs": EPOCHS,
                    "metrics": metric(te, prob),
                }
                save(receipt.name, r)
                p[name] = prob
                print(
                    "FIT_DONE",
                    name,
                    fold,
                    json.dumps(r),
                    "seconds",
                    round(time.monotonic() - t, 1),
                    flush=True,
                )
                del model
        joblib.dump(prep, OUT / f"prep_{fold}.joblib")
        rows.append(
            te.merge(
                p.drop(columns=["outer_fold", "fixed"]), on=K, validate="one_to_one"
            )
        )
        save(
            "progress.json",
            {
                "new_completed": sorted(p.name for p in OUT.glob("deepsets_*.json")),
                "total_new": 6,
            },
        )
        del tr, cache, test, prep
    full = (
        pd.concat(rows, ignore_index=True)
        .sort_values(["race_date", "race_id", "num"])
        .reset_index(drop=True)
    )
    pred = []
    foldrows = []
    names = ["fixed", "deepsets"]
    full[K + ["outer_fold", "fixed", "deepsets"]].to_parquet(
        OUT / "component_predictions.parquet", index=False
    )
    for fold in FOLDS[1:]:
        tr = full[full.outer_fold.lt(fold)]
        te = full[full.outer_fold.eq(fold)].copy()
        assert tr.race_date.max() < te.race_date.min()
        for variant, cs in [("deep_pool", names)]:
            w = simplex(
                tr.loc[tr.y.eq(1), cs].to_numpy(), np.full(len(cs), 1 / len(cs))
            )
            te[variant] = te[cs].to_numpy() @ w
            if variant == "deep_pool":
                record = {}
            record[variant] = {"components": cs, "weights": w.tolist()}
        foldrows.append(
            {
                "fold": fold,
                "train_races": tr.race_id.nunique(),
                "weights": record,
                "metrics": {
                    n: metric(te, te[n].to_numpy()) for n in names + list(record)
                },
            }
        )
        pred.append(te)
    z = pd.concat(pred, ignore_index=True)
    b = metric(z, z.fixed.to_numpy())
    arms = {}
    for n in names[1:] + ["deep_pool"]:
        m = metric(z, z[n].to_numpy())
        dp = 100 * (m["top1"] - b["top1"])
        dn = 100 * (1 - m["nll"] / b["nll"])
        stable = sum(
            r["metrics"][n]["top1"] >= r["metrics"]["fixed"]["top1"] for r in foldrows
        )
        keep = (
            ((dp >= 0.5 and dn >= -0.2) or (dp >= 0.3 and dn >= 0.5))
            and m["brier"] <= b["brier"]
            and stable >= 6
        )
        arms[n] = {
            "metrics": m,
            "delta_pp": dp,
            "nll_improvement_pct": dn,
            "nonworse_folds": stable,
            "decision": "EXPLORATORY_KEEP" if keep else "DROP",
        }
    assert all(s.sha(ROOT / p) == h for p, h in {**sources, **protected}.items())
    z[K + ["outer_fold"] + names + ["deep_pool"]].to_parquet(
        OUT / "predictions.parquet", index=False
    )
    save(
        "metrics.json",
        {
            "status": "EXPLORATION_COMPLETE",
            "baseline": b,
            "arms": arms,
            "folds": foldrows,
        },
    )
    cfg["status"] = "EXPLORATION_COMPLETE"
    save("experiment.json", cfg)
    print("FINAL", json.dumps({"baseline": b, "arms": arms}), flush=True)


if __name__ == "__main__":
    main()
