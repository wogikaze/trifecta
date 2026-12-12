"""Stage7 continuation: prior individual horse forecast reversals; fixed chronological screen."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[5]
OUT = Path(__file__).resolve().parent
PRE = OUT.parent
BASE = PRE.parent.parent
K = ["race_id", "umaban", "horse_id"]
P = BASE / "conventional_context_ensemble_v2/predictions.parquet"
F = ROOT / "data/features/jra79/features.parquet"
V = ROOT / "data/curated/jra_results_v3/corrected_results.parquet"
COLS = [
    "horse_starts",
    "days_since_last_race",
    "distance_change",
    "surface_switch",
    "last3_mean_finish_percentile",
]
CHECK = [7, 8, 9, 10]
L2 = 0.01
CONTROL = [
    "log_probability",
    "rank_fraction",
    "rank_field",
    "log_starts",
    "log_rest",
    "distance_change",
    "surface_switch",
    "last3_mean_finish_percentile",
]
HISTORY = [
    "support",
    "past_rank_error",
    "past_win_error",
    "last_rank_error",
    "rank_history_interaction",
    "switch_history_interaction",
]


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(n, x):
    p = OUT / n
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(x, indent=2, allow_nan=False), encoding="utf-8")
    t.replace(p)


def load(p, cols):
    a = pd.read_parquet(p, columns=cols)
    for k in K:
        a[k] = a[k].astype(str)
    return a


def data(last):
    p = load(P, K + ["outer_fold", "fixed"])
    p = p[p.outer_fold.between(3, last)].copy()
    a = p.merge(load(F, K + COLS), on=K, validate="one_to_one").merge(
        load(V, K + ["race_date", "finish_position", "started", "race_kind"]),
        on=K,
        validate="one_to_one",
    )
    assert len(a) == len(p) and a.started.all() and a.race_kind.eq("FLAT").all()
    a["date"] = pd.to_datetime(a.race_date).dt.normalize()
    a["num"] = a.umaban.astype(int)
    a["y"] = a.finish_position.eq(1).astype(int)
    a = a.sort_values(["race_id", "fixed", "num"], ascending=[True, False, True])
    g = a.groupby("race_id", sort=False)
    a["n"] = g.race_id.transform("size")
    a["rank_fraction"] = g.cumcount() / (a.n - 1)
    assert (
        a.n.ge(2).all()
        and g.y.sum().eq(1).all()
        and g.fixed.sum().sub(1).abs().max() < 1e-10
    )
    assert (
        a.finish_position.between(1, a.n).all()
        and not a.duplicated(["date", "horse_id"]).any()
    )
    a["rank_error"] = a.rank_fraction - (a.finish_position - 1) / (a.n - 1)
    a["win_error"] = a.y - a.fixed
    a = a.sort_values(["horse_id", "date", "race_id"]).reset_index(drop=True)
    h = a.groupby("horse_id", sort=False)
    a["previous_date"] = h.date.shift(1)
    assert (a.previous_date.isna() | a.previous_date.lt(a.date)).all()
    count = h.cumcount().clip(upper=5)
    a["support"] = count / 5
    for c, n in [("rank_error", "past_rank_error"), ("win_error", "past_win_error")]:
        prior = h[c].shift(1)
        avg = (
            prior.groupby(a.horse_id, sort=False)
            .rolling(5, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
            .reindex(a.index)
        )
        a[n] = avg.fillna(0) * count / (count + 3)
    a["last_rank_error"] = h.rank_error.shift(1).fillna(0)
    a["rank_history_interaction"] = a.rank_fraction * a.past_rank_error
    a["switch_history_interaction"] = a.surface_switch.fillna(0) * a.past_rank_error
    a["log_probability"] = np.log(a.fixed)
    a["rank_field"] = a.rank_fraction * (a.n - 14) / 4
    a["log_starts"] = np.log1p(a.horse_starts.clip(lower=0))
    a["log_rest"] = np.log1p(a.days_since_last_race.clip(lower=0))
    assert np.isfinite(a[HISTORY]).all().all()
    # Independently reconstruct the prior five records for a deterministic sample.
    ids = np.random.default_rng(42).choice(len(a), size=200, replace=False)
    for i in ids:
        row = a.iloc[i]
        hist = a.loc[a.horse_id.eq(row.horse_id) & a.date.lt(row.date)].tail(5)
        n = len(hist)
        assert abs(row.support - n / 5) < 1e-12
        for c, name in [
            ("rank_error", "past_rank_error"),
            ("win_error", "past_win_error"),
        ]:
            expected = hist[c].mean() * n / (n + 3) if n else 0
            assert abs(row[name] - expected) < 1e-12
        assert abs(row.last_rank_error - (hist.rank_error.iloc[-1] if n else 0)) < 1e-12
    return a.sort_values(["date", "race_id", "num"]).reset_index(drop=True)


def encode(tr, te, cols):
    x = tr[cols].to_numpy(float)
    z = te[cols].to_numpy(float)
    x = np.where(np.isfinite(x), x, np.nan)
    z = np.where(np.isfinite(z), z, np.nan)
    med = np.nanmedian(x, axis=0)
    med = np.where(np.isfinite(med), med, 0)
    sd = np.nanstd(x, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1)

    def enc(q):
        return np.c_[
            np.clip((np.where(np.isnan(q), med, q) - med) / sd, -5, 5),
            np.isnan(q).astype(float),
        ]

    return enc(x), enc(z)


def normal(logits, r, n):
    mx = np.full(n, -np.inf)
    np.maximum.at(mx, r, logits)
    v = np.exp(logits - mx[r])
    return v / np.bincount(r, weights=v, minlength=n)[r]


def fit(tr, te, cols):
    x, z = encode(tr, te, cols)
    r = pd.factorize(tr.race_id, sort=False)[0]
    n = tr.race_id.nunique()
    p = np.log(tr.fixed.to_numpy())
    y = tr.y.to_numpy()

    def fun(w):
        q = normal(p + x @ w, r, n)
        return float(-np.log(q[y == 1]).mean() + L2 * (w @ w) / 2), x.T @ (
            q - y
        ) / n + L2 * w

    opt = minimize(
        fun,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 200, "ftol": 1e-12, "gtol": 1e-7},
    )
    assert opt.success and np.max(np.abs(fun(opt.x)[1])) < 1e-5, opt.message
    q = normal(
        np.log(te.fixed.to_numpy()) + z @ opt.x,
        pd.factorize(te.race_id, sort=False)[0],
        te.race_id.nunique(),
    )
    return q, {
        "columns": cols,
        "weights": opt.x.tolist(),
        "train_objective": float(opt.fun),
        "max_gradient": float(np.max(np.abs(fun(opt.x)[1]))),
    }


def measure(t, c):
    p = t[c].to_numpy()
    y = t.y.to_numpy()
    n = t.race_id.nunique()
    assert (
        np.isfinite(p).all()
        and (p > 0).all()
        and t.groupby("race_id")[c].sum().sub(1).abs().max() < 1e-10
    )
    top = (
        t.sort_values(["race_id", c, "num"], ascending=[True, False, True])
        .drop_duplicates("race_id")
        .set_index("race_id")
    )
    return {
        "races": n,
        "hits": int(top.y.sum()),
        "top1": float(top.y.mean()),
        "nll": float(-np.log(p[y == 1]).mean()),
        "brier": float(((p - y) ** 2).sum() / n),
    }, top.y


def metrics(t):
    b, bh = measure(t, "fixed")
    out = {"fixed": b}
    for c in ["control", "horse_history"]:
        m, h = measure(t, c)
        h = h.reindex(bh.index)
        m.update(
            gain=int((h.eq(1) & bh.eq(0)).sum()),
            loss=int((h.eq(0) & bh.eq(1)).sum()),
            delta_pp=100 * (m["top1"] - b["top1"]),
            nll_improvement_pct=100 * (1 - m["nll"] / b["nll"]),
        )
        assert m["gain"] - m["loss"] == m["hits"] - b["hits"]
        out[c] = m
    return out


def evaluate(a, fold):
    tr = a[a.outer_fold.lt(fold)]
    te = a[a.outer_fold.eq(fold)].copy()
    assert tr.date.max() < te.date.min()
    info = {}
    for c, cols in [("control", CONTROL), ("horse_history", CONTROL + HISTORY)]:
        te[c], info[c] = fit(tr, te, cols)
    m = metrics(te)
    row = {
        "fold": fold,
        "train_races": tr.race_id.nunique(),
        "train_max": str(tr.date.max().date()),
        "test_min": str(te.date.min().date()),
        "history_covered_rows": int(te.support.gt(0).sum()),
        "test_rows": len(te),
        "fits": info,
        "metrics": m,
    }
    return row, te


def gate(m, stable, minstable):
    b = m["fixed"]
    q = m["horse_history"]
    c = m["control"]
    return (
        (
            (q["delta_pp"] >= 0.5 and q["nll_improvement_pct"] >= -0.2)
            or (q["delta_pp"] >= 0.3 and q["nll_improvement_pct"] >= 0.5)
        )
        and q["brier"] <= b["brier"]
        and stable >= minstable
        and q["top1"] > c["top1"]
        and q["nll"] < c["nll"]
    )


def reconcile(path, a, expected):
    z = load(path, K + ["outer_fold", "fixed", "control", "horse_history"] + HISTORY)
    cols = K + ["outer_fold", "fixed", "num", "y"] + HISTORY
    t = z.merge(
        a[cols],
        on=K + ["outer_fold"],
        validate="one_to_one",
        suffixes=("", "_reference"),
    )
    assert len(t) == len(z)
    for n in ["fixed"] + HISTORY:
        assert np.array_equal(t[n], t[n + "_reference"])
    assert metrics(t) == expected


def main():
    t = time.monotonic()
    prior = read(PRE / "verification.json")
    assert prior["status"] == "PASS" and prior["reserved_fold_not_scored"]
    for n, h in prior["outputs"].items():
        assert sha(PRE / n) == h
    bv = read(P.parent / "verification.json")
    assert bv["status"] == "PASS" and sha(P) == bv["outputs"]["predictions.parquet"]
    sources = {
        str(p.relative_to(ROOT)): sha(p)
        for p in [
            P,
            F,
            V,
            P.parent / "verification.json",
            PRE / "verification.json",
            PRE / "decision.md",
            PRE / "metrics.json",
        ]
    }
    protected = {
        str(p.relative_to(ROOT)): sha(p)
        for p in [
            ROOT / "models" / n
            for n in [
                "active_bundle.json",
                "prediction_win_active.json",
                "operational_heads_active.json",
            ]
        ]
    }
    cfg = {
        "status": "RUNNING",
        "hypothesis": "Individual horses exhibit persistent out-of-fold forecast rank errors and win errors; these past errors may identify rank reversals independent of current prestart context.",
        "sources": sources,
        "protected": protected,
        "control": CONTROL,
        "history": HISTORY,
        "policy": "Strict previous-date history only; previous results within scoring fold can be used for historical walk-forward features as they become known, never for coefficient fitting. Prior five saved OOF races per horse only; no old rejected rule changes; missing history zero plus support. Same ridge conditional race likelihood and preprocessing in matched control; fixed L2 .01; all starters, no hyperparameter search. Fold3-6 prior learning, sequential 7-10 screen; fold11 reserved unless gate passes. All historical folds exposed in past projects; actual-starter roster.",
        "gate": "A +.5pp and NLL degradation <=.2% or B +.3pp and NLL improvement >=.5%; Brier nonworse; >=3/4 nonworse periods; must also beat matched control in Top1 and NLL.",
    }
    assert not (OUT / "experiment.json").exists()
    save("experiment.json", cfg)
    a = data(10)
    rows = []
    parts = []
    print("HISTORY_READY", len(a), int(a.support.gt(0).sum()), flush=True)
    for fold in CHECK:
        row, z = evaluate(a, fold)
        rows.append(row)
        parts.append(z)
        print("FOLD", fold, json.dumps(row["metrics"]), flush=True)
    z = pd.concat(parts, ignore_index=True)
    m = metrics(z)
    assert m["fixed"]["hits"] == 4205 and m["fixed"]["races"] == 14631
    stable = sum(
        r["metrics"]["horse_history"]["hits"] >= r["metrics"]["fixed"]["hits"]
        for r in rows
    )
    keep = gate(m, stable, 3)
    cols = K + ["outer_fold", "fixed", "control", "horse_history"] + HISTORY
    z[cols].to_parquet(OUT / "predictions.parquet", index=False)
    reconcile(OUT / "predictions.parquet", a, m)
    result = {
        "status": "SCREEN_COMPLETE",
        "screen": m,
        "folds": rows,
        "nonworse_folds": stable,
        "history_covered_rows": int(z.support.gt(0).sum()),
        "screen_rows": len(z),
        "reserved_fold_evaluated": False,
        "screen_decision": "KEEP" if keep else "DROP",
    }
    save("metrics.json", result)
    if keep:
        cfg["status"] = "FROZEN_FOR_FOLD11"
        cfg["screen_sha256"] = sha(OUT / "metrics.json")
        save("experiment.json", cfg)
        a = data(11)
        row, z = evaluate(a, 11)
        fm = metrics(z)
        result.update(final=fm, final_fold=row, reserved_fold_evaluated=True)
        z[cols].to_parquet(OUT / "reserved_predictions.parquet", index=False)
        reconcile(OUT / "reserved_predictions.parquet", a, fm)
        result["decision"] = (
            "EXPLORATORY_KEEP"
            if gate(fm, int(fm["horse_history"]["hits"] >= fm["fixed"]["hits"]), 1)
            else "DROP"
        )
    else:
        result["decision"] = "DROP"
    assert all(sha(ROOT / n) == h for n, h in {**sources, **protected}.items())
    result["status"] = "COMPLETE"
    result["seconds"] = round(time.monotonic() - t, 2)
    save("metrics.json", result)
    cfg["status"] = "COMPLETE"
    save("experiment.json", cfg)
    lines = [
        "# Stage 7 continuation: individual horse forecast error history - "
        + result["decision"],
        "",
        "Prior five saved out-of-fold starts per horse; previous date strictly earlier; coefficients fitted on preceding folds only. Matched conditional likelihood control. No parameter tuning.",
        "",
        "| Arm | Top1 | Hits | NLL | Brier |",
        "|---|---:|---:|---:|---:|",
    ]
    for n, q in m.items():
        lines.append(
            f"| {n} | {100 * q['top1']:.4f}% | {q['hits']} | {q['nll']:.6f} | {q['brier']:.6f} |"
        )
    lines += [
        "",
        f"Screen nonworse folds: {stable}/4. Reserved fold11 scored: {result['reserved_fold_evaluated']}.",
        "200 sampled histories reconstructed independently; saved scores, roster, metrics, source/protected hashes checked. No independent refit. Earlier results inside each evaluation fold allowed only as chronological features. Historical exposed dates and actual starter roster; no prospective claim. No production or shared data changes.",
    ]
    (OUT / "decision.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    names = [
        "run.py",
        "experiment.json",
        "metrics.json",
        "predictions.parquet",
        "decision.md",
    ] + (["reserved_predictions.parquet"] if keep else [])
    save(
        "verification.json",
        {
            "status": "PASS",
            "history_sample_count": 200,
            "strict_prior_date_check": "PASS",
            "saved_scores_metrics": "PASS",
            "source_protected_hashes": "PASS",
            "reserved_fold_evaluated": result["reserved_fold_evaluated"],
            "outputs": {n: sha(OUT / n) for n in names},
        },
    )
    print(
        "FINAL",
        json.dumps(
            {k: v for k, v in result.items() if k not in ["folds", "final_fold"]}
        ),
        flush=True,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
