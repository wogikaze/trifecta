"""Historical v3: birthday recovery exploration and graded rank auxiliary."""

import importlib.util
import json
import sqlite3
import sys  # noqa: F401
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
S3 = OUT.parent / "conventional_stage3_learning_v1"
S4 = OUT.parent / "conventional_stage4_joint_v1"
sp = importlib.util.spec_from_file_location("stage3", S3 / "run.py")
s = importlib.util.module_from_spec(sp)
sp.loader.exec_module(s)
K = s.K
# First fold produces strictly earlier OOF for the rank auxiliary combiner.
FOLDS = [1, 2, 6, 11]


def save(n, x):
    p = OUT / n
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(x, indent=2, ensure_ascii=False), encoding="utf-8")
    t.replace(p)


def recover_birth(v, a):
    db = ROOT / "data/race_database.db"
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=5) as c:
        c.execute("PRAGMA query_only=ON")
        p = pd.read_sql_query("SELECT horse_id,birthday FROM horse_profiles", c)
    p["horse_id"] = p.horse_id.astype(str)
    assert not p.horse_id.duplicated().any()
    p = p[p.horse_id.isin(v.horse_id)].copy()
    # Only fully matched date strings, valid date, and consistent identity birth-year.
    # The literal legacy marker is the common persisted mojibake of Japanese dates.
    text = p.birthday.fillna("").astype(str)
    parts = text.str.extract(
        r"^([0-9]{4})[^0-9]+([0-9]{1,2})[^0-9]+([0-9]{1,2})[^0-9]*$"
    )
    birth = pd.to_datetime(
        parts[0] + "-" + parts[1] + "-" + parts[2], format="%Y-%m-%d", errors="coerce"
    )
    p["birthday_recovered"] = birth.where(
        birth.dt.year.eq(pd.to_numeric(p.horse_id.str[:4], errors="coerce"))
    )
    # Consistency checks on all observed starts; invalid identity/date/age suppress the entire horse.
    h = v[["horse_id", "race_date", "sex_age"]].merge(
        p[["horse_id", "birthday_recovered"]],
        on="horse_id",
        how="left",
        validate="many_to_one",
    )
    age = pd.to_numeric(
        h.sex_age.astype(str).str.extract(r"([0-9]+)$")[0], errors="coerce"
    )
    b = h.birthday_recovered
    bad = b.notna() & (~b.lt(h.race_date) | ~(h.race_date.dt.year - b.dt.year).eq(age))
    p.loc[p.horse_id.isin(h.loc[bad, "horse_id"]), "birthday_recovered"] = pd.NaT
    p = p[["horse_id", "birthday_recovered", "birthday"]].sort_values("horse_id")
    p.to_parquet(OUT / "birth_reconstruction.parquet", index=False)
    a = a.merge(
        p[["horse_id", "birthday_recovered"]],
        on="horse_id",
        how="left",
        validate="many_to_one",
    )
    b = a.birthday_recovered
    a["birth_age_days"] = (a.race_date - b).dt.days.astype(float)
    a["birth_monthday"] = b.dt.month * 31 + b.dt.day
    assert not (a.birth_age_days.dropna() < 0).any()
    return a, {
        "profiles": len(p),
        "recoverable_horses": int(p.birthday_recovered.notna().sum()),
        "invalid_horses": int(h.loc[bad, "horse_id"].nunique()),
        "target_rows": len(a),
        "available_target_rows": int(b.notna().sum()),
        "source_sha": s.sha(OUT / "birth_reconstruction.parquet"),
        "qualification": "RECONSTRUCTED_DIGITS_ONLY; original pages not comprehensively verified. Historical exploratory only.",
    }


def fit_rank(tr, te, cols, cats, params):
    x, z = s.encode(tr, te, cols, cats)
    _, size = s.layout(tr)
    relevance = np.select(
        [tr.finish_position.eq(1), tr.finish_position.eq(2), tr.finish_position.eq(3)],
        [3, 2, 1],
        default=0,
    ).astype(int)
    model = lgb.LGBMRanker(**params)
    model.fit(x, relevance, group=size)
    raw = model.predict(z)
    assert np.isfinite(raw).all()
    return raw


def pool(tr, te, rank):
    # Calibrate and fit one rank contribution using earlier strictly OOF race forecasts.
    # Separate temperature-only control distinguishes rank information from calibration.
    x = np.column_stack([np.log(tr.race_softmax.to_numpy()), tr.rank_raw.to_numpy()])
    z = np.column_stack([np.log(te.race_softmax.to_numpy()), te.rank_raw.to_numpy()])
    y = tr.y.to_numpy(float)
    lay = s.layout(tr)
    n = len(lay[0])
    if not rank:
        x = x[:, :1]
        z = z[:, :1]

    def obj(w):
        p = s.soft(x @ w, lay)
        penalty = 0.001 * ((w[0] - 1) ** 2 + np.sum(w[1:] ** 2))
        offset = w.copy()
        offset[0] -= 1
        return float(-np.dot(y, np.log(p)) / n + penalty), x.T @ (
            p - y
        ) / n + 0.002 * offset

    opt = minimize(
        obj,
        np.array([1.0, 0.0] if rank else [1.0]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.25, 2.0)] + ([(0.0, 2.0)] if rank else []),
        options={"maxiter": 100, "ftol": 1e-11},
    )
    assert opt.success, opt.message
    return s.soft(z @ opt.x, s.layout(te)), opt.x.tolist()


def main():
    s.test_objective()
    before = {str(p.relative_to(ROOT)): s.sha(p) for p in s.PTR}
    sources = {
        str(p.relative_to(ROOT)): s.sha(p)
        for p in [
            s.F,
            s.V,
            s.M,
            S3 / "run.py",
            S4 / "win_predictions.parquet",
            S4 / "win_metrics.json",
            ROOT / "raceai_system/order_models.py",
        ]
    }
    m = json.loads(s.M.read_text(encoding="utf-8"))
    cols = m["feature_columns"]
    cats = m["categorical_columns"]
    params = m["parameters"]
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
                "sex_age",
            ],
        )
    )
    a = f.merge(v, on=K + ["race_date"], validate="one_to_one")
    a = a[a.race_kind.eq("FLAT") & a.started].copy()
    a["num"] = a.umaban.astype(int)
    a["y"] = a.finish_position.eq(1).astype(int)
    a = a.sort_values(["race_date", "race_id", "num"]).reset_index(drop=True)
    assert len(a) == 792186 and a.groupby("race_id").y.sum().eq(1).all()
    h = v[v.started & v.race_kind.eq("FLAT")].copy()
    h["win"] = h.finish_position.eq(1).astype(float)
    h["place"] = h.finish_position.le(3).astype(float)
    actors = s.actor_features(h, a)
    cols = cols + actors
    a, birth = recover_birth(h, a)
    a = a.sort_values(["race_date", "race_id", "num"]).reset_index(drop=True)
    del f, v, h
    rankparams = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "eval_at": [1, 2, 3],
        "label_gain": [0, 1, 3, 7],
        "n_estimators": 360,
        "learning_rate": 0.035,
        "num_leaves": 31,
        "min_child_samples": 80,
        "subsample": 0.9,
        "colsample_bytree": 0.85,
        "reg_lambda": 0.5,
        "random_state": 42,
        "n_jobs": 2,
        "verbosity": -1,
        "deterministic": True,
        "force_col_wise": True,
        "device_type": "cpu",
    }
    ref = s.keys(pd.read_parquet(S4 / "win_predictions.parquet"))
    ref = (
        a.merge(ref, on=K, validate="one_to_one")
        .sort_values(["race_date", "race_id", "num"])
        .reset_index(drop=True)
    )
    assert len(ref) == 565601 and ref.race_id.nunique() == 39812
    config = {
        "status": "RUNNING",
        "sources": sources,
        "pointers_before": before,
        "folds": FOLDS,
        "first_fold_calibration_only": 1,
        "scope": "historical reconstruction, exposed 3 evaluation folds; no forward/prod",
        "birth": birth,
        "rank_parameters": rankparams,
        "arms": {
            "birthday": "89 inputs plus actual age days and monthday; original records not certified",
            "rank_aux": "graded LambdaRank 3,2,1,0; fit positive coefficient and base log probability scale only on earlier saved OOF",
            "temperature_control": "fit base log probability scale on same earlier OOF",
        },
        "gate": "A +0.5pp and NLL degradation <=0.2% OR B +0.3pp and NLL improvement >=0.5%; Brier nonworse; >=2/3 nonworse folds; rank additionally improves NLL and Top1 vs temperature control",
    }
    save("experiment.json", config)
    print("READY", birth, flush=True)
    hist = []
    preds = []
    results = []
    for i in FOLDS:
        te = ref[ref.outer_fold.eq(i)].copy()
        tr = a[a.race_date.lt(te.race_date.min())].copy()
        assert tr.race_date.max() < te.race_date.min()
        t = time.monotonic()
        te["rank_raw"] = fit_rank(tr, te, cols, cats, rankparams)
        print("RANK_READY", i, round(time.monotonic() - t, 1), flush=True)
        if i == 1:
            te[K + ["outer_fold", "race_softmax", "rank_raw"]].to_parquet(
                OUT / "rank_calibration_fold1.parquet", index=False
            )
            hist.append(
                te[
                    K
                    + [
                        "race_date",
                        "num",
                        "y",
                        "horse_starts",
                        "race_softmax",
                        "rank_raw",
                    ]
                ]
            )
            continue
        prior = pd.concat(hist, ignore_index=True)
        assert prior.race_date.max() < te.race_date.min()
        p = te[K + ["outer_fold", "race_softmax", "rank_raw"]].copy()
        row = {
            "fold": i,
            "baseline": s.metric(te, te.race_softmax.to_numpy()),
            "arms": {},
            "coefficients": {},
        }
        for name, rank in [("temperature_control", False), ("rank_aux", True)]:
            q, w = pool(prior, te, rank)
            p[name] = q
            row["arms"][name] = s.metric(te, q)
            row["coefficients"][name] = w
        t = time.monotonic()
        q = s.fit(
            tr,
            te,
            cols + ["birth_age_days", "birth_monthday"],
            cats,
            params,
            "race_softmax",
        )
        p["birthday"] = q
        row["arms"]["birthday"] = s.metric(te, q)
        print(
            "FOLD",
            i,
            "base",
            round(row["baseline"]["top1"] * 100, 4),
            {k: round(v["top1"] * 100, 4) for k, v in row["arms"].items()},
            "birth_sec",
            round(time.monotonic() - t, 1),
            flush=True,
        )
        p.to_parquet(OUT / f"fold_{i}.parquet", index=False)
        preds.append(p)
        results.append(row)
        hist.append(
            te[
                K
                + ["race_date", "num", "y", "horse_starts", "race_softmax", "rank_raw"]
            ]
        )
        save("progress.json", {"completed": results})
    pp = pd.concat(preds, ignore_index=True)
    target = (
        a.merge(pp, on=K, validate="one_to_one")
        .sort_values(["race_date", "race_id", "num"])
        .reset_index(drop=True)
    )
    base = s.metric(target, target.race_softmax.to_numpy())
    summary = {}
    ctrl = s.metric(target, target.temperature_control.to_numpy())
    for name in ["birthday", "temperature_control", "rank_aux"]:
        x = s.metric(target, target[name].to_numpy())
        dp = 100 * (x["top1"] - base["top1"])
        dn = 100 * (1 - x["nll"] / base["nll"])
        stable = sum(z["arms"][name]["top1"] >= z["baseline"]["top1"] for z in results)
        yes = (
            ((dp >= 0.5 and dn >= -0.2) or (dp >= 0.3 and dn >= 0.5))
            and x["brier"] <= base["brier"]
            and stable >= 2
        )
        if name == "rank_aux":
            yes = yes and x["top1"] > ctrl["top1"] and x["nll"] < ctrl["nll"]
        summary[name] = {
            "metrics": x,
            "delta_pp": dp,
            "nll_improvement_pct": dn,
            "nonworse_folds": stable,
            "decision": "CONTROL"
            if name == "temperature_control"
            else ("EXPLORATORY_KEEP" if yes else "DROP"),
        }
    assert before == {str(p.relative_to(ROOT)): s.sha(p) for p in s.PTR}
    assert all(s.sha(ROOT / p) == hsh for p, hsh in sources.items())
    pp.to_parquet(OUT / "predictions.parquet", index=False)
    save(
        "metrics.json",
        {
            "status": "EXPLORATION_COMPLETE",
            "baseline": base,
            "arms": summary,
            "folds": results,
            "birth": birth,
            "source_and_pointers_unchanged": True,
        },
    )
    config["status"] = "EXPLORATION_COMPLETE"
    save("experiment.json", config)
    print("FINAL", json.dumps({"baseline": base, "arms": summary}), flush=True)


if __name__ == "__main__":
    main()
