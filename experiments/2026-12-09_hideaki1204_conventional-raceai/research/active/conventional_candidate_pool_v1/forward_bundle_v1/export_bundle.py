"""Authorized fixed-recipe export. No collection, production access or prospective scoring."""

import gc
import importlib.util
import json
import os
import sys  # noqa: F401
import time  # noqa: F401
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

D = Path(__file__).resolve().parent
P = D.parent
I = P / "independent_refit_v1"
spec = importlib.util.spec_from_file_location("fresh_recipe", I / "run.py")
f = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f)
R, B, s, K, e, v3, deep, h, hier, pool, skill, meta = (
    f.R,
    f.B,
    f.s,
    f.K,
    f.e,
    f.v3,
    f.deep,
    f.h,
    f.hier,
    f.pool,
    f.skill,
    f.meta,
)
from raceai_system import champion_transfer as transfer  # noqa: E402

sha, read, sort = f.sha, f.read, f.sort


def save(n, x):
    p = D / n
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(x, indent=2, allow_nan=False), encoding="utf-8")
    t.replace(p)


def encoding(a, cols, cats):
    return {
        c: {v: i for i, v in enumerate(sorted(a[c].fillna("").astype(str).unique()))}
        for c in cols
        if c in cats
    }


def matrix(a, cols, enc):
    return pd.DataFrame(
        {
            c: a[c].fillna("").astype(str).map(enc[c]).fillna(-1).astype("int32")
            if c in enc
            else pd.to_numeric(a[c], errors="raise").astype("float32")
            for c in cols
        },
        index=a.index,
    )


def bind(p):
    return {"path": str(p.relative_to(R)), "sha256": sha(p)}


def verify(b):
    p = (R / b["path"].replace(chr(92), "/")).resolve()
    if not p.is_relative_to(R.resolve()) or sha(p).lower() != b["sha256"].lower():
        raise ValueError(f"Artifact path or hash mismatch: {p}")
    return p


def status(p, phase, **kw):
    p.update(phase=phase, **kw)
    save("progress.json", p)
    print(phase, kw, flush=True)


def terminal_hierarchy(a, groups, obs, state, support):
    # Exact last day update of original diagonal filter, from verified per-day prior states.
    err = obs - state.sum(axis=1)
    out = {}
    for j, g in enumerate(groups):
        z = pd.DataFrame(
            {
                g: a[g].astype(str),
                "date": a.date,
                "r": err[:, 0],
                "w": err[:, 1],
                "mr": state[:, j, 0],
                "mw": state[:, j, 1],
                "n": support[:, j],
            }
        )
        z = z[z.date.eq(z.groupby(g).date.transform("max"))]
        q = z.groupby(g, sort=False).agg(
            r=("r", "sum"),
            w=("w", "sum"),
            mr=("mr", "first"),
            mw=("mw", "first"),
            n=("n", "first"),
            k=("n", "size"),
        )
        count = q.n + q.k
        out[g] = {
            str(k): [float(x), float(y), int(n)]
            for k, x, y, n in zip(
                q.index,
                q.mr + q.r / (hier.PRIOR[g] + count),
                q.mw + q.w / (hier.PRIOR[g] + count),
                count,
            )
        }
    latest = (
        a.sort_values(["date", "race_id", "num"])
        .groupby("horse_id", sort=False)
        .tail(5)
    )
    hist = {
        str(k): z[["rank_error", "win_error"]].to_numpy().tolist()
        for k, z in latest.groupby("horse_id", sort=False)
    }
    return {"asof": "2026-08-16", "crossed": out, "horse_errors": hist}


def main():
    assert not (D / "manifest.json").exists()
    torch.set_num_threads(2)
    original = read(I / "experiment.json")
    m = read(I / "metrics.json")
    assert (
        original["status"] == "HISTORICAL_REFIT_COMPLETE"
        and m["status"] == "HISTORICAL_REFIT_COMPLETE"
    )
    assert sha(I / "fresh_predictions.parquet") == m["fresh_predictions_sha256"]
    for k, w in {**original["sources"], **original["protected"]}.items():
        assert sha(R / k) == w, k
    paths = [
        *I.glob("base_*.parquet"),
        *I.glob("*_02.parquet"),
        *I.glob("deepsets_*.parquet"),
        I / "fresh_fixed.parquet",
        I / "fresh_predictions.parquet",
        I / "skill_features_fresh.parquet",
        I / "rank_calibration.json",
        I / "fixed_weights.json",
        I / "metrics.json",
        I / "experiment.json",
    ]
    bindings = {str(p.relative_to(R)): sha(p) for p in set(paths)}
    protected = {
        str(p.relative_to(R)): sha(p)
        for p in s.PTR
        + [P / "decision.md", P / "verification.json", P / "predictions.parquet"]
    }
    cfg = {
        "status": "EXPORT_RUNNING",
        "cutoff": "2026-08-16",
        "seed": 42,
        "epochs": 25,
        "threads": 2,
        "sources": {**original["sources"], **bindings},
        "protected": protected,
        "recipe_code": bind(Path(__file__)),
        "models": {},
        "calibration": {},
        "state_gap": "no retrospective residual updates after 2026-08-16",
        "historical_pit": "NOT_CERTIFIED",
        "prospective_enrollment": False,
    }
    prog = {
        "status": "RUNNING",
        "completed_fits": [],
        "planned_fits": 10,
        "calibrations": [],
    }
    save("export_contract.json", cfg)
    status(prog, "LOAD")
    mf = read(s.M)
    rp = original["rank_parameters"]
    featurepaths = {
        n: B / ("conventional_" + folder + "_v1") / file
        for n, (folder, file) in e.COMP.items()
    }
    ff = s.keys(pd.read_parquet(s.F))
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
    a = ff.merge(v, on=K + ["race_date"], validate="one_to_one")
    a = a[a.started & a.race_kind.eq("FLAT")].copy()
    a["num"] = a.umaban.astype(int)
    a["y"] = a.finish_position.eq(1).astype(int)
    a = sort(a)
    assert (
        len(a) == 792186
        and a.race_id.nunique() == 55375
        and a.race_date.max() == pd.Timestamp(cfg["cutoff"])
    )
    hist = v[v.started & v.race_kind.eq("FLAT")].copy()
    hist["win"] = hist.finish_position.eq(1).astype(float)
    hist["place"] = hist.finish_position.le(3).astype(float)
    cols = mf["feature_columns"] + s.actor_features(hist, a)
    cats = mf["categorical_columns"]
    assert len(cols) == 89
    sample = a.iloc[: min(200, len(a))].copy()
    enc = encoding(a, cols, cats)
    old = B / "conventional_stage5_forward_v1"
    oldm = read(old / "manifest.json")
    try:
        assert (
            oldm["feature_columns"] == cols
            and oldm["categorical_columns"] == cats
            and oldm["encoding"] == enc
            and oldm["parameters"] == original["softmax_parameters"]
        )
        assert (
            oldm["train_rows"] == len(a)
            and oldm["train_races"] == a.race_id.nunique()
            and oldm["train_end"] == cfg["cutoff"]
        )
        assert all(sha(R / k) == w for k, w in oldm["sources"].items())
        assert all(
            oldm["sources"][k] == w
            for k, w in original["sources"].items()
            if k in oldm["sources"]
        )
        booster = lgb.Booster(model_file=str(verify(oldm["model"])))
        x = matrix(sample, cols, enc)
        _, expected = s.encode(a, sample, cols, cats)
        assert (
            x.equals(expected)
            and booster.feature_name() == cols
            and booster.current_iteration()
            == original["softmax_parameters"]["n_estimators"]
        )
        u = booster.predict(x, raw_score=True, num_threads=2)
        assert np.isfinite(u).all() and np.array_equal(
            u, booster.predict(x, raw_score=True, num_threads=2)
        )
        reuse = True
    except (AssertionError, ValueError, FileNotFoundError) as exc:
        reuse = False
        prog["planned_fits"] = 11
        status(prog, "SOFTMAX_REFIT_REQUIRED", reason=str(exc))
        x = matrix(a, cols, enc)
        lay = s.layout(a)
        model = lgb.LGBMRegressor(
            **original["softmax_parameters"],
            objective=lambda y, raw: s.objective(raw, y, lay),
        )
        model.fit(x, a.y.to_numpy())
        booster = model.booster_
        del x, model
        prog["completed_fits"].append("race_softmax")
    booster.save_model(str(D / "race_softmax.txt"))
    check = lgb.Booster(model_file=str(D / "race_softmax.txt"))
    x = matrix(sample, cols, enc)
    assert np.array_equal(
        booster.predict(x, raw_score=True, num_threads=2),
        check.predict(x, raw_score=True, num_threads=2),
    )
    save("race_softmax_encoding.json", enc)
    cfg["models"]["race_softmax"] = {
        "model": bind(D / "race_softmax.txt"),
        "encoding": bind(D / "race_softmax_encoding.json"),
        "cols": cols,
        "reused": reuse,
        "train_rows": len(a),
        "source_manifest": bind(old / "manifest.json") if reuse else None,
    }
    save("export_contract.json", cfg)
    status(prog, "SOFTMAX_READY", reused=reuse)
    del booster, check, x
    ex = s.keys(pd.read_parquet(featurepaths["expanded_rank"])).merge(
        v, on=K + ["race_date"], validate="one_to_one"
    )
    assert len(ex) == 82611 and ex.started.all() and ex.race_kind.eq("FLAT").all()
    ex["num"] = ex.umaban.astype(int)
    ex["y"] = ex.finish_position.eq(1).astype(int)
    both = sort(pd.concat([a.drop(columns=cols[-10:]), ex], ignore_index=True))
    assert len(both) == 874797
    assert s.actor_features(hist, both) == cols[-10:]
    del ff, v, hist, ex
    gc.collect()
    for name in e.NAMES:
        if name == "rank_aux":
            data = a
            cc = cols
        elif name == "expanded_rank":
            data = both
            cc = cols
        else:
            z = s.keys(pd.read_parquet(featurepaths[name]))
            extra = [c for c in z.columns if c not in K + ["race_date"]]
            data = sort(a.merge(z, on=K + ["race_date"], validate="one_to_one"))
            assert len(data) == len(a)
            cc = cols + extra
            del z
        en = encoding(data, cc, cats)
        x = matrix(data, cc, en)
        _, sz = s.layout(data)
        relevance = np.select(
            [
                data.finish_position.eq(1),
                data.finish_position.eq(2),
                data.finish_position.eq(3),
            ],
            [3, 2, 1],
            default=0,
        ).astype(int)
        model = lgb.LGBMRanker(**rp)
        model.fit(x, relevance, group=sz)
        model.booster_.save_model(str(D / (name + ".txt")))
        save(name + "_encoding.json", en)
        reload = lgb.Booster(model_file=str(D / (name + ".txt")))
        assert reload.feature_name() == cc and np.array_equal(
            model.predict(x.iloc[:200]), reload.predict(x.iloc[:200], num_threads=2)
        )
        cfg["models"][name] = {
            "model": bind(D / (name + ".txt")),
            "encoding": bind(D / (name + "_encoding.json")),
            "cols": cc,
            "train_rows": len(data),
        }
        prog["completed_fits"].append(name)
        save("export_contract.json", cfg)
        status(prog, "RANK_READY", name=name)
        del model, reload, x, sz, relevance, data
        if name == "expanded_rank":
            del both
        gc.collect()
    base = sort(
        pd.concat(
            [pd.read_parquet(I / f"base_{i:02}.parquet") for i in range(1, 12)],
            ignore_index=True,
        )
    )
    assert base.race_date.max() == pd.Timestamp(cfg["cutoff"])
    _, w = v3.pool(
        base, base.iloc[: int(base.groupby("race_id", sort=False).size().iloc[0])], True
    )
    cfg["calibration"]["rank"] = w
    prog["calibrations"].append("rank")
    fixed = sort(pd.read_parquet(I / "fresh_fixed.parquet"))
    assert len(fixed) == 458339
    b2 = sort(base[base.outer_fold.eq(2)].copy())
    w2 = read(I / "rank_calibration.json")["2"]
    b2["rank_aux"] = s.soft(
        w2[0] * np.log(b2.race_softmax.to_numpy()) + w2[1] * b2.rank_raw.to_numpy(),
        s.layout(b2),
    )
    for n in e.COMP:
        q = pd.read_parquet(I / f"{n}_02.parquet", columns=K + [n])
        b2 = b2.merge(q, on=K, validate="one_to_one")
    wins = pd.concat([b2, fixed], ignore_index=True)
    wins = wins[wins.y.eq(1)]
    cfg["calibration"]["fixed"] = e.optimize(
        wins[e.NAMES].to_numpy(), np.full(len(e.NAMES), 1 / len(e.NAMES)), 0.01
    ).tolist()
    prog["calibrations"].append("fixed")
    final = sort(
        pd.read_parquet(I / "fresh_predictions.parquet").rename(
            columns={"date": "race_date"}
        )
    )
    cfg["calibration"]["pool"] = pool.weights(
        final[final.outer_fold.ge(4)], pool.COMP
    ).tolist()
    prog["calibrations"].append("pool")
    cfg["calibration"]["fixed_names"] = e.NAMES
    cfg["calibration"]["pool_names"] = pool.COMP
    del base, b2, wins, final
    save("export_contract.json", cfg)
    status(prog, "CALIBRATION_READY")
    raw, engine, ctx = deep.raw, deep.engine, deep.ctx
    dmf = {
        "feature_columns": cols,
        "categorical_columns": cats,
        "numeric_columns": [c for c in cols if c not in cats],
    }
    for n in (1, 2, 3):
        assert a.finish_position.eq(n).groupby(a.race_id).transform("sum").eq(1).all()
    prep = raw.preprocessing(a, dmf)
    cache, _ = deep.pack(a, dmf, prep, True)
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
    torch.save(
        {
            "state_dict": model.state_dict(),
            "manifest": dmf,
            "numeric_count": cache.numeric.shape[1],
            "category_sizes": model.category_sizes,
        },
        D / "deepsets.pt",
    )
    joblib.dump(prep, D / "deepsets_prep.joblib")
    tc, tb = deep.pack(
        a.iloc[: int(a.groupby("race_id", sort=False).size().iloc[0])], dmf, prep, False
    )
    got = raw.utilities(model, tc)
    clone = ctx._new_model(tc)
    clone.load_state_dict(
        torch.load(D / "deepsets.pt", weights_only=True)["state_dict"]
    )
    assert np.array_equal(got, raw.utilities(clone, tc))
    cfg["models"]["deepsets"] = {
        "model": bind(D / "deepsets.pt"),
        "encoding": bind(D / "deepsets_prep.joblib"),
        "cols": cols,
        "train_rows": len(a),
    }
    del prep, cache, model, clone, tc, tb, _
    torch.cuda.empty_cache()
    gc.collect()
    prog["completed_fits"].append("deepsets")
    save("export_contract.json", cfg)
    status(prog, "DEEP_READY")
    z = pd.read_parquet(I / "skill_features_fresh.parquet")
    ds = pd.concat(
        [pd.read_parquet(I / f"deepsets_{i:02}.parquet") for i in range(3, 12)],
        ignore_index=True,
    )
    p = sort(
        fixed.merge(ds, on=K + ["outer_fold"], validate="one_to_one").merge(
            z, on=K + ["race_date"], validate="one_to_one"
        )
    )
    p["field_size"] = p.groupby("race_id").race_id.transform("size")
    p["is_win"] = p.y
    C = e.NAMES + ["deepsets"] + skill.FEATURES
    estimator = transfer.disable_internal_holdout(transfer.stack_pipeline("histgb", 42))
    estimator.fit(p[C], p.y.astype(int))
    joblib.dump(estimator, D / "meta_skill.joblib")
    assert np.array_equal(
        estimator.predict_proba(p[C].iloc[:200]),
        joblib.load(D / "meta_skill.joblib").predict_proba(p[C].iloc[:200]),
    )
    cfg["models"]["meta_skill"] = {
        "model": bind(D / "meta_skill.joblib"),
        "cols": C,
        "train_rows": len(p),
        "train_races": p.race_id.nunique(),
    }
    prog["completed_fits"].append("meta_skill")
    save("export_contract.json", cfg)
    status(prog, "META_READY")
    del estimator, p, ds, z, fixed
    gc.collect()
    h.P = I / "fresh_fixed.parquet"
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
        h.load(
            B / "conventional_ability_variation_stage2/inputs.parquet", K + ["is_turf"]
        ),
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
    ha["pace_proxy"] = ha.groupby("race_id").pace_opponents_prior_early_z.transform(
        "mean"
    )
    ha = ha.sort_values(["date", "race_id", "num"]).reset_index(drop=True)
    yy = ha[["rank_error", "win_error"]].to_numpy(float)
    groups = list(hier.PRIOR)
    state, support = hier.state(ha, groups, yy)
    assert hier.replay(ha, groups, yy, state, support) > 0
    save(
        "hierarchy_initial_state.json",
        terminal_hierarchy(ha, groups, yy, state, support),
    )
    sc = []
    for i, g in enumerate(groups):
        for k, t in enumerate(["rank", "win"]):
            n = "crossed_" + g + "_" + t
            ha[n] = state[:, i, k]
            sc.append(n)
        n = "crossed_" + g + "_support"
        ha[n] = np.log1p(support[:, i])
        sc.append(n)
    extra = []
    for g in groups:
        for target in ["rank", "win"]:
            n = "crossed_" + g + "_" + target
            rel = ha[n] - ha.groupby("race_id")[n].transform("mean")
            for c in ["pace_other_front_share", "field_finish_delta", "surface_switch"]:
                dest = n + "_x_" + c
                ha[dest] = rel * ha[c].fillna(0)
                extra.append(dest)
    hc = h.CONTROL + h.HISTORY + hier.CONTEXT + sc + extra
    assert len(hc) == 54
    xx = ha[hc].to_numpy(float)
    xx = np.where(np.isfinite(xx), xx, np.nan)
    med = np.nanmedian(xx, axis=0)
    med = np.where(np.isfinite(med), med, 0)
    sd = np.nanstd(xx, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1)
    del xx
    t = ha.iloc[: int(ha.groupby("race_id", sort=False).size().iloc[0])].copy()
    pr, fit = h.fit(ha, t, hc)
    ww = np.asarray(fit["weights"])
    x = t[hc].to_numpy(float)
    x = np.where(np.isfinite(x), x, np.nan)
    x = np.c_[
        np.clip((np.where(np.isnan(x), med, x) - med) / sd, -5, 5),
        np.isnan(x).astype(float),
    ]
    assert np.allclose(
        pr,
        h.normal(
            np.log(t.fixed.to_numpy()) + x @ ww,
            pd.factorize(t.race_id, sort=False)[0],
            t.race_id.nunique(),
        ),
        atol=1e-14,
        rtol=0,
    )
    save(
        "hierarchy.json",
        {
            "cols": hc,
            "med": med.tolist(),
            "sd": sd.tolist(),
            "weights": fit["weights"],
            "train_races": ha.race_id.nunique(),
            "max_gradient": fit["max_gradient"],
        },
    )
    cfg["models"]["crossed_context"] = {
        "model": bind(D / "hierarchy.json"),
        "state": bind(D / "hierarchy_initial_state.json"),
        "cols": hc,
        "train_rows": len(ha),
    }
    prog["completed_fits"].append("crossed_context")
    save("export_contract.json", cfg)
    status(prog, "HIERARCHY_READY")
    del ha, yy, state, support, a
    gc.collect()
    assert (
        len(prog["completed_fits"]) == prog["planned_fits"]
        and len(prog["calibrations"]) == 3
    )
    assert all(sha(R / k) == v for k, v in {**cfg["sources"], **protected}.items())
    for n, rec in cfg["models"].items():
        for key in ("model", "encoding", "state"):
            if key in rec:
                verify(rec[key])
    cfg.update(
        status="FROZEN_EXPORT_COMPLETE_NOT_ENROLLED",
        frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        fits=prog["completed_fits"],
    )
    save("manifest.json", cfg)
    status(prog, "COMPLETE", status="COMPLETE")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
