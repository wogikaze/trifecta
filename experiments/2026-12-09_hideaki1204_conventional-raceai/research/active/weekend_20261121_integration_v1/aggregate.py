"""Saved-OOF integration. Fixed market priority; selection/fits on earlier folds only."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

D = Path(__file__).resolve().parent
B = D.parent
P = B / "conventional_candidate_pool_v1"
K = ["race_id", "umaban", "horse_id"]


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def save(n, a):
    (D / n).write_text(json.dumps(a, indent=2, allow_nan=False), encoding="utf8")


def key(a):
    for k in K:
        a[k] = a[k].astype(str)
    return a


def main():
    t = time.monotonic()
    a = (
        key(
            pd.read_parquet(
                P / "independent_refit_v1/fresh_predictions.parquet",
                columns=K + ["date", "outer_fold", "num", "y", "pool_all"],
            )
        )
        .sort_values(["race_id", "num"])
        .reset_index(drop=True)
    )
    idx = pd.MultiIndex.from_frame(a[K])
    N = len(a)
    starts = np.r_[
        0, np.flatnonzero(a.race_id.to_numpy()[1:] != a.race_id.to_numpy()[:-1]) + 1
    ]
    sizes = np.diff(np.r_[starts, N])
    y = a.y.to_numpy(bool)
    f = a.outer_fold.to_numpy()
    Y = y[starts]  # noqa: F841
    assert len(starts) == 32479

    def load(path, cols):
        q = key(pd.read_parquet(B / path, columns=K + cols))
        assert not q.duplicated(K).any()
        q = q.set_index(K).reindex(idx)
        assert q.notna().all().all()
        return q

    base = a.pool_all.to_numpy()
    q = load(
        "conventional_new_sources_cycle36_v1/incremental_comparison_v1/predictions.parquet",
        ["A", "C", "w_applied", "x_applied", "new_applied", "old_day_applied"],
    )
    best = q.C.to_numpy()
    assert np.array_equal(q.A, base)
    market = (q.w_applied | q.x_applied | q.new_applied).to_numpy()
    day = q.old_day_applied.to_numpy()  # noqa: F841
    assert (market == np.repeat(market[starts], sizes)).all()

    def metric(p, rs=None):
        if rs is None:
            rs = np.ones(len(starts), bool)
        mx = np.repeat(np.maximum.reduceat(p, starts), sizes)
        top = np.minimum.reduceat(np.where(p == mx, np.arange(N), N), starts)
        h = y[top]
        w = np.repeat(rs, sizes)
        return dict(
            races=int(rs.sum()),
            hits=int(h[rs].sum()),
            top1=float(h[rs].mean()),
            nll=float(-np.log(p[y & w]).mean()),
            brier=float(np.sum((p[w] - y[w]) ** 2) / rs.sum()),
        )

    def normal(z):
        exp = np.exp(z - np.repeat(np.maximum.reduceat(z, starts), sizes))
        return exp / np.repeat(np.add.reduceat(exp, starts), sizes)

    def market_keep(p):
        return np.where(market, best, p)

    def rows(p):
        return {
            "full": metric(p),
            "nonmarket": metric(p, ~market[starts]),
            "folds": {str(j): metric(p, f[starts] == j) for j in range(3, 12)},
        }

    # Known candidate policies, independently defined before fitting. Day correction sources overlap.
    prior = load(
        "conventional_candidate_pool_v1/prior_meeting_day_c_v1/predictions.parquet",
        ["prior_day", "eligible"],
    )
    pr = prior.prior_day.to_numpy()
    pe = np.abs(pr - base) > 1e-15
    pe = np.repeat(np.logical_or.reduceat(pe, starts), sizes)
    intr = load(
        "conventional_new_sources_cycle6_v1/intraday_bias_v1/predictions.parquet",
        ["intraday", "applied"],
    )
    ip = intr.intraday.to_numpy()
    ie = intr.applied.to_numpy()
    assert np.array_equal(best[~market], ip[~market])
    arms = {
        "A": base,
        "C36": best,
        "prior_first": market_keep(np.where(pe, pr, ip)),
        "intraday_first": market_keep(np.where(ie, ip, pr)),
        "day_equal": market_keep(
            np.where(pe & ie, (pr + ip) / 2, np.where(pe, pr, ip))
        ),
    }
    # Broad unique saved prior-only forecasts. Exclude direct/indirect market from nonmarket arm,
    # duplicate bindings, nonprestart sources and already-rejected new indices (keep ordinary controls).
    # Sources validated upstream. This is retrospective exploration of previously exposed folds.
    inv = read(D / "inventory.json")["positive"]
    policy = {
        "conventional_candidate_pool_v1/prior_meeting_day_c_v1/predictions.parquet": (
            "prior_day",
            ["prior_day", "control"],
        ),
        "conventional_new_sources_cycle6_v1/intraday_bias_v1/predictions.parquet": (
            "intraday",
            ["intraday", "static_control"],
        ),
        "conventional_new_information_integration_v1/predictions.parquet": (
            "prior_day_pedigree",
            ["additive", "interaction"],
        ),
        "conventional_new_sources_cycle15_v1/breeder_cohort_readiness_v1/step2/predictions.parquet": (
            "breeder",
            ["B", "C"],
        ),
        "conventional_new_sources_cycle8_v1/independent_index_v3/predictions.parquet": (
            "physical_history",
            ["B"],
        ),
        "conventional_new_sources_cycle8_v1/ability_repeatability_v1/predictions.parquet": (
            "rank_history",
            ["B"],
        ),
        "conventional_new_sources_cycle8_v1/independent_index_v4/predictions.parquet": (
            "rank_history",
            ["B", "C"],
        ),
        "conventional_new_sources_cycle7_v1/incident_v1/expanded_pdf_format_v2/predictions.parquet": (
            "incident",
            ["incident", "coverage_control"],
        ),
        "conventional_new_sources_cycle6_v1/pedigree_identity_v1/predictions.parquet": (
            "pedigree",
            ["surface_control"],
        ),
        "conventional_pedigree_v1/direct_recovery_v2/predictions.parquet": (
            "pedigree",
            ["pedigree"],
        ),
        "conventional_new_sources_cycle5_v1/pedigree_v1/predictions.parquet": (
            "pedigree",
            ["parent_control", "structure"],
        ),
        "conventional_day_training_v1/spatial_moisture_style_v1/predictions.parquet": (
            "weather",
            ["B"],
        ),
        "conventional_new_information_integration_v1/wind_direction_style_v1/predictions.parquet": (
            "weather",
            ["B"],
        ),
        "conventional_new_sources_cycle5_v1/weather_v1/formal_predictions.parquet": (
            "weather",
            ["weather"],
        ),
        "conventional_new_sources_cycle6_v1/prior_day_integration_v1/predictions.parquet": (
            "weather_prior",
            ["B_generic", "B_additive", "B_conditioned"],
        ),
        "conventional_new_sources_cycle8_v1/workout_race_gap_v1/predictions.parquet": (
            "workout",
            ["B", "D"],
        ),
        "conventional_new_sources_cycle7_v1/workout_effort_v1/predictions.parquet": (
            "workout",
            ["clock_control", "effort_clock"],
        ),
        "conventional_new_sources_cycle8_v1/workout_partner_v1/predictions.parquet": (
            "workout",
            ["B", "C"],
        ),
        "conventional_new_sources_cycle7_v1/equipment_v1/predictions.parquet": (
            "equipment",
            ["coverage_control", "incident"],
        ),
        "conventional_new_sources_cycle7_v1/auction_price_v1/predictions.parquet": (
            "auction",
            ["coverage_control"],
        ),
        "conventional_new_sources_cycle4_v1/predictions.parquet": (
            "section",
            ["closing_control", "sections"],
        ),
        "proprietary_indicators_cycle11_v1/jockey_return_reproducibility_v1/predictions.parquet": (
            "actor_history",
            ["B", "D"],
        ),
    }
    # Do not fit a candidate weight using later evaluation folds. Family choice for each fold uses
    # earlier labels only; no per-race oracle. Require positive earlier nonmarket marginal hit gain.
    families = {}
    entries = []  # noqa: F841
    seen = {}
    inventory = []
    for r in inv:
        path = r["path"].replace("\\", "/")
        col = r["col"]
        if path not in policy or col not in policy[path][1]:
            inventory.append(
                {
                    **r,
                    "use": "excluded_or_parent_duplicate",
                    "reason": "market branch overlap, duplicate, unapproved index, or unmatched/obsolete source",
                }
            )
            continue
        z = load(path, [col])[col].to_numpy()
        assert (
            np.isfinite(z).all()
            and (z > 0).all()
            and np.max(abs(np.add.reduceat(z, starts) - 1)) < 1e-5
        )
        z = np.where(market, base, z)
        digest = hashlib.sha256(z.tobytes()).hexdigest()
        name = path + ":" + col
        if digest in seen:
            inventory.append({**r, "use": "exact_duplicate", "of": seen[digest]})
            continue
        seen[digest] = name
        family = policy[path][0]
        families.setdefault(family, []).append((name, z))
        inventory.append({**r, "use": "eligible_family", "family": family})
    # Add baseline and unconditionally known day branches to each fold selection;
    # use family candidates only where their earlier hit counts and NLL improve over prior baseline.
    records = []
    p_sel = best.copy()
    p_stack = best.copy()
    p_blend = best.copy()
    for j in range(4, 12):
        tr = (f[starts] < j) & ~market[starts]
        te = (f == j) & ~market
        assert a.date[f < j].max() < a.date[f == j].min()
        bm = metric(base, tr)
        chosen = []
        for family, ls in families.items():
            kval = [(metric(z, tr), name, z) for name, z in ls]
            kval.sort(key=lambda r: (-r[0]["hits"], r[0]["nll"], r[1]))
            m, name, z = kval[0]
            if m["hits"] > bm["hits"] and m["nll"] <= bm["nll"]:
                chosen.append((family, name, z, m))
        # One robust equal-prediction mixture of earlier-positive families; retain C36 on no candidates.
        if chosen:
            mat = np.column_stack([best] + [z for _, _, z, _ in chosen])
            p_blend[te] = mat[te].mean(1)
            # earlier-only convex probability stacking, slight shrink toward base C36 weights.
            winners = y & np.repeat(tr, sizes)
            W = mat[winners]
            k = W.shape[1]
            priorw = np.zeros(k)
            priorw[0] = 1

            def loss(w):
                v = W @ w
                return float(
                    -np.log(v).mean() + 0.001 * np.sum((w - priorw) ** 2)
                ), -np.mean(W / v[:, None], axis=0) + 0.002 * (w - priorw)

            fit = minimize(
                loss,
                priorw,
                jac=True,
                bounds=[(0, 1)] * k,
                constraints=[
                    {
                        "type": "eq",
                        "fun": lambda w: w.sum() - 1,
                        "jac": lambda w: np.ones(k),
                    }
                ],
                method="SLSQP",
                options={"maxiter": 100, "ftol": 1e-10},
            )
            assert fit.success, fit.message
            p_stack[te] = mat[te] @ fit.x
            # earlier-fold choice of whole nonmarket policy. No scoring of target outcome for routing.
            opts = (
                [("C36", best)]
                + [(name, z) for _, name, z, _ in chosen]
                + [(n, p) for n, p in arms.items() if n not in ("A", "C36")]
            )
            opt = sorted(
                [(metric(p, tr), n, p) for n, p in opts],
                key=lambda r: (-r[0]["hits"], r[0]["nll"], r[1]),
            )[0]
            p_sel[te] = opt[2][te]
            records.append(
                {
                    "fold": j,
                    "train_races": int(tr.sum()),
                    "chosen": [
                        {"family": x[0], "name": x[1], "prior": x[3]} for x in chosen
                    ],
                    "stack_weights": fit.x.tolist(),
                    "select": opt[1],
                }
            )
        else:
            records.append(
                {
                    "fold": j,
                    "train_races": int(tr.sum()),
                    "chosen": [],
                    "stack_weights": [1.0],
                    "select": "C36",
                }
            )
    arms.update(
        {
            "earlier_family_equal": p_blend,
            "earlier_family_stack": p_stack,
            "earlier_policy_select": p_sel,
        }
    )
    for name, p in arms.items():
        assert (
            np.isfinite(p).all()
            and np.all(p > 0)
            and np.max(abs(np.add.reduceat(p, starts) - 1)) < 1e-5
        )
        if name not in ("A", "C36"):
            assert np.array_equal(p[market], best[market])
    out = {name: rows(p) for name, p in arms.items()}
    a["market"] = market
    a["intraday_applied"] = ie
    a["prior_day_applied"] = pe
    for name, p in arms.items():
        a[name] = p
    a[
        K
        + [
            "date",
            "outer_fold",
            "num",
            "y",
            "market",
            "intraday_applied",
            "prior_day_applied",
        ]
        + list(arms)
    ].to_parquet(D / "predictions.parquet", index=False)
    save(
        "aggregation_metrics.json",
        {
            "metrics": out,
            "family_count": len(families),
            "arms": sum(map(len, families.values())),
            "inventory": inventory,
            "fold_selection": records,
            "policy": "Market priority immutable; fixed previous-day and intraday recipes plus earlier-fold-only family selection/convex NLL weights. Historical archive/actual-starter/90min timing approximation inherited; all folds previously exposed. No source re-collection or current outcome routing. New fit selection limited to earlier labels. No claim independent prospective efficacy.",
            "seconds": time.monotonic() - t,
        },
    )
    for name, r in out.items():
        print("ARM", name, json.dumps(r["full"]), r["nonmarket"]["hits"], flush=True)
    print(
        "FAMILIES",
        len(families),
        sum(map(len, families.values())),
        "SECONDS",
        time.monotonic() - t,
        flush=True,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
