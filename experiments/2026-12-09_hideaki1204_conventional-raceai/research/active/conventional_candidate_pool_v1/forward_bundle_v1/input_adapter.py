"""Offline-only input preparation and smoke. No DB writes, HTTP or enrollment.
The historical receipt timestamp is never applied to a newly generated prediction."""

import copy
import hashlib  # noqa: F401
import json  # noqa: F401
import time  # noqa: F401
from datetime import datetime, timedelta, timezone
from pathlib import Path

import export_bundle as x
import feature_transforms as ft
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from raceai_system.offline_card import decode_html_payload, parse_race_card
from raceai_system.offline_helpers import scheduled
from raceai_system.research_inputs.live79 import public_targets, validate_card_identity
from raceai_system.research_inputs.predict79 import frame_sha
from threadpoolctl import threadpool_limits

D, R, B, I, s, K, skill = x.D, x.R, x.B, x.I, x.s, x.K, x.skill
ft.s = s
DAY = pd.Timestamp("2026-11-15")
CUTOFF = pd.Timestamp("2026-08-16")
PACE = B / "conventional_lap_pace_v1/qualified_race_pace.parquet"
SOURCE = B / "conventional_stage5_forward_v1/2026-11-15/receipt.json"
FORBIDDEN = {
    "finish_position",
    "time",
    "last_3f",
    "pass_order",
    "finish_margin",
    "y",
    "is_win",
    "row_num",
    "rank_error",
    "win_error",
    "result",
}


def check_targets(a):
    assert not FORBIDDEN.intersection(a.columns), FORBIDDEN.intersection(a.columns)
    assert len(a) > 0 and not a.duplicated(K).any()
    assert a.groupby("race_id").race_date.nunique().eq(1).all()


def prior_history(h, day):
    h = s.keys(h)
    h = h[h.started & h.race_kind.eq("FLAT") & h.race_date.lt(day)].copy()
    assert len(h) > 0 and h.race_date.max() < day and not h.duplicated(K).any()
    h["win"] = h.finish_position.eq(1).astype(float)
    h["place"] = h.finish_position.le(3).astype(float)
    return h


def get_pace():
    q = x.read(PACE.parent / "qualification.json")
    assert x.sha(PACE) == q["laps"]["pace_sha256"]
    return pd.read_parquet(PACE)


def feature_blocks(a, h, p):
    check_targets(a)
    a = x.sort(a.copy())
    day = a.race_date.min()
    assert (
        a.race_date.nunique() == 1
        and h.race_date.max() < day
        and not set(a.race_id) & set(h.race_id)
    )
    p = p[p.race_date.lt(day)]
    actor10 = s.actor_features(h, a)
    assert len(actor10) == 10
    a, seq = ft.sequences(h, a)
    a, field = ft.field_context(a, a[K + ["race_date"] + seq].copy())
    a, pace = ft.pace_features(h, a, p)
    a, actor = ft.add_actor(h, a)
    a, transition = ft.transition_features(h, a)
    blocks = {
        "actor10": actor10,
        "ordered_rank": seq,
        "field_context": field,
        "pace_rank": pace,
        "actor_context": actor,
        "transition": transition,
    }
    assert [len(v) for v in blocks.values()] == [10, 50, 27, 12, 25, 13]
    check_targets(a)
    return a, blocks


def parity():
    # Frozen last historical date, first six complete races by numeric id; NO scoring.
    h = s.keys(pd.read_parquet(s.V))
    f = s.keys(pd.read_parquet(s.F))
    day = CUTOFF
    meta = h[h.race_date.eq(day) & h.started & h.race_kind.eq("FLAT")][
        K + ["race_date", "jockey_id", "trainer_id", "course_domain"]
    ]
    a = f[f.race_date.eq(day)].merge(meta, on=K + ["race_date"], validate="one_to_one")
    ids = sorted(a.race_id.unique())[:6]
    assert len(ids) == 6
    a = a[a.race_id.isin(ids)].copy()
    a["num"] = a.umaban.astype(int)
    out, blocks = feature_blocks(a, prior_history(h, day), get_pace())
    checks = {}
    for n, (folder, file) in x.e.COMP.items():
        if n == "expanded_rank":
            continue
        p = B / ("conventional_" + folder + "_v1") / file
        c = blocks[n]
        z = s.keys(pd.read_parquet(p, columns=K + c))
        q = out[K + c].merge(z, on=K, validate="one_to_one", suffixes=("", "_expected"))
        aa = q[c].to_numpy(float)
        bb = q[[v + "_expected" for v in c]].to_numpy(float)
        assert len(q) == len(out) and np.array_equal(np.isnan(aa), np.isnan(bb)), n
        assert np.allclose(aa, bb, equal_nan=True, rtol=1e-6, atol=1e-7), n
        m = np.isfinite(aa) & np.isfinite(bb)
        checks[n] = {
            "cols": len(c),
            "rows": len(q),
            "exact": bool(np.array_equal(aa, bb, equal_nan=True)),
            "max_abs": float(np.max(np.abs(aa[m] - bb[m]))) if m.any() else 0.0,
        }
    x.save(
        "transform_parity.json",
        {
            "status": "PASS",
            "races": len(ids),
            "rows": len(out),
            "day": str(day.date()),
            "checks": checks,
            "target_labels_used": False,
            "production_changed": False,
        },
    )
    return checks


def historical_receipts():
    # Existing November15 evidence only; cannot be enrolled by this module.
    q = x.read(SOURCE)
    assert len(q["races"]) == 34 and q["status"] == "PRESTART_CAPTURE_COMPLETE"
    reports = []
    frames = []
    for t in q["races"]:
        rec = t["base_receipt"]
        st = datetime.fromisoformat(rec["scheduled_at_utc"])
        received = datetime.fromisoformat(rec["source"]["received_at_utc"])
        c = datetime.fromisoformat(rec["committed_at_utc"])
        assert (
            received
            <= c
            <= datetime.fromisoformat(q["committed_at_utc"])
            <= st - timedelta(minutes=6)
        )
        assert rec["source"]["timing_qualified"] and rec["valid_prestart"]
        raw = x.verify(
            {"path": rec["source"]["raw_path"], "sha256": rec["source"]["sha256"]}
        )
        html = decode_html_payload(raw.read_bytes())
        info, entries = parse_race_card(html, rec["race_id"], rec["source"]["url"])
        validate_card_identity(html, rec["race_id"], entries)
        assert scheduled(info) == st
        targets = public_targets(info, entries)
        assert (
            frame_sha(targets[K]) == rec["roster_sha256"]
            and len(targets) == rec["runners"]
        )
        a = pd.read_parquet(x.verify(rec["feature_file"]))
        assert frame_sha(a) == rec["features_sha256"] and a[K].equals(targets[K])
        assert len(a) == len(targets) and pd.to_datetime(a.race_date).eq(DAY).all()
        a = s.keys(
            a.merge(
                targets[K + ["jockey_id", "trainer_id", "track_type"]].rename(
                    columns={"track_type": "course_domain"}
                ),
                on=K,
                validate="one_to_one",
            )
        )
        a["num"] = a.umaban.astype(int)
        check_targets(a)
        frames.append(a)
        reports.append(
            {
                "race_id": rec["race_id"],
                "scheduled_at_utc": rec["scheduled_at_utc"],
                "source_received_at_utc": rec["source"]["received_at_utc"],
                "original_base_commit_utc": rec["committed_at_utc"],
                "raw_sha256": rec["source"]["sha256"],
                "features_sha256": rec["feature_file"]["sha256"],
                "roster_sha256": rec["roster_sha256"],
                "rows": len(a),
            }
        )
    hist = []
    for p, sha in q["history_files"].items():
        f = x.verify({"path": p, "sha256": sha})
        h = s.keys(pd.read_parquet(f))
        assert h.race_date.max() < DAY, p
        hist.append(h)
    history = pd.concat(hist, ignore_index=True)
    assert not history.duplicated(K).any()
    return (
        x.sort(pd.concat(frames, ignore_index=True)),
        prior_history(history, DAY),
        reports,
        q,
    )


def initial_skill():
    # Reconstruct terminal ratings from the exact independent prior beliefs and last observed result.
    z = s.keys(pd.read_parquet(I / "skill_features_fresh.parquet"))
    v = s.keys(pd.read_parquet(s.V, columns=K + ["finish_position", "race_date"]))
    a = z.merge(v, on=K + ["race_date"], validate="one_to_one")
    assert len(a) == 792186 and a.race_date.max() == CUTOFF
    a = a.sort_values(["race_date", "race_id", "umaban"], kind="stable")
    last = a.drop_duplicates("horse_id", keep="last").set_index("horse_id").race_id
    env = skill.environment()
    states = {}
    for rid, g in a[a.race_id.isin(last)].groupby("race_id", sort=False):
        assert (
            g.finish_position.notna().all()
            and g.finish_position.between(1, len(g)).all()
        )
        values = [
            (env.create_rating(mu=float(mu), sigma=float(sig)),)
            for mu, sig in zip(g.belief_skill_mu, g.belief_skill_sigma)
        ]
        updated = env.rate(
            values, ranks=g.finish_position.to_numpy(int) - 1, min_delta=0.0001
        )
        for horse, (rat,) in zip(g.horse_id, updated):
            if last.loc[horse] == rid:
                states[str(horse)] = [float(rat.mu), float(rat.sigma)]
    assert len(states) == len(last)
    out = {
        "asof": str(CUTOFF.date()),
        "states": states,
        "source": x.bind(I / "skill_features_fresh.parquet"),
        "policy": "terminal update from prior-day OOF beliefs; exact existing environment",
    }
    x.save("skill_initial_state.json", out)
    return out


def advance_skill(state, history, target_day):
    # No target-day labels and no synthetic ranks. Only prior completed-day actual full-rank history.
    out = copy.deepcopy(state)
    env = skill.environment()
    states = out["states"]
    gap = history[
        history.race_date.gt(pd.Timestamp(state["asof"]))
        & history.race_date.lt(target_day)
    ].copy()
    gap = gap.sort_values(["race_date", "race_id", "umaban"], kind="stable")
    skipped = []
    updated = 0
    for day, g in gap.groupby("race_date", sort=False):
        assert not g.duplicated("horse_id").any()
        for rid, r in g.groupby("race_id", sort=False):
            fin = r.finish_position
            if (
                not fin.notna().all()
                or not fin.between(1, len(r)).all()
                or not fin.mod(1).eq(0).all()
                or fin.eq(1).sum() != 1
            ):
                skipped.append(str(rid))
                continue
            ratings = [
                (env.create_rating(*states[h]),)
                if h in states
                else (env.create_rating(),)
                for h in r.horse_id
            ]
            u = env.rate(ratings, ranks=fin.to_numpy(int) - 1, min_delta=0.0001)
            for h, (rat,) in zip(r.horse_id, u):
                states[h] = [float(rat.mu), float(rat.sigma)]
            updated += 1
        out["asof"] = str(day.date())
    return out, {
        "updated_races": updated,
        "skipped_races": skipped,
        "asof": out["asof"],
        "qualification": "SMOKE_ONLY; historical source receipts bound, ancient PIT not certified",
    }


def skill_features(a, state):
    assert pd.Timestamp(state["asof"]) < a.race_date.min()
    env = skill.environment()
    p = env.create_rating()
    v = np.asarray([state["states"].get(h, [p.mu, p.sigma]) for h in a.horse_id], float)
    a = a.copy()
    a["belief_skill_mu"] = v[:, 0]
    a["belief_skill_sigma"] = v[:, 1]
    a["belief_skill_field_gap"] = a.belief_skill_mu - a.groupby(
        "race_id"
    ).belief_skill_mu.transform("mean")
    return a


def residual_inputs(a, initial):
    # Target-only covariates, no outcome. Algorithm from horse_residual_history and crossed state.
    assert pd.Timestamp(initial["asof"]) < a.race_date.min()
    a = a.sort_values(["race_id", "fixed", "num"], ascending=[True, False, True]).copy()
    g = a.groupby("race_id", sort=False)
    a["n"] = g.race_id.transform("size")
    a["rank_fraction"] = g.cumcount() / (a.n - 1)
    a["log_probability"] = np.log(a.fixed)
    a["rank_field"] = a.rank_fraction * (a.n - 14) / 4
    a["log_starts"] = np.log1p(a.horse_starts.clip(lower=0))
    a["log_rest"] = np.log1p(a.days_since_last_race.clip(lower=0))
    q = [
        np.asarray(initial["horse_errors"].get(str(i), []), float).reshape(-1, 2)
        for i in a.horse_id
    ]
    n = np.array([len(i) for i in q])
    a["support"] = n / 5.0
    a["past_rank_error"] = [
        float(z[:, 0].mean() * len(z) / (len(z) + 3)) if len(z) else 0.0 for z in q
    ]
    a["past_win_error"] = [
        float(z[:, 1].mean() * len(z) / (len(z) + 3)) if len(z) else 0.0 for z in q
    ]
    a["last_rank_error"] = [float(z[-1, 0]) if len(z) else 0.0 for z in q]
    a["rank_history_interaction"] = a.rank_fraction * a.past_rank_error
    a["switch_history_interaction"] = a.surface_switch.fillna(0) * a.past_rank_error
    a["is_turf"] = a.course_domain.eq("FLAT_TURF").astype(int)
    a["class_shift"] = a.class_change_from_previous
    a["pace_proxy"] = a.groupby("race_id").pace_opponents_prior_early_z.transform(
        "mean"
    )
    for group in x.hier.PRIOR:
        z = np.asarray(
            [initial["crossed"][group].get(str(v), [0.0, 0.0, 0]) for v in a[group]],
            float,
        )
        a["crossed_" + group + "_rank"] = z[:, 0]
        a["crossed_" + group + "_win"] = z[:, 1]
        a["crossed_" + group + "_support"] = np.log1p(z[:, 2])
    for group in x.hier.PRIOR:
        for target in ["rank", "win"]:
            n = "crossed_" + group + "_" + target
            rel = a[n] - a.groupby("race_id")[n].transform("mean")
            for c in ["pace_other_front_share", "field_finish_delta", "surface_switch"]:
                a[n + "_x_" + c] = rel * a[c].fillna(0)
    return x.sort(a)


def scores(a, bundle, initial):
    # Verify actual fitted bundle, use identical roster for both arms and all experts.
    assert bundle["status"] == "FROZEN_EXPORT_COMPLETE_NOT_ENROLLED"
    a = x.sort(a)
    check_targets(a)
    for name in ["race_softmax"] + x.e.NAMES:
        m = bundle["models"][name]
        booster = lgb.Booster(model_file=str(x.verify(m["model"])))
        en = x.read(x.verify(m["encoding"]))
        u = booster.predict(x.matrix(a, m["cols"], en), raw_score=True, num_threads=2)
        assert np.isfinite(u).all()
        if name == "race_softmax":
            a[name] = s.soft(u, s.layout(a))
        else:
            w = bundle["calibration"]["rank"]
            a[name] = s.soft(
                w[0] * np.log(a.race_softmax.to_numpy()) + w[1] * u, s.layout(a)
            )
    a["fixed"] = a[bundle["calibration"]["fixed_names"]].to_numpy() @ np.asarray(
        bundle["calibration"]["fixed"]
    )
    m = bundle["models"]["deepsets"]
    ck = torch.load(x.verify(m["model"]), weights_only=True, map_location="cpu")
    prep = joblib.load(x.verify(m["encoding"]))
    tc, z = x.deep.pack(a, ck["manifest"], prep, False)
    assert a[K].equals(z[K])
    model = x.deep.ctx._new_model(tc)
    model.load_state_dict(ck["state_dict"])
    a["deepsets"] = s.soft(x.deep.raw.utilities(model, tc), s.layout(a))
    m = bundle["models"]["meta_skill"]
    est = joblib.load(x.verify(m["model"]))
    a["meta_skill"] = x.transfer.normalize(a, est.predict_proba(a[m["cols"]])[:, 1])
    a = residual_inputs(a, initial)
    m = x.read(x.verify(bundle["models"]["crossed_context"]["model"]))
    q = a[m["cols"]].to_numpy(float)
    q = np.where(np.isfinite(q), q, np.nan)
    med = np.asarray(m["med"])
    sd = np.asarray(m["sd"])
    z = np.c_[
        np.clip((np.where(np.isnan(q), med, q) - med) / sd, -5, 5),
        np.isnan(q).astype(float),
    ]
    a["crossed_context"] = s.soft(
        np.log(a.fixed.to_numpy()) + z @ np.asarray(m["weights"]), s.layout(a)
    )
    a["pool_all"] = a[bundle["calibration"]["pool_names"]].to_numpy() @ np.asarray(
        bundle["calibration"]["pool"]
    )
    for n in (
        ["race_softmax"]
        + x.e.NAMES
        + ["fixed", "deepsets", "meta_skill", "crossed_context", "pool_all"]
    ):
        assert (
            np.isfinite(a[n]).all()
            and a[n].gt(0).all()
            and a.groupby("race_id")[n].sum().sub(1).abs().max() < 1e-10
        ), n
    return a


def commit_deadline(received, clock_uncertainty_seconds, scheduled_utc, now=None):
    # Prospective adapter guard; no actual enrollment/commit available in stage7-4.
    now = now or datetime.now(timezone.utc)
    assert all(v.tzinfo is not None for v in [received, scheduled_utc, now])
    if not received <= now or now + timedelta(
        seconds=clock_uncertainty_seconds
    ) > scheduled_utc - timedelta(minutes=6):
        raise ValueError("T6_CUTOFF_FAILED")
    return now.isoformat()


def prepare():
    checks = parity()
    print("TRANSFORM_PARITY", checks, flush=True)
    a, h, rec, q = historical_receipts()
    print("RECEIPTS_READY", a.race_id.nunique(), len(a), flush=True)
    a, blocks = feature_blocks(a, h, get_pace())
    z = initial_skill()
    state, quality = advance_skill(z, h, DAY)
    a = skill_features(a, state)
    assert a.race_id.nunique() == 34 and not a.duplicated(K).any()
    check_targets(a)
    a.to_parquet(D / "smoke_inputs_20261115.parquet", index=False)
    x.save(
        "smoke_input_report.json",
        {
            "status": "INPUT_READY_NONSCORING",
            "rows": len(a),
            "races": 34,
            "source_receipt": x.bind(SOURCE),
            "original_history_files": q["history_files"],
            "raw_receipts": rec,
            "blocks": blocks,
            "input": x.bind(D / "smoke_inputs_20261115.parquet"),
            "skill_initial": x.bind(D / "skill_initial_state.json"),
            "skill_gap": quality,
            "pace_cutoff": "2026-05-31",
            "pace_extension_used": False,
            "target_outcomes_read": False,
            "eligible_for_forward": False,
            "actual_generated_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    print("INPUT_READY", len(a), quality, flush=True)


def smoke():
    bundle = x.read(D / "manifest.json")
    inp = x.read(D / "smoke_input_report.json")
    assert inp["status"] == "INPUT_READY_NONSCORING" and not inp["eligible_for_forward"]
    a = pd.read_parquet(x.verify(inp["input"]))
    a = x.sort(a)
    check_targets(a)
    init = x.read(x.verify(bundle["models"]["crossed_context"]["state"]))
    p = scores(a, bundle, init)
    q = scores(a, bundle, init)
    cols = ["fixed", "pool_all"]
    assert p[K].equals(q[K]) and np.array_equal(p[cols].to_numpy(), q[cols].to_numpy())
    # All historical receipts MUST fail a current-time prospective commitment.
    fail = 0
    for t in inp["raw_receipts"]:
        try:
            commit_deadline(
                datetime.fromisoformat(t["source_received_at_utc"]),
                0.0,
                datetime.fromisoformat(t["scheduled_at_utc"]),
            )
        except ValueError:
            fail += 1
    assert fail == 34
    # No outcomes, no score, no misleading old prediction timestamp. Preserve only validation summary.
    x.save(
        "smoke_result.json",
        {
            "status": "PASS_NONSCORING_ONLY",
            "races": 34,
            "rows": len(p),
            "model_manifest": x.bind(D / "manifest.json"),
            "inputs": inp["input"],
            "deterministic_replay": True,
            "both_race_normalization": "PASS",
            "historical_commit_rejected": fail,
            "hierarchy_state_asof": init["asof"],
            "gap_synthetic_errors": 0,
            "target_outcomes_read": False,
            "eligible_for_forward": False,
            "actual_completed_utc": datetime.now(timezone.utc).isoformat(),
            "transform_code": x.bind(D / "feature_transforms.py"),
            "adapter_code": x.bind(Path(__file__)),
        },
    )
    print("SMOKE_COMPLETE 34", flush=True)


if __name__ == "__main__":
    import sys

    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if sys.argv[1:] == ["prepare"]:
            prepare()
        elif sys.argv[1:] == ["smoke"]:
            smoke()
        else:
            raise SystemExit("Only prepare or smoke; no live enrollment")
