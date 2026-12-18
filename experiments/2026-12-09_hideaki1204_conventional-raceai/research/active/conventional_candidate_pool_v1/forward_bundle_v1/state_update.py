"""Prior-day residual state update. No prospective activation or database access."""

import copy
from datetime import datetime, timedelta
from pathlib import Path

import export_bundle as x
import numpy as np
import pandas as pd
from raceai_system.research_inputs.predict79 import frame_sha

K = x.K


def advance_day(state, day_rows, target_day):
    # Internal pure state transition; caller must first reconcile receipts and results.
    t = day_rows.copy()
    day = pd.Timestamp(t.date.iloc[0]).normalize()
    assert (
        t.date.nunique() == 1
        and pd.Timestamp(state["asof"]) < day < pd.Timestamp(target_day).normalize()
    )
    assert not t.duplicated(K).any() and not t.duplicated("horse_id").any()
    assert t.groupby("race_id").fixed.sum().sub(1).abs().max() < 1e-10
    t = t.sort_values(["race_id", "fixed", "num"], ascending=[True, False, True])
    g = t.groupby("race_id", sort=False)
    n = g.race_id.transform("size")
    assert (
        n.ge(2).all()
        and t.finish_position.between(1, n).all()
        and t.finish_position.mod(1).eq(0).all()
    )
    assert t.finish_position.eq(1).groupby(t.race_id).sum().eq(1).all()
    obs = np.column_stack(
        [
            g.cumcount() / (n - 1) - (t.finish_position - 1) / (n - 1),
            t.finish_position.eq(1).astype(float) - t.fixed,
        ]
    )
    out = copy.deepcopy(state)
    old = []
    for group in x.hier.PRIOR:
        old.append(
            np.asarray(
                [
                    state["crossed"][group].get(str(v), [0.0, 0.0, 0.0])
                    for v in t[group]
                ],
                float,
            )
        )
    innovations = obs - np.stack([v[:, :2] for v in old]).sum(axis=0)
    for j, group in enumerate(x.hier.PRIOR):
        q = pd.DataFrame(
            {
                "group": t[group].astype(str).to_numpy(),
                "r": innovations[:, 0],
                "w": innovations[:, 1],
            }
        )
        agg = q.groupby("group", sort=False).agg(
            r=("r", "sum"), w=("w", "sum"), count=("r", "size")
        )
        for key, row in agg.iterrows():
            mu, win, count = state["crossed"][group].get(key, [0.0, 0.0, 0])
            new_count = int(count) + int(row["count"])
            out["crossed"][group][key] = [
                float(mu + row.r / (x.hier.PRIOR[group] + new_count)),
                float(win + row.w / (x.hier.PRIOR[group] + new_count)),
                new_count,
            ]
    for horse, p in zip(t.horse_id, obs):
        out["horse_errors"][str(horse)] = (
            state["horse_errors"].get(str(horse), []) + [p.tolist()]
        )[-5:]
    out["asof"] = str(day.date())
    return out


def verified_update(
    state, forecasts, results, receipts, target_day, available_at_utc, bundle_sha
):
    # Frozen schema proposal for future paired receipt adapter. No caller is installed in production.
    # Receipts must bind the actual immutable paired prediction frame and final result frame per race.
    assert forecasts.race_date.nunique() == results.race_date.nunique() == 1
    day = pd.Timestamp(forecasts.race_date.iloc[0]).normalize()
    assert day == pd.Timestamp(results.race_date.iloc[0]).normalize()
    assert set(forecasts.race_id) == set(results.race_id) == set(receipts)
    now = datetime.fromisoformat(available_at_utc)
    assert now.tzinfo is not None
    for rid, rec in receipts.items():
        assert (
            rec["bundle_sha256"] == bundle_sha
            and rec["eligible"]
            and rec["result_confirmed"]
        )
        start = datetime.fromisoformat(rec["scheduled_at_utc"])
        received = datetime.fromisoformat(rec["source_received_at_utc"])
        commit = datetime.fromisoformat(rec["paired_commit_utc"])
        result_at = datetime.fromisoformat(rec["result_received_at_utc"])
        assert (
            received <= commit <= start - timedelta(minutes=6)
            and start <= result_at <= now
        )
        a = (
            forecasts[forecasts.race_id.eq(rid)]
            .sort_values("num")
            .reset_index(drop=True)
        )
        b = results[results.race_id.eq(rid)].sort_values("num").reset_index(drop=True)
        assert (
            a[K].equals(b[K])
            and frame_sha(a) == rec["forecast_frame_sha256"]
            and frame_sha(b) == rec["result_frame_sha256"]
        )
    t = forecasts.merge(results[K + ["finish_position"]], on=K, validate="one_to_one")
    assert len(t) == len(forecasts) == len(results)
    t["date"] = pd.to_datetime(t.race_date).dt.normalize()
    return advance_day(state, t, target_day)


def test():
    # Three synthetic calendar days: compare actual implementation with original batch filter.
    rows = []
    for i, day in enumerate(pd.date_range("2000-01-02", periods=3)):
        for j in range(2):
            rows.append(
                dict(
                    date=day,
                    race_id=str(i),
                    umaban=str(j + 1),
                    num=j + 1,
                    horse_id=str(j),
                    jockey_id=str(j),
                    trainer_id="t",
                    fixed=[0.6, 0.4][j],
                    finish_position=(j + i) % 2 + 1,
                )
            )
    a = pd.DataFrame(rows)
    a["rank_error"] = a.groupby("race_id").cumcount() - (a.finish_position - 1)
    a["win_error"] = a.finish_position.eq(1).astype(float) - a.fixed
    groups = list(x.hier.PRIOR)
    obs = a[["rank_error", "win_error"]].to_numpy(float)
    before, support = x.hier.state(a, groups, obs)
    reference = x.terminal_hierarchy(a, groups, obs, before, support)
    state = {
        "asof": "2000-01-01",
        "crossed": {g: {} for g in groups},
        "horse_errors": {},
    }
    for d, t in a.groupby("date", sort=True):
        for j, g in enumerate(groups):
            p = np.asarray(
                [state["crossed"][g].get(str(k), [0.0, 0.0, 0.0]) for k in t[g]]
            )
            assert np.allclose(p[:, :2], before[t.index, j, :], atol=1e-14, rtol=0)
            assert np.array_equal(p[:, 2], support[t.index, j])
        state = advance_day(state, t, d + pd.Timedelta(days=1))
    for g in groups:
        assert state["crossed"][g].keys() == reference["crossed"][g].keys()
        for k, v in state["crossed"][g].items():
            assert np.allclose(v, reference["crossed"][g][k], atol=1e-14, rtol=0)
    assert state["horse_errors"] == reference["horse_errors"]
    # Reject same-day update before current predictions.
    try:
        advance_day(state, a.iloc[-2:], a.date.max())
    except AssertionError:
        pass
    else:
        raise AssertionError("same-day guard failed")
    x.save(
        "state_update_test.json",
        {
            "status": "PASS_SYNTHETIC_REPLAY",
            "days": 3,
            "rows": 6,
            "same_day_rejected": True,
            "implementation": x.bind(Path(__file__)),
            "real_result_updates": 0,
        },
    )
    print("STATE_UPDATE_TEST PASS", flush=True)


if __name__ == "__main__":
    test()
