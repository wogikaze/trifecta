# Derived from original five historical transforms; no persistence or outcome-dependent target assertions.
import numpy as np
import pandas as pd
from raceai_system.research_inputs import classes, form, quality
from raceai_system.research_inputs.history import PriorIndex, production_distance_bin
from raceai_system.research_inputs.quality import parse_time

K = ["race_id", "umaban", "horse_id"]
# Layout is the original stage3 layout, injected by the adapter.
s = None


def sequences(h, a):
    h = h.copy().sort_values(["race_date", "race_id", "umaban"]).reset_index(drop=True)
    h["time_sec"] = (
        h.time.map(quality.parse_time).astype(float).where(h.finish_position.notna())
    )
    h["time_per_meter"] = h.time_sec / h.distance.where(h.distance.gt(0))
    h["course_type"] = h.course_domain
    h["distance_bin"] = production_distance_bin(h.distance)
    h["venue_code"] = h.race_id.str[4:6]
    h = form.context_basis(h)
    known = h.context_prior_count.gt(0)
    assert (h.loc[known, "context_max_date"] < h.loc[known, "race_date"]).all()
    h["relclock"] = h.time_per_meter / h.context_prior_mean - 1
    g = h.groupby("race_id", sort=False)
    win = h.time_sec.where(h.finish_position.eq(1)).groupby(h.race_id).transform("min")
    h["winclock"] = h.time_sec / win - 1
    size = g.horse_id.transform("size")
    h["finish_pct"] = (h.finish_position - 1) / (size - 1).clip(lower=1)
    h["class_level"] = [
        classes.class_level(classes.parse_class(r, c))
        for r, c in zip(h.race_name, h.race_class)
    ]
    # Ordinal passage is used only when it has a known validated/reconstructed provenance.
    pf = pd.to_numeric(h.pass_first, errors="coerce")
    pl = pd.to_numeric(h.pass_last, errors="coerce")
    ok = (
        h.passage_provenance.isin(["ARCHIVE_VERIFIED", "LEGACY_SCHEMA_RECONSTRUCTED"])
        & pf.between(1, size)
        & pl.between(1, size)
        & size.gt(1)
    )
    h["early_pct"] = ((pf - 1) / (size - 1)).where(ok)
    h["late_pct"] = ((pl - 1) / (size - 1)).where(ok)
    # Race source must be strictly earlier (same kind, same horse), latest five started races.
    ix = PriorIndex(h, a, ["horse_id"])
    pos = ix.pos[:, None] - np.arange(5)[None, :]
    valid = ix.valid[:, None] & (pos >= ix.start[:, None])
    safe = np.maximum(pos, 0)
    dates = ix.history.race_date.to_numpy().astype("datetime64[D]").astype(np.int64)
    target = a.race_date.to_numpy().astype("datetime64[D]").astype(np.int64)
    assert np.all(
        dates[safe][valid] < np.broadcast_to(target[:, None], safe.shape)[valid]
    )
    assert np.all(
        np.where(valid[:, 1:], dates[safe][:, 1:] <= dates[safe][:, :-1], True)
    )
    assert np.array_equal(valid.sum(axis=1), np.minimum(ix.count, 5))

    def past(n):
        return np.where(
            valid,
            pd.to_numeric(ix.history[n], errors="coerce").to_numpy(float)[safe],
            np.nan,
        )

    def switch(n, cur):
        return np.where(
            valid,
            (
                ix.history[n].astype(str).to_numpy()[safe]
                != cur.astype(str).to_numpy()[:, None]
            ).astype(float),
            np.nan,
        )

    vals = {
        "relative_clock": past("relclock"),
        "winner_clock": past("winclock"),
        "finish_pct": past("finish_pct"),
        "elapsed_days": np.where(valid, target[:, None] - dates[safe], np.nan),
        "distance_delta": a.distance.to_numpy(float)[:, None] - past("distance"),
        "surface_switch": switch("course_domain", a.course_domain),
        "venue_switch": switch("venue_code", a.race_id.str[4:6]),
        "class_delta": a.current_class_level.to_numpy(float)[:, None]
        - past("class_level"),
        "early_pct": past("early_pct"),
        "late_pct": past("late_pct"),
    }
    cols = {
        f"seq_{n}_lag{i + 1}": q[:, i].astype("float32")
        for n, q in vals.items()
        for i in range(5)
    }
    frame = pd.DataFrame(cols, index=a.index)
    assert not np.isinf(frame.to_numpy()).any()
    return pd.concat([a, frame], axis=1), list(cols)


def field_context(a, seq):
    assert a[K + ["race_date"]].equals(seq[K + ["race_date"]])
    layout = s.layout(a)
    starts, size = layout
    assert not a.duplicated(K).any() and size.min() >= 2
    # All runners in a query participate, irrespective of current result rank.
    # Finite-only aggregates; missing own value remains NaN; no fill from outcome.
    rid = a.race_id
    result = {}

    def others_mean(x):
        n = x.notna().groupby(rid).transform("sum") - x.notna().astype(int)
        total = x.fillna(0).groupby(rid).transform("sum") - x.fillna(0)
        return total / n.where(n.gt(0)), n

    def relative(x, name):
        m, n = others_mean(x)
        result["field_" + name + "_delta"] = x - m
        result["field_" + name + "_opponents_mean"] = m
        result["field_" + name + "_coverage"] = n / (
            a.groupby("race_id").horse_id.transform("size") - 1
        )
        rank = x.groupby(rid).rank(method="average", ascending=True)
        count = x.notna().groupby(rid).transform("sum")
        result["field_" + name + "_quantile"] = (rank - 1) / (count - 1).where(
            count.gt(1)
        )

    for name, c, sign in [
        ("clock", "hq_winner_mean5", -1),
        ("finish", "last3_mean_finish_percentile", -1),
        ("place", "horse_place_rate_5", 1),
        ("jockey", "jockey_id_win_rate", 1),
    ]:
        relative(sign * pd.to_numeric(a[c], errors="raise"), name)

    # Prefer observations recorded on the same surface and similar distance. Fixed recency decay.
    def matrix(name):
        return seq[[f"seq_{name}_lag{i}" for i in range(1, 6)]].to_numpy(float)

    early = matrix("early_pct")
    late = matrix("late_pct")
    elapsed = matrix("elapsed_days")
    dist = matrix("distance_delta")
    surface = matrix("surface_switch")
    valid = (
        np.isfinite(early)
        & np.isfinite(late)
        & np.isfinite(elapsed)
        & np.isfinite(dist)
        & (surface == 0)
    )
    w = np.where(
        valid,
        np.exp(-np.nan_to_num(elapsed, nan=0) / 365.0)
        * np.exp(-np.abs(np.nan_to_num(dist, nan=0)) / 600.0),
        0,
    )
    support = w.sum(1)

    def avg(x):
        return pd.Series(
            np.divide(
                (w * np.nan_to_num(x, nan=0)).sum(1),
                support,
                out=np.full(len(a), np.nan),
                where=support > 0,
            ),
            index=a.index,
        )

    front = avg((early <= 0.25).astype(float))
    gain = avg(early - late)
    frontpos = avg(1 - early)
    result["style_front_propensity"] = front
    result["style_front_position"] = frontpos
    result["style_position_gain"] = gain
    result["style_support"] = support
    # Soft count of other front runners; comparable across varying field sizes.
    known = front.notna().groupby(rid).transform("sum") - front.notna().astype(int)
    pressure = front.fillna(0).groupby(rid).transform("sum") - front.fillna(0)
    pressure = pressure.where(known.gt(0))
    result["pace_other_front_count"] = pressure
    result["pace_other_front_share"] = pressure / known.where(known.gt(0))
    result["pace_front_coverage"] = known / (
        a.groupby("race_id").horse_id.transform("size") - 1
    )
    result["pace_own_front_pressure"] = front * pressure
    result["pace_gain_pressure"] = gain * pressure
    result["pace_front_position_pressure"] = frontpos * pressure
    # Compare each runner's past pace tendency with its opponents, not itself.
    m, _ = others_mean(frontpos)
    result["pace_relative_front_position"] = frontpos - m
    out = pd.DataFrame(result, index=a.index).astype("float32")
    assert not np.isinf(out.to_numpy()).any()
    return pd.concat([a, out], axis=1), list(out.columns)


def pace_features(h, a, p):
    h = h.copy()
    h["time_sec"] = (
        h.time.map(parse_time).astype(float).where(h.finish_position.notna())
    )
    win = h.time_sec.where(h.finish_position.eq(1)).groupby(h.race_id).transform("min")
    h["winner_rel"] = h.time_sec / win - 1
    size = h.groupby("race_id").horse_id.transform("size")
    h["finish_pct"] = (h.finish_position - 1) / (size - 1).clip(lower=1)
    h = h.merge(
        p[["race_id", "early_z", "late_z"]],
        on="race_id",
        how="left",
        validate="many_to_one",
    )
    h = h.sort_values(["race_date", "race_id", "umaban"]).reset_index(drop=True)
    ix = PriorIndex(h, a, ["horse_id"])
    i = ix.pos[:, None] - np.arange(5)[None, :]
    valid = ix.valid[:, None] & (i >= ix.start[:, None])
    safe = np.maximum(i, 0)
    dates = ix.history.race_date.to_numpy().astype("datetime64[D]").astype(np.int64)
    target = a.race_date.to_numpy().astype("datetime64[D]").astype(np.int64)
    assert np.all(
        dates[safe][valid] < np.broadcast_to(target[:, None], safe.shape)[valid]
    )

    def past(c):
        return np.where(
            valid,
            pd.to_numeric(ix.history[c], errors="coerce").to_numpy(float)[safe],
            np.nan,
        )

    early = past("early_z")
    late = past("late_z")
    clock = past("winner_rel")
    finish = past("finish_pct")
    distance = past("distance")
    elapsed = target[:, None] - dates[safe]
    same = (
        ix.history.course_domain.astype(str).to_numpy()[safe]
        == a.course_domain.astype(str).to_numpy()[:, None]
    )
    ok = valid & same & np.isfinite(early) & np.isfinite(distance)
    w = np.where(
        ok,
        np.exp(-np.maximum(elapsed, 0) / 365.0)
        * np.exp(
            -np.nan_to_num(
                np.abs(distance - a.distance.to_numpy(float)[:, None]), nan=0
            )
            / 600.0
        ),
        0,
    )

    def avg(values, weights):
        weights = np.where(np.isfinite(values), weights, 0)
        support = weights.sum(1)
        return np.divide(
            (weights * np.nan_to_num(values, nan=0)).sum(1),
            support,
            out=np.full(len(a), np.nan),
            where=support > 0,
        )

    fast = w * (early >= 0)
    slow = w * (early < 0)
    result = {
        "pace_hist_early_z": avg(early, w),
        "pace_hist_late_z": avg(late, w),
        "pace_hist_fast_clock": avg(clock, fast),
        "pace_hist_slow_clock": avg(clock, slow),
        "pace_hist_fast_finish": avg(finish, fast),
        "pace_hist_slow_finish": avg(finish, slow),
        "pace_hist_fast_support": fast.sum(1),
        "pace_hist_slow_support": slow.sum(1),
    }
    result["pace_hist_clock_contrast"] = (
        result["pace_hist_fast_clock"] - result["pace_hist_slow_clock"]
    )
    # Mean of opponents' past pace exposures as a proxy, not an observed current pace or a calibrated pace forecast.
    x = pd.Series(result["pace_hist_early_z"], index=a.index)
    n = x.notna().groupby(a.race_id).transform("sum") - x.notna().astype(int)
    other = x.fillna(0).groupby(a.race_id).transform("sum") - x.fillna(0)
    other = other / n.where(n.gt(0))
    result["pace_opponents_prior_early_z"] = other.to_numpy()
    result["pace_exposure_delta"] = x.to_numpy() - other.to_numpy()
    result["pace_contrast_x_opponents"] = (
        result["pace_hist_clock_contrast"] * other.to_numpy()
    )
    out = pd.DataFrame(result, index=a.index).astype("float32")
    assert not np.isinf(out.to_numpy()).any()
    return pd.concat([a, out], axis=1), list(out.columns)


def idok(x):
    z = x.astype(str)
    return z.str.fullmatch("[0-9]+") & z.str.strip("0").ne("")


def add_actor(h, a):
    h = h.sort_values(["race_date", "race_id", "umaban"]).reset_index(drop=True).copy()
    a = a.copy()
    for q in [h, a]:
        q["actor_venue"] = q.race_id.str[4:6]
        q["actor_distbin"] = production_distance_bin(q.distance)
        q["actor_surface"] = q.course_domain
    # Previous recorded flat start only; date-atomic even when target is one of history rows.
    hi = PriorIndex(h, h, ["horse_id"])
    ai = PriorIndex(h, a, ["horse_id"])

    def rest_days(ix, q):
        ds = ix.history.race_date.to_numpy().astype("datetime64[D]").astype(np.int64)
        td = q.race_date.to_numpy().astype("datetime64[D]").astype(np.int64)
        return np.where(ix.valid, td - ds[np.maximum(ix.pos, 0)], np.nan)

    def rest_bin(x):
        return np.select(
            [~np.isfinite(x), x <= 30, x <= 90, x <= 180],
            ["unobserved", "<=30", "31-90", "91-180"],
            default="181+",
        )

    h["actor_rest"] = rest_bin(rest_days(hi, h))
    a["actor_rest"] = rest_bin(rest_days(ai, a))
    result = {}
    audit = []
    samples = []  # noqa: F841

    def stats(col, prefix, keys, days=None, shrink=24):
        hist = h[idok(h[col])].copy()
        if "horse_id" in keys:
            hist = hist[idok(hist.horse_id)]
        assert not hist.empty
        ix = PriorIndex(hist, a, keys)
        n = ix.count.astype(float)
        wins = ix.aggregate("win", operation="sum")
        places = ix.aggregate("place", operation="sum")
        if days is not None:
            q = a[keys + ["race_date"]].copy()
            q["race_date"] -= pd.Timedelta(days=days)
            old = PriorIndex(hist, q, keys)
            n -= old.count
            wins -= old.aggregate("win", operation="sum")
            places -= old.aggregate("place", operation="sum")
        assert (
            (n >= 0).all()
            and (wins >= -1e-8).all()
            and (places >= wins - 1e-8).all()
            and (places <= n + 1e-8).all()
        )
        av = idok(a[col]).to_numpy()
        if "horse_id" in keys:
            av &= idok(a.horse_id).to_numpy()
        wr = a[col + "_win_rate"].to_numpy(float)
        pr = a[col + "_place_rate"].to_numpy(float)
        result[prefix + "_win_delta"] = np.where(
            av, (wins + shrink * wr) / (n + shrink) - wr, np.nan
        )
        result[prefix + "_place_delta"] = np.where(
            av, (places + shrink * pr) / (n + shrink) - pr, np.nan
        )
        result[prefix + "_log_support"] = np.where(av, np.log1p(n), np.nan)
        audit.append(
            {
                "prefix": prefix,
                "keys": keys,
                "days": days,
                "valid_target": int(av.sum()),
                "positive_support": int((av & (n > 0)).sum()),
                "shrink": shrink,
            }
        )

    for col, tag in [("jockey_id", "jockey"), ("trainer_id", "trainer")]:
        stats(col, "actor_" + tag + "_recent180", [col], days=180)
        stats(
            col,
            "actor_" + tag + "_surface_distance",
            [col, "actor_surface", "actor_distbin"],
        )
        stats(
            col,
            "actor_" + tag + "_venue_surface",
            [col, "actor_venue", "actor_surface"],
        )
    stats("jockey_id", "actor_horse_jockey", ["horse_id", "jockey_id"], shrink=12)
    stats("trainer_id", "actor_trainer_rest", ["trainer_id", "actor_rest"])
    past = ai.history.jockey_id.astype(str).to_numpy()[np.maximum(ai.pos, 0)]
    present = a.jockey_id.astype(str).to_numpy()
    ok = ai.valid & idok(a.jockey_id).to_numpy() & idok(pd.Series(past)).to_numpy()
    result["actor_jockey_switch"] = np.where(
        ok, (past != present).astype(float), np.nan
    )
    out = pd.DataFrame(result, index=a.index).astype("float32")
    assert not np.isinf(out.to_numpy()).any()
    assert len(out.columns) == 25
    return pd.concat([a, out], axis=1), list(out.columns)


def transition_features(h, a):
    h = h.sort_values(["race_date", "race_id", "umaban"]).reset_index(drop=True).copy()
    h["clock"] = h.time.map(parse_time).astype(float).where(h.finish_position.notna())
    win = h.clock.where(h.finish_position.eq(1)).groupby(h.race_id).transform("min")
    h["gap"] = (h.clock / win - 1).where(win.gt(0))
    size = h.groupby("race_id").horse_id.transform("size")
    h["finish"] = (h.finish_position - 1) / (size - 1).clip(lower=1)
    hi = PriorIndex(h, h, ["horse_id"])
    dates0 = h.race_date.to_numpy().astype("datetime64[D]").astype("int64")
    h["rest"] = np.where(
        hi.valid,
        dates0
        - hi.history.race_date.to_numpy()
        .astype("datetime64[D]")
        .astype("int64")[np.maximum(hi.pos, 0)],
        np.nan,
    )
    ix = PriorIndex(h, a, ["horse_id"])
    hist = ix.history
    dates = hist.race_date.to_numpy().astype("datetime64[D]").astype("int64")
    td = a.race_date.to_numpy().astype("datetime64[D]").astype("int64")
    dist = hist.distance.to_numpy(float)
    surface = hist.course_domain.to_numpy()
    rest = hist.rest.to_numpy(float)
    gap = hist.gap.to_numpy(float)
    finish = hist.finish.to_numpy(float)

    def avg(x, w):
        w = np.where(np.isfinite(x), w, 0.0)
        n = w.sum(1)
        return np.divide(
            (w * np.nan_to_num(x, nan=0, posinf=0, neginf=0)).sum(1),
            n,
            out=np.full(len(n), np.nan),
            where=n > 0,
        )

    def calc(valid, elapsed, hd, hs, hr, hg, hf, curd, curs, curr):
        # Fixed kernel: half weight after 365 days, 400m distance scale, rest log-ratio scale.
        rec = np.where(valid, np.exp(-np.maximum(elapsed, 0) * np.log(2) / 365), 0.0)
        same = valid & (hs == curs[:, None])
        dest = (
            rec
            * same
            * np.exp(-np.nan_to_num(np.abs(hd - curd[:, None]), nan=0) / 400.0)
        )
        rvalid = (
            np.isfinite(hr)
            & np.isfinite(curr[:, None])
            & (hr > 0)
            & (curr[:, None] > 0)
        )
        logratio = np.abs(
            np.log1p(np.where(rvalid, hr, 0))
            - np.log1p(np.where(rvalid, curr[:, None], 0))
        )
        restw = dest * rvalid * np.exp(-logratio)
        other = rec * valid * (~same)
        ans = {}
        for label, w in [("destination", dest), ("rest_match", restw)]:
            ans[label + "_support"] = w.sum(1)
            for name, value in [("clock", hg), ("finish", hf)]:
                z = avg(value, w)
                ans[label + "_" + name] = z
                ans[label + "_" + name + "_delta"] = z - avg(value, rec)
        ans["surface_clock_contrast"] = avg(hg, dest) - avg(hg, other)
        ans["surface_finish_contrast"] = avg(hf, dest) - avg(hf, other)
        ans["destination_nearest_distance"] = np.min(
            np.where(same, np.abs(hd - curd[:, None]), np.inf), axis=1
        )
        ans["destination_nearest_distance"] = np.where(
            np.isfinite(ans["destination_nearest_distance"]),
            ans["destination_nearest_distance"],
            np.nan,
        )
        return ans

    blocks = []
    for b in range(0, len(a), 40000):
        sl = slice(b, min(len(a), b + 40000))
        pos = ix.pos[sl, None] - np.arange(20)[None, :]
        valid = ix.valid[sl, None] & (pos >= ix.start[sl, None])
        safe = np.maximum(pos, 0)
        assert np.array_equal(valid.sum(1), np.minimum(ix.count[sl], 20))
        elapsed = td[sl, None] - dates[safe]
        assert (elapsed[valid] > 0).all()
        # Rest interval relative to most recent actual recorded flat start.
        curr = np.where(ix.valid[sl], elapsed[:, 0], np.nan)
        q = calc(
            valid,
            elapsed,
            dist[safe],
            surface[safe],
            rest[safe],
            gap[safe],
            finish[safe],
            a.distance.to_numpy(float)[sl],
            a.course_domain.to_numpy()[sl],
            curr,
        )
        blocks.append(pd.DataFrame(q, index=a.index[sl]))
    f = pd.concat(blocks).add_prefix("transition_").astype("float32")
    assert (
        not np.isinf(f.to_numpy()).any()
        and len(f) == len(a)
        and f.index.equals(a.index)
    )
    return pd.concat([a, f], axis=1), list(f.columns)
