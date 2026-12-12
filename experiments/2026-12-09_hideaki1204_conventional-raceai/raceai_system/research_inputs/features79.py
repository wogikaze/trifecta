"""Formally adopted v3-compatible feature recipe; no archived imports or DB access."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import classes, quality
from . import form as form_module
from . import history as historical

KEYS = ["race_id", "umaban", "horse_id"]


def core_features(starts, target, columns):
    history = starts.copy()
    history["horse_key"] = history.horse_id
    history["is_win"] = history.finish_position.eq(1).astype(float)
    history["is_place"] = history.finish_position.le(3).astype(float)
    history["venue_code"] = history.race_id.str[4:6]
    history["distance_bin"] = historical.production_distance_bin(history.distance)
    history["date_day"] = (
        history.race_date - pd.Timestamp("1900-01-01")
    ).dt.days.astype(float)
    out = target.copy()
    out["horse_key"] = out.horse_id
    out["distance_bin"] = historical.production_distance_bin(out.distance)
    lookup = historical.PriorIndex(history, out, ["horse_key"])
    out["horse_starts"] = lookup.count.astype(float)
    for source, suffix in (
        ("is_win", "win_rate"),
        ("is_place", "place_rate"),
        ("finish_position", "avg_finish"),
    ):
        out["horse_" + suffix] = lookup.aggregate(source)
        out["horse_" + suffix + "_5"] = lookup.aggregate(source, 5)
    out["actual_days_since"] = (
        out.race_date - pd.Timestamp("1900-01-01")
    ).dt.days.to_numpy(float) - lookup.take("date_day")
    for keys, prefix in (
        (["horse_key", "track_type"], "horse_surface"),
        (["horse_key", "race_kind", "distance_bin"], "horse_distance"),
        (["horse_key", "race_kind", "venue_code"], "horse_venue"),
    ):
        context = historical.PriorIndex(history, out, keys)
        out[prefix + "_starts"] = context.count.astype(float)
        for source, suffix, prior in (
            ("is_win", "win_rate", 1.0),
            ("is_place", "place_rate", 3.0),
        ):
            value = (context.aggregate(source, operation="sum") + prior) / (
                context.count + 12.0
            )
            out[prefix + "_" + suffix] = np.where(context.count > 0, value, np.nan)
    return out[KEYS + ["race_date", "actual_days_since"] + columns]


def time_features(starts, target):
    event = starts.copy()
    event["time_sec"] = (
        pd.to_numeric(event.time.map(quality.parse_time), errors="coerce")
        .astype(float)
        .where(event.finish_position.notna())
    )
    event["margin_numeric"] = event.finish_margin.map(quality.parse_margin).where(
        event.finish_position.notna()
    )
    event["sec_per_m"] = event.time_sec / event.distance
    groups = event.groupby("race_id", sort=False)
    med, avg = (groups.time_sec.transform("median"), groups.time_sec.transform("mean"))
    std, n = (
        groups.time_sec.transform("std", ddof=0),
        groups.time_sec.transform("count"),
    )
    winner = (
        event.time_sec.where(event.finish_position.eq(1))
        .groupby(event.race_id)
        .transform("min")
    )
    event["median_relative"] = event.time_sec / med - 1
    event["winner_relative"] = event.time_sec / winner - 1
    event["field_z"] = ((event.time_sec - avg) / std).where(n.ge(2) & std.gt(0))
    lookup = historical.PriorIndex(event, target, ["horse_id", "race_kind"])
    index = lookup.pos[:, None] - np.arange(5)[None, :]
    valid = lookup.valid[:, None] & (index >= lookup.start[:, None])
    index = np.maximum(index, 0)

    def past(name):
        return (
            np.where(valid, lookup.history[name].to_numpy(float)[index], np.nan)
            if len(lookup.history)
            else np.full(index.shape, np.nan)
        )

    output = target[KEYS].copy()
    operations = {
        "r1": lambda a: a[:, 0],
        "mean3": lambda a: quality._mean(a[:, :3]),
        "mean5": quality._mean,
        "best5": quality._best,
        "ewma5": quality._ewma,
        "std5": quality._std,
        "trend5": quality._slope,
    }
    for prefix, name, variants in (
        (
            "hq_median",
            "median_relative",
            ("r1", "mean3", "mean5", "best5", "ewma5", "std5", "trend5"),
        ),
        ("hq_winner", "winner_relative", ("r1", "mean3", "mean5", "best5")),
        ("hq_field_z", "field_z", ("r1", "mean3", "mean5", "std5", "trend5")),
        ("hq_sec_per_m", "sec_per_m", ("mean3", "mean5", "best5", "std5", "trend5")),
        ("hq_margin", "margin_numeric", ("mean5", "best5", "trend5")),
    ):
        for variant in variants:
            output[prefix + "_" + variant] = operations[variant](past(name))
    count = valid.sum(axis=1)
    missing = (valid & ~np.isfinite(past("margin_numeric"))).sum(axis=1)
    output["hq_margin_missing_rate5"] = np.divide(
        missing, count, out=np.full(len(target), np.nan), where=count > 0
    )
    line = target[KEYS + ["race_date"]].copy()
    line["same_kind_started_history_count"] = lookup.count
    line["history_max_date"] = (
        pd.to_datetime(
            np.where(
                lookup.valid,
                lookup.history.race_date.to_numpy()[np.maximum(lookup.pos, 0)],
                np.datetime64("NaT"),
            )
        )
        if len(lookup.history)
        else pd.NaT
    )
    if (line.history_max_date.notna() & line.history_max_date.ge(line.race_date)).any():
        raise ValueError("Same-day or future performance history")
    return (output[KEYS + list(quality.TIME_FEATURES)], line)


def build_features(raw, target, contract):
    starts = raw[raw.started].copy()
    core = core_features(starts, target, contract["core_columns"])
    event = starts.copy()
    event["finish"] = event.finish_position
    event["field_size"] = event.groupby("race_id").horse_id.transform("size")
    event["time_sec"] = event.time.map(quality.parse_time).where(
        event.finish_position.notna()
    )
    event["margin_numeric"] = event.finish_margin.map(quality.parse_margin).where(
        event.finish_position.notna()
    )
    event["class_label"] = [
        classes.parse_class(a, b) for a, b in zip(event.race_name, event.race_class)
    ]
    event["course_type"] = event.course_domain
    event["venue_code"] = event.race_id.str[4:6]
    event["distance_bin"] = historical.production_distance_bin(event.distance)
    event["race_date"] = event.race_date.dt.strftime("%Y-%m-%d")
    form_frames, form_audits = ([], {})
    for kind, group in target.groupby("race_kind", sort=False):
        query = group[KEYS + ["race_date", "distance", "venue_code"]].copy()
        query["course_type"] = group.track_type
        if "class_label" in group:
            query["class_label"] = group.class_label
        else:
            metadata = group[KEYS].merge(
                raw[KEYS + ["race_name", "race_class"]],
                on=KEYS,
                validate="one_to_one",
                how="left",
                indicator=True,
            )
            if not metadata._merge.eq("both").all():
                raise ValueError("Live targets require explicit prestart class_label")
            query["class_label"] = [
                classes.parse_class(a, b)
                for a, b in zip(metadata.race_name, metadata.race_class)
            ]
        query["race_date"] = query.race_date.dt.strftime("%Y-%m-%d")
        generated, audit, _ = form_module.build_form(
            event[event.race_kind.eq(kind)], query
        )
        form_frames.append(generated)
        form_audits[kind] = audit
    form = pd.concat(form_frames, ignore_index=True)
    q, lineage = time_features(starts, target)
    output = core.merge(
        form[KEYS + list(form_module.FORM_FEATURES + form_module.CLASS_FEATURES)],
        on=KEYS,
        validate="one_to_one",
    )
    output = output.merge(q, on=KEYS, validate="one_to_one")
    output["days_since_last_race"] = output.actual_days_since
    output = output[KEYS + ["race_date"] + contract["feature_columns"]]
    assert output[KEYS].equals(target[KEYS])
    numeric = output.select_dtypes(include="number").to_numpy(float)
    assert not np.isinf(numeric).any()
    return (output, lineage, form_audits)


def prior_passage(raw, target):
    starts = raw[raw.started].copy()
    lookup = historical.PriorIndex(starts, target, ["horse_id"])
    out = target[KEYS + ["race_date"]].copy()
    out["prior_pass_first"] = lookup.take("pass_first")
    out["prior_pass_last"] = lookup.take("pass_last")
    for column, default in (
        ("race_id", ""),
        ("course_domain", ""),
        ("passage_provenance", "MISSING"),
    ):
        values = np.full(len(target), default, dtype=object)
        values[lookup.valid] = lookup.history[column].to_numpy()[
            lookup.pos[lookup.valid]
        ]
        out["prior_" + column] = values
    out["prior_date"] = pd.to_datetime(
        np.where(
            lookup.valid,
            lookup.history.race_date.to_numpy()[np.maximum(lookup.pos, 0)],
            np.datetime64("NaT"),
        )
    )
    assert not (out.prior_date.notna() & out.prior_date.ge(out.race_date)).any()
    return out


def target_rows(raw, cohort):
    target = cohort[KEYS + ["race_date"]].merge(
        raw.drop(columns="race_date"),
        on=KEYS,
        validate="one_to_one",
        how="left",
        indicator=True,
    )
    assert target._merge.eq("both").all()
    target = target.drop(columns="_merge")
    sex_age = (
        target.sex_age.fillna("")
        .astype(str)
        .str.extract("^([\\u7261\\u725d\\u30bb\\u9a19\\u305b])\\s*([0-9]+)$")
    )
    target["sex"] = sex_age[0].fillna("").replace({"騙": "セ", "せ": "セ"})
    target["age"] = pd.to_numeric(sex_age[1], errors="coerce")
    target["venue_code"] = target.race_id.str[4:6]
    target["venue_name"] = target.venue_code.map(historical.JRA_VENUE_NAMES)
    target["circuit"] = "JRA"
    target["race_no"] = pd.to_numeric(target.race_id.str[-2:])
    target["season"] = target.race_date.dt.month.map(
        {
            1: "winter",
            2: "winter",
            3: "spring",
            4: "spring",
            5: "spring",
            6: "summer",
            7: "summer",
            8: "summer",
            9: "autumn",
            10: "autumn",
            11: "autumn",
            12: "winter",
        }
    )
    target["handicap"] = pd.to_numeric(target.handicap, errors="coerce")
    target["race_class"] = "UNKNOWN"
    fields = KEYS + [
        "race_date",
        "horse_name",
        "jockey_id",
        "jockey_name",
        "trainer_id",
        "trainer_name",
        "sex",
        "age",
        "distance",
        "track_type",
        "track_direction",
        "venue_code",
        "venue_name",
        "circuit",
        "race_no",
        "season",
        "handicap",
    ]
    return target[fields]
