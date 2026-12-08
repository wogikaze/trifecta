"""Date-atomic historical form features; no fitting and no database access."""

from __future__ import annotations

import warnings  # noqa: F401

import numpy as np
import pandas as pd

FORM_FEATURES = (
    "last1_relative_time",
    "last3_mean_relative_time",
    "last5_mean_relative_time",
    "last3_best_relative_time",
    "last1_finish_percentile",
    "last3_mean_finish_percentile",
    "last5_mean_finish_percentile",
    "last3_relative_time_trend",
    "last3_finish_percentile_trend",
    "days_since_last_race",
    "distance_change",
    "surface_switch",
    "venue_switch",
    "last_margin",
    "last3_mean_margin",
    "last3_best_margin",
    "last3_margin_missing_rate",
    "last_margin_missing",
    "last1_time_per_meter",
    "last1_prior_distance",
    "last1_prior_surface",
    "last1_prior_venue",
)
CLASS_FEATURES = (
    "current_class_level",
    "prior_class_level",
    "last3_class_mean",
    "highest_recent_class",
    "class_change_from_previous",
)
FORM_CATEGORICAL = ("last1_prior_surface", "last1_prior_venue")


def mean(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    count = finite.sum(axis=1)
    return np.divide(
        np.where(finite, values, 0).sum(axis=1),
        count,
        out=np.full(len(values), np.nan),
        where=count > 0,
    )


def best(values: np.ndarray, maximum: bool = False) -> np.ndarray:
    finite = np.isfinite(values)
    safe = np.where(finite, values, -np.inf if maximum else np.inf)
    result = safe.max(axis=1) if maximum else safe.min(axis=1)
    return np.where(finite.any(axis=1), result, np.nan)


def slope(values: np.ndarray) -> np.ndarray:
    x = -np.arange(values.shape[1], dtype=float)[None, :]
    finite = np.isfinite(values)
    n = finite.sum(axis=1)
    y = np.where(finite, values, 0)
    sx = np.where(finite, x, 0).sum(axis=1)
    sy = y.sum(axis=1)
    sxx = np.where(finite, x * x, 0).sum(axis=1)
    sxy = (y * x).sum(axis=1)
    denominator = n * sxx - sx * sx
    return np.divide(
        n * sxy - sx * sy,
        denominator,
        out=np.full(len(values), np.nan),
        where=(n >= 2) & (denominator > 0),
    )


def context_basis(events: pd.DataFrame) -> pd.DataFrame:
    """Equal-race-weighted prior context mean; each race contributes its median."""
    keys = ["course_type", "distance_bin", "venue_code"]
    races = (
        events.groupby(["race_id", "race_date", *keys], dropna=False)
        .time_per_meter.median()
        .rename("race_median")
        .reset_index()
    )
    daily = (
        races.groupby([*keys, "race_date"], dropna=False)
        .race_median.agg(["sum", "count"])
        .reset_index()
    )
    daily = daily.sort_values([*keys, "race_date"]).reset_index(drop=True)
    groups = daily.groupby(keys, dropna=False, sort=False)
    prior_sum = groups["sum"].cumsum() - daily["sum"]
    prior_count = groups["count"].cumsum() - daily["count"]
    daily["context_prior_count"] = prior_count
    daily["context_prior_mean"] = prior_sum / prior_count.where(prior_count > 0)
    daily["context_max_date"] = groups.race_date.shift(1).fillna("")
    return events.merge(
        daily[
            [
                *keys,
                "race_date",
                "context_prior_count",
                "context_prior_mean",
                "context_max_date",
            ]
        ],
        on=[*keys, "race_date"],
        how="left",
        validate="many_to_one",
    )


def build_form(
    events: pd.DataFrame, targets: pd.DataFrame
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    from .classes import class_level
    from .history import PriorIndex

    event = events.copy()
    event["time_per_meter"] = pd.to_numeric(event.time_sec, errors="coerce").astype(
        float
    ) / pd.to_numeric(event.distance, errors="coerce").where(lambda x: x > 0)
    event = context_basis(event)
    context_used = event.context_prior_count.gt(0)
    context_bad = context_used & event.context_max_date.ge(event.race_date)
    if context_bad.any():
        raise RuntimeError("same-day/future context mean")
    event["relative_time"] = event.time_per_meter / event.context_prior_mean - 1
    event["finish_percentile"] = (event.finish - 1) / (event.field_size - 1).clip(
        lower=1
    )
    event["class_level"] = event.class_label.map(class_level)
    event = event.sort_values(
        ["horse_id", "race_date", "race_id", "umaban"]
    ).reset_index(drop=True)
    event["row_index"] = np.arange(len(event))
    keep = ["race_id", "race_date", "umaban", "horse_id"]
    public = ["distance", "course_type", "venue_code", "class_label"]
    query = targets.copy()
    if not set(public).issubset(query):
        context = event[keep + public]
        query = query.merge(
            context.drop(columns="race_date"),
            on=["race_id", "umaban", "horse_id"],
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        if not query._merge.eq("both").all():
            raise ValueError("Prestart targets require explicit public race context")
        query = query.drop(columns="_merge")
    history = event.copy()
    history["race_date"] = pd.to_datetime(history.race_date)
    dated_query = query.copy()
    dated_query["race_date"] = pd.to_datetime(query.race_date)
    lookup = PriorIndex(history, dated_query, ["horse_id"])
    event = event.iloc[lookup.order].reset_index(drop=True)
    count = lookup.count
    index = lookup.pos[:, None] - np.arange(5)[None, :]
    valid = lookup.valid[:, None] & (index >= lookup.start[:, None])
    index = np.maximum(index, 0)
    dates = (
        pd.to_datetime(query.race_date)
        .to_numpy()
        .astype("datetime64[D]")
        .astype(np.int64)
    )
    history_dates = (
        pd.to_datetime(event.race_date)
        .to_numpy()
        .astype("datetime64[D]")
        .astype(np.int64)
    )
    prior_dates = (
        np.where(valid, history_dates[index], -1)
        if len(event)
        else np.full(index.shape, -1)
    )
    if np.any(valid & (prior_dates >= dates[:, None])):
        raise RuntimeError("same-day/future horse history")

    def past(name: str) -> np.ndarray:
        values = pd.to_numeric(event[name], errors="coerce").to_numpy(float)
        return (
            np.where(valid, values[index], np.nan)
            if len(event)
            else np.full(index.shape, np.nan)
        )

    def past_text(name: str) -> np.ndarray:
        values = event[name].fillna("").astype(str).to_numpy()
        return (
            np.where(valid[:, 0], values[index[:, 0]], "")
            if len(event)
            else np.full(len(query), "", dtype=object)
        )

    relative, percentile, margins = (
        past("relative_time"),
        past("finish_percentile"),
        past("margin_numeric"),
    )
    classes = past("class_level")
    result = query[keep].copy()
    result["last1_relative_time"] = relative[:, 0]
    result["last3_mean_relative_time"] = mean(relative[:, :3])
    result["last5_mean_relative_time"] = mean(relative)
    result["last3_best_relative_time"] = best(relative[:, :3])
    result["last1_finish_percentile"] = percentile[:, 0]
    result["last3_mean_finish_percentile"] = mean(percentile[:, :3])
    result["last5_mean_finish_percentile"] = mean(percentile)
    result["last3_relative_time_trend"] = slope(relative[:, :3])
    result["last3_finish_percentile_trend"] = slope(percentile[:, :3])
    result["days_since_last_race"] = np.where(
        valid[:, 0], dates - prior_dates[:, 0], np.nan
    )
    prior_distance = past("distance")[:, 0]
    result["distance_change"] = (
        pd.to_numeric(query.distance, errors="coerce").to_numpy(float) - prior_distance
    )
    prior_surface, prior_venue = past_text("course_type"), past_text("venue_code")
    for name, prior, current in (
        ("surface_switch", prior_surface, query.course_type),
        ("venue_switch", prior_venue, query.venue_code),
    ):
        current = current.fillna("").astype(str).to_numpy()
        result[name] = np.where(
            (prior != "") & (current != ""), (prior != current).astype(float), np.nan
        )
    result["last_margin"] = margins[:, 0]
    result["last3_mean_margin"] = mean(margins[:, :3])
    result["last3_best_margin"] = best(margins[:, :3])
    recent_n = np.minimum(count, 3)
    missing = recent_n - np.isfinite(margins[:, :3]).sum(axis=1)
    result["last3_margin_missing_rate"] = np.divide(
        missing, recent_n, out=np.full(len(query), np.nan), where=recent_n > 0
    )
    result["last_margin_missing"] = (~np.isfinite(margins[:, 0])).astype(float)
    result["last1_time_per_meter"] = past("time_per_meter")[:, 0]
    result["last1_prior_distance"] = prior_distance
    result["last1_prior_surface"], result["last1_prior_venue"] = (
        prior_surface,
        prior_venue,
    )
    result["current_class_level"] = query.class_label.map(class_level).to_numpy()
    result["prior_class_level"] = classes[:, 0]
    result["last3_class_mean"] = mean(classes[:, :3])
    result["highest_recent_class"] = best(classes, maximum=True)
    result["class_change_from_previous"] = (
        result.current_class_level - result.prior_class_level
    )
    result["career_before"] = count
    result["history_max_date"] = (
        np.where(valid[:, 0], event.race_date.to_numpy()[index[:, 0]], "")
        if len(event)
        else ""
    )
    result["feature_history_status"] = np.where(
        np.isfinite(relative).any(axis=1), "AVAILABLE", "FEATURE_HISTORY_INSUFFICIENT"
    )
    context_days = (
        pd.to_datetime(event.context_max_date, errors="coerce")
        .to_numpy()
        .astype("datetime64[D]")
        .astype(np.int64)
    )
    context_days = np.where(event.context_max_date.ne("").to_numpy(), context_days, -1)
    max_context_day = (
        np.where(valid, context_days[index], -1).max(axis=1)
        if len(event)
        else np.full(len(query), -1)
    )
    if np.any((max_context_day >= 0) & (max_context_day >= dates)):
        raise RuntimeError("context basis reaches target date")
    result["context_max_day"] = max_context_day
    mapped = result
    positive = mapped.career_before.gt(0)
    if not (
        mapped.loc[positive, "history_max_date"] < mapped.loc[positive, "race_date"]
    ).all():
        raise RuntimeError("target history audit failed")
    audit = {
        "same_race_history": 0,
        "same_day_history": 0,
        "future_history": 0,
        "same_day_context_mean": int(context_bad.sum()),
        "context_basis": "prior-day mean of prior race median time/meter",
        "target_rows": len(mapped),
        "target_races": int(mapped.race_id.nunique()),
        "history_insufficient_rows": int(
            mapped.feature_history_status.eq("FEATURE_HISTORY_INSUFFICIENT").sum()
        ),
        "missing_imputation": "NaN retained, no zero or future fill",
        "career_source": "recorded JRA >=2008, not lifetime/debut proof",
    }
    primitives = event[
        [
            "race_id",
            "race_date",
            "umaban",
            "horse_id",
            "row_index",
            "time_per_meter",
            "relative_time",
            "context_prior_count",
            "context_prior_mean",
            "context_max_date",
            "finish_percentile",
            "class_level",
        ]
    ]
    return mapped, audit, primitives
