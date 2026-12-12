"""Reconstruct the qualified historical part of the Champion input contract."""

from __future__ import annotations

import argparse
import gc
import hashlib
import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from raceai_system import champion_exploration as e
from raceai_system.utils import (
    JRA_VENUE_NAMES,
    parse_margin_to_lengths,
    race_class_from_name,
)

CUTOFF = "2026-08-22"
SHARED = "research/shared/champion_historical_inputs_v1.parquet"
SHARED_EXTRA = "research/shared/champion_historical_global_extra_v1.parquet"
EXTRA_TARGET_QUERY = """SELECT r.race_id,r.umaban,r.horse_id,r.horse_name,r.jockey_id,r.jockey_name,
    r.trainer_id,r.trainer_name,r.sex_age,r.handicap,r.waku,
    COALESCE(NULLIF(v.race_date,''),i.race_date) AS race_date,
    COALESCE(NULLIF(v.race_name,''),i.race_name) AS race_name,v.distance,v.track_type,v.track_direction
    FROM race_entries r LEFT JOIN race_environment v ON r.race_id=v.race_id
    LEFT JOIN race_info i ON r.race_id=i.race_id WHERE r.race_id IN ({})"""
EXCLUDED_PREFIXES = ("card_", "course_", "pace_", "sire_")
EXCLUDED = {
    "entry_horse_weight",
    "entry_weight_diff",
    "horse_weight",
    "weight_diff",
    "horse_weight_rank",
    "weight_diff_rank",
    "weather",
    "track_condition",
    "horse_age_days",
    "horse_condition_starts",
    "horse_condition_win_rate",
    "horse_condition_place_rate",
    "horse_avg_last3f_5",
    "horse_last3f_rank_pct_5",
    "horse_early_position_pct_5",
    "horse_finish_gain_5",
    "horse_race_lap_first3f_5",
    "horse_race_lap_last3f_5",
    "horse_race_lap_pace_balance_5",
    "horse_last3f_rank_pct_5_field_rank",
    "horse_early_position_pct_5_field_rank",
}
ROLLING = {
    "finish_time_sec": "horse_avg_time_5",
    "odds": "horse_avg_odds_5",
    "distance": "horse_avg_distance_5",
    "finish_position_pct": "horse_finish_pct_5",
    "time_per_100m": "horse_time_per_100m_5",
    "margin": "horse_avg_margin_to_previous_5",
    "market_proxy": "horse_market_win_proxy_5",
}
FIELD_RANKS = {
    "horse_last_weight": False,
    "horse_mean_weight_5": False,
    "horse_win_rate_5": False,
    "horse_place_rate_5": False,
    "horse_avg_finish_5": True,
    "horse_finish_pct_5": True,
    "horse_time_per_100m_5": True,
    "horse_avg_margin_to_previous_5": True,
    "horse_market_win_proxy_5": False,
    "horse_avg_popularity_5": True,
    "jockey_win_rate_5": False,
    "trainer_win_rate_5": False,
}


def qualified_features(manifest):
    return [
        c
        for c in manifest["feature_columns"]
        if c not in EXCLUDED and not c.startswith(EXCLUDED_PREFIXES)
    ]


def production_distance_bin(values):
    x = pd.to_numeric(values, errors="coerce")
    return pd.Series(
        np.select(
            [x.isna(), x.le(1400), x.le(1800), x.le(2200)],
            ["unknown", "sprint", "mile", "middle"],
            default="long",
        ),
        index=values.index,
    )


def number(values):
    text = values.astype("string[pyarrow]").str.replace(",", "", regex=False)
    return pd.to_numeric(
        text.str.extract(r"(-?\d+(?:\.\d+)?)", expand=False), errors="coerce"
    ).astype(float)


def identity_key(frame, actor):
    key = frame[actor + "_id"].fillna("").astype(str)
    fallback = frame[actor + "_name"].fillna("").astype(str)
    key = key.where(key.ne(""), fallback)
    return key.where(
        key.ne(""),
        "unknown_" + frame.race_id.astype(str) + "_" + frame.umaban.astype(str),
    )


class PriorIndex:
    """Strict prior-day lookup; target values never participate in aggregates."""

    def __init__(self, history, target, keys):
        e.require(
            history.race_date.notna().all() and target.race_date.notna().all(),
            "Missing PIT date",
        )
        dates = pd.concat([history.race_date, target.race_date], ignore_index=True)
        days = (
            pd.to_datetime(dates).dt.normalize() - pd.Timestamp("1900-01-01")
        ).dt.days.to_numpy(np.int64)
        stride = int(days.max() - days.min() + 2)
        days -= days.min()
        codes = np.zeros(len(history) + len(target), dtype=np.int64)
        for column in keys:
            values = (
                pd.concat([history[column], target[column]], ignore_index=True)
                .astype("string[pyarrow]")
                .fillna("")
            )
            local, unique = pd.factorize(values, sort=False)
            e.require(
                codes.max(initial=0) <= np.iinfo(np.int64).max // max(len(unique), 1),
                "PIT identity encoding overflow",
            )
            codes = codes * max(len(unique), 1) + local
        hcode, tcode = codes[: len(history)], codes[len(history) :]
        e.require(
            codes.max(initial=0) <= np.iinfo(np.int64).max // stride,
            "PIT date encoding overflow",
        )
        # Stable history order is race_date/race_id/umaban within each entity.
        self.order = np.argsort(hcode * stride + days[: len(history)], kind="stable")
        self.history = history.iloc[self.order]
        code = hcode[self.order]
        packed = code * stride + days[: len(history)][self.order]
        query = tcode * stride + days[len(history) :]
        self.pos = np.searchsorted(packed, query, side="left") - 1
        self.valid = self.pos >= 0
        safe = np.maximum(self.pos, 0)
        if len(history):
            self.valid &= code[safe] == tcode
            starts = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
            group_start = np.repeat(starts, np.diff(np.r_[starts, len(code)]))
            self.start = group_start[safe]
        else:
            self.valid[:] = False
            self.start = np.zeros(len(target), dtype=int)
        self.count = np.where(self.valid, self.pos - self.start + 1, 0)
        self.target_index = target.index
        if self.valid.any():
            observed = self.history.race_date.to_numpy()[safe[self.valid]]
            required = target.race_date.to_numpy()[self.valid]
            e.require((observed < required).all(), "Same-day or future history")

    def take(self, column):
        values = self.history[column].to_numpy()
        result = np.full(len(self.pos), np.nan, dtype=float)
        result[self.valid] = values[self.pos[self.valid]]
        return result

    def aggregate(self, column, window=None, operation="mean"):
        values = self.history[column].to_numpy(dtype=float)
        finite = np.isfinite(values)
        total = np.r_[0.0, np.cumsum(np.where(finite, values, 0.0))]
        count = np.r_[0, np.cumsum(finite)]
        right = np.where(self.valid, self.pos + 1, 0)
        left = np.where(self.valid, self.start, 0)
        if window is not None:
            left = np.maximum(left, right - window)
        n = count[right] - count[left]
        result = total[right] - total[left]
        if operation == "sum":
            return result
        if operation == "std":
            squares = np.r_[0.0, np.cumsum(np.where(finite, values * values, 0.0))]
            mean = np.divide(result, n, out=np.zeros_like(result), where=n > 0)
            variance = (
                np.divide(
                    squares[right] - squares[left],
                    n,
                    out=np.zeros_like(result),
                    where=n > 0,
                )
                - mean * mean
            )
            return np.where(n >= 2, np.sqrt(np.maximum(variance, 0)), np.nan)
        return np.divide(result, n, out=np.full_like(result, np.nan), where=n > 0)


def prepare_history(raw):
    raw = raw.copy()
    raw["race_date"] = pd.to_datetime(
        raw.race_date, format="mixed", errors="coerce"
    ).dt.normalize()
    raw["finish_position"] = number(raw.row_num)
    raw = raw.loc[
        raw.race_date.notna() & raw.race_date.lt(CUTOFF) & raw.finish_position.notna()
    ].copy()
    raw["is_win"] = raw.finish_position.eq(1).astype(float)
    raw["is_place"] = raw.finish_position.le(3).astype(float)
    raw["distance"] = pd.to_numeric(raw.distance, errors="coerce").astype(float)
    parts = (
        raw.time.fillna("")
        .astype("string[pyarrow]")
        .str.extract(r"(?:(\d+):)?(\d+(?:\.\d+)?)")
    )
    raw["finish_time_sec"] = pd.to_numeric(parts[0], errors="coerce").fillna(0).astype(
        float
    ) * 60 + pd.to_numeric(parts[1], errors="coerce").astype(float)
    for c in ("odds", "popularity"):
        raw[c] = number(raw[c])
    raw["market_proxy"] = (1.0 / raw.odds).where(raw.odds.gt(1))
    raw["margin"] = raw.finish_margin.map(parse_margin_to_lengths).astype(float)
    raw.loc[raw.is_win.eq(1), "margin"] = 0.0
    weights = (
        raw.horse_weight.fillna("")
        .astype("string[pyarrow]")
        .str.extract(r"(\d+)(?:\(([-+]?\d+)\))?")
    )
    raw["past_weight"] = pd.to_numeric(weights[0], errors="coerce").astype(float)
    raw["past_weight_diff"] = pd.to_numeric(weights[1], errors="coerce").astype(float)
    raw["finish_position_pct"] = (raw.finish_position - 1) / (
        pd.to_numeric(raw.listed_field_size) - 1
    ).replace(0, np.nan)
    raw["time_per_100m"] = raw.finish_time_sec * 100.0 / raw.distance.replace(0, np.nan)
    raw["venue_code"] = raw.race_id.astype(str).str[4:6]
    raw["distance_bin"] = production_distance_bin(raw.distance)
    raw["track_type"] = raw.track_type.fillna("").astype(str)
    raw["date_day"] = (raw.race_date - pd.Timestamp("1900-01-01")).dt.days.astype(float)
    for actor in ("horse", "jockey", "trainer"):
        raw[actor + "_key"] = identity_key(raw, actor)
    keep = [
        "race_id",
        "umaban",
        "race_date",
        "horse_key",
        "jockey_key",
        "trainer_key",
        "finish_position",
        "is_win",
        "is_place",
        "distance",
        "track_type",
        "venue_code",
        "distance_bin",
        "finish_time_sec",
        "odds",
        "popularity",
        "market_proxy",
        "margin",
        "past_weight",
        "past_weight_diff",
        "finish_position_pct",
        "time_per_100m",
        "date_day",
    ]
    return (
        raw[keep]
        .sort_values(["race_date", "race_id", "umaban"], kind="stable")
        .reset_index(drop=True)
    )


def reconstruct_features(target, history, feature_order):
    out = target.copy()
    e.require(not out.duplicated(e.KEYS).any(), "Duplicate target identity")
    e.require(
        out.race_date.max() < pd.Timestamp(CUTOFF),
        "Selection cohort crosses diagnostic boundary",
    )
    out["distance_bin"] = production_distance_bin(out.distance)
    out["field_size"] = out.groupby("race_id").umaban.transform("size").astype(float)
    out["handicap_rank"] = out.groupby("race_id").handicap.rank(
        method="average", ascending=False
    )
    for actor in ("horse", "jockey", "trainer"):
        key = actor + "_key"
        out[key] = identity_key(out, actor)
        lookup = PriorIndex(history, out, [key])
        out[actor + "_starts"] = np.where(lookup.count > 0, lookup.count, np.nan)
        for raw, suffix in (
            ("is_win", "win_rate"),
            ("is_place", "place_rate"),
            ("finish_position", "avg_finish"),
        ):
            out[actor + "_" + suffix] = lookup.aggregate(raw)
            out[actor + "_" + suffix + "_5"] = lookup.aggregate(raw, 5)
        if actor == "horse":
            for raw, destination in ROLLING.items():
                out[destination] = lookup.aggregate(raw, 5)
            out["horse_finish_pct_last"] = lookup.take("finish_position_pct")
            out["distance_change"] = out.distance.to_numpy(float) - lookup.take(
                "distance"
            )
            last_track = np.full(len(out), "", dtype=object)
            last_track[lookup.valid] = lookup.history.track_type.to_numpy()[
                lookup.pos[lookup.valid]
            ]
            out["surface_switch"] = np.where(
                lookup.valid, out.track_type.to_numpy() != last_track, np.nan
            )
            target_days = (out.race_date - pd.Timestamp("1900-01-01")).dt.days.to_numpy(
                float
            )
            out["horse_days_since"] = target_days - lookup.take("date_day")
        del lookup
        contexts = [
            ("track_type", actor + "_surface"),
            ("venue_code", actor + "_venue"),
        ]
        if actor == "horse":
            contexts.append(("distance_bin", "horse_distance"))
        for column, prefix in contexts:
            lookup = PriorIndex(history, out, [key, column])
            out[prefix + "_starts"] = lookup.count.astype(float)
            out[prefix + "_win_rate"] = (
                lookup.aggregate("is_win", operation="sum") + 1.0
            ) / (lookup.count + 12.0)
            out[prefix + "_place_rate"] = (
                lookup.aggregate("is_place", operation="sum") + 3.0
            ) / (lookup.count + 12.0)
            del lookup
    for raw, last, mean in (
        ("odds", "horse_last_odds", None),
        ("popularity", "horse_last_popularity", "horse_avg_popularity_5"),
        ("margin", "horse_last_margin_to_previous", None),
        ("past_weight_diff", "horse_last_weight_change", None),
        ("past_weight", "horse_last_weight", "horse_mean_weight_5"),
    ):
        valid_history = history.loc[history[raw].notna()]
        lookup = PriorIndex(valid_history, out, ["horse_key"])
        out[last] = lookup.take(raw)
        if mean:
            out[mean] = lookup.aggregate(raw, 5)
        if raw == "past_weight":
            out["horse_weight_history_count"] = np.where(
                lookup.count > 0, lookup.count, np.nan
            )
            out["horse_weight_std_5"] = lookup.aggregate(raw, 5, "std")
            out["horse_last_weight_vs_mean_5"] = (
                out.horse_last_weight - out.horse_mean_weight_5
            )
        del lookup
    for source, ascending in FIELD_RANKS.items():
        out[source + "_field_rank"] = out.groupby("race_id")[source].rank(
            method="average", ascending=ascending, pct=True
        )
    e.require(
        set(feature_order).issubset(out.columns),
        "Qualified schema not fully reconstructed",
    )
    for c in feature_order:
        if c in e.CATEGORICAL or c == "race_class":
            out[c] = out[c].fillna("").astype(str)
        else:
            out[c] = pd.to_numeric(out[c], errors="raise").astype("float32")
            e.require(
                not np.isinf(out[c].to_numpy()).any(), "Infinite historical feature"
            )
    return out[e.KEYS + ["race_date"] + feature_order]


def qualify(root):
    output = root / SHARED
    e.require(
        not output.exists(), "Shared qualified inputs already exist; do not overwrite"
    )
    diagnosis_path = (
        root / "research/active/champion_advantage_diagnosis/diagnosis.json"
    )
    diagnosis = e.read(diagnosis_path)
    e.require(
        diagnosis["status"] == "CHAMPION_ADVANTAGE_DIAGNOSIS_COMPLETE",
        "Complete diagnosis first",
    )
    e.require(
        e.sha(root / "models/active_bundle.json") == e.CHAMPION_SHA, "Champion changed"
    )
    state = e.read(root / "research/active" / e.EXPERIMENT / "experiment.json")
    e.require(
        e.sha(state["feature_source"]["path"]) == state["feature_source"]["sha256"],
        "Frozen target source drift",
    )
    e.require(
        e.sha(state["manifest"]["path"]) == state["manifest"]["sha256"],
        "Champion manifest drift",
    )
    manifest = e.read(state["manifest"]["path"])
    features = qualified_features(manifest)
    target = pd.read_parquet(state["feature_source"]["path"])
    target = target.loc[pd.to_datetime(target.race_date).lt(CUTOFF)].copy()
    target["race_date"] = pd.to_datetime(target.race_date).dt.normalize()
    target["umaban"] = pd.to_numeric(target.umaban, errors="raise").astype(int)
    for c in ("race_id", "horse_id"):
        target[c] = target[c].astype(str)
    binding = state["source_snapshot"]
    snapshot = Path(binding["path"])
    stat = snapshot.stat()
    e.require(
        stat.st_size == binding["size"] and stat.st_mtime_ns == binding["mtime_ns"],
        "Frozen source drift",
    )
    progress = dict(
        status="RECONSTRUCTING",
        source=e.record(Path(__file__)),
        snapshot=binding,
        qualified_features=features,
        excluded_features=[c for c in manifest["feature_columns"] if c not in features],
        assumptions=[
            "retrospective complete listed starting roster; no historical T6 capture certification",
            "declared static roster facts from result records, never finish-dependent participant selection",
            "past published result facts only, target date strictly later than history date",
            "no current odds, popularity, finish, time, closing, passage, weights, weather or condition",
            "no postdated entry fallback for historical weights or actor identity",
        ],
        limitations=[
            "JRA target cohort frozen by the earlier historical source; full mixed-circuit training targets not qualified here",
            "all-circuit raw history is used for horse/jockey/trainer priors; exact original global training population unavailable",
            "missing unsupported live features are excluded, not reconstructed from results",
        ],
        original_training_exact=False,
        tuning=False,
        prospective_rows_used=0,
        current_label_join_before_freeze=False,
    )
    diagnosis["historical_input_qualification"] = progress

    def log(phase, **values):
        progress.update(phase=phase, updated_at=e.timestamp(), **values)
        e.save(diagnosis_path, diagnosis)
        print(phase, values, flush=True)

    log("source_read")
    with sqlite3.connect(snapshot.as_uri() + "?mode=ro&immutable=1", uri=True) as conn:
        conn.execute("PRAGMA query_only=ON")
        listed = pd.read_sql_query(
            "SELECT race_id,umaban,horse_id FROM race_results WHERE length(race_id)=12 AND substr(race_id,5,2) BETWEEN '01' AND '10'",
            conn,
        )
        target = e.complete_field_features(target, listed, include_context=False)
        del listed
        # The target SELECT has no current result, price, time or weight columns.
        card = pd.read_sql_query(
            """SELECT r.race_id,r.umaban,r.horse_id,r.handicap,
            r.horse_name,r.jockey_id,r.jockey_name,r.trainer_id,r.trainer_name,
            COALESCE(NULLIF(v.race_name,''),i.race_name) AS race_name
            FROM race_results r LEFT JOIN race_environment v ON r.race_id=v.race_id
            LEFT JOIN race_info i ON r.race_id=i.race_id
            WHERE length(r.race_id)=12 AND substr(r.race_id,5,2) BETWEEN '01' AND '10'""",
            conn,
            dtype_backend="pyarrow",
        )
        for c in ("race_id", "horse_id"):
            card[c] = card[c].fillna("").astype(str)
        card["umaban"] = pd.to_numeric(card.umaban, errors="coerce")
        card = card.loc[card.umaban.notna()].copy()
        card["umaban"] = card.umaban.astype(int)
        card["handicap"] = number(card.handicap)
        card["race_class"] = card.race_name.map(race_class_from_name)
        target = target.merge(
            card.drop(columns="race_name"),
            on=e.KEYS,
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        e.require(target._merge.eq("both").all(), "Missing declared target facts")
        target = target.drop(columns="_merge")
        del card
        metadata = pd.read_sql_query(
            """SELECT a.race_id,COALESCE(NULLIF(v.race_date,''),i.race_date) AS race_date
            FROM (SELECT DISTINCT race_id FROM race_results) a
            LEFT JOIN race_environment v ON a.race_id=v.race_id
            LEFT JOIN race_info i ON a.race_id=i.race_id""",
            conn,
            dtype_backend="pyarrow",
        )
        text = (
            metadata.race_date.fillna("")
            .astype(str)
            .str.replace("年", "-", regex=False)
            .str.replace("月", "-", regex=False)
            .str.replace("日", "", regex=False)
        )
        metadata["race_date"] = pd.to_datetime(
            text, format="mixed", errors="coerce"
        ).dt.normalize()
        history_ids = (
            metadata.loc[
                metadata.race_date.notna() & metadata.race_date.lt(CUTOFF), "race_id"
            ]
            .astype(str)
            .tolist()
        )
        e.require(
            len(history_ids) == len(set(history_ids)),
            "History metadata many-to-many join",
        )
        del metadata
        query = """SELECT r.race_id,r.umaban,r.row_num,r.horse_id,r.horse_name,r.jockey_id,r.jockey_name,
            r.trainer_id,r.trainer_name,r.time,r.odds,r.popularity,r.horse_weight,r.finish_margin,
            COALESCE(NULLIF(v.race_date,''),i.race_date) AS race_date,v.distance,v.track_type,
            COUNT(*) OVER (PARTITION BY r.race_id) AS listed_field_size
            FROM race_results r LEFT JOIN race_environment v ON r.race_id=v.race_id
            LEFT JOIN race_info i ON r.race_id=i.race_id
            WHERE r.race_id IN ({placeholders})"""
        chunks = []
        raw_rows = 0
        for offset in range(0, len(history_ids), 5000):
            ids = history_ids[offset : offset + 5000]
            sql = query.format(placeholders=",".join("?" for _ in ids))
            chunk = pd.read_sql_query(sql, conn, params=ids, dtype_backend="pyarrow")
            text = (
                chunk.race_date.fillna("")
                .astype(str)
                .str.replace("年", "-", regex=False)
                .str.replace("月", "-", regex=False)
                .str.replace("日", "", regex=False)
            )
            chunk["race_date"] = pd.to_datetime(
                text, format="mixed", errors="raise"
            ).dt.normalize()
            e.require(
                chunk.race_date.lt(CUTOFF).all(),
                "Post-cutoff outcome read in history query",
            )
            raw_rows += len(chunk)
            chunks.append(prepare_history(chunk))
            log(
                "history_read",
                raw_rows=raw_rows,
                historical_races_read=min(offset + len(ids), len(history_ids)),
            )
        history = (
            pd.concat(chunks, ignore_index=True)
            .sort_values(["race_date", "race_id", "umaban"], kind="stable")
            .reset_index(drop=True)
        )
        del chunks
    gc.collect()
    log(
        "strict_prior_day_features",
        history_rows=len(history),
        target_rows=len(target),
        target_races=int(target.race_id.nunique()),
    )
    frame = reconstruct_features(target, history, features)
    e.require(not frame.duplicated(e.KEYS).any(), "Duplicate reconstructed input")
    log("feature_freeze_before_labels")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.parquet")
    frame.to_parquet(temporary, index=False)
    temporary.replace(output)
    progress.update(
        status="PIT_HISTORICAL_INPUTS_QUALIFIED",
        completed_at=e.timestamp(),
        binding=e.record(output),
        rows=len(frame),
        races=int(frame.race_id.nunique()),
        feature_count=len(features),
        date_min=str(frame.race_date.min().date()),
        date_max=str(frame.race_date.max().date()),
        missing_rate={c: float(frame[c].isna().mean()) for c in features},
        same_day_history_violations=0,
        future_history_violations=0,
        current_outcomes_used_as_predictors=False,
        current_label_join_before_freeze=False,
        whole_field_transforms_before_label_join=True,
    )
    e.save(diagnosis_path, diagnosis)
    print(progress["status"], flush=True)


def declared_extra_target(raw, synthetic_birth_years):
    columns = e.KEYS + [
        "race_date",
        "horse_name",
        "jockey_id",
        "jockey_name",
        "trainer_id",
        "trainer_name",
        "sex_age",
        "handicap",
        "waku",
        "distance",
        "track_type",
        "track_direction",
        "race_name",
    ]
    target = raw[columns].copy()
    for c in ("race_id", "horse_id"):
        target[c] = target[c].fillna("").astype(str)
    target["race_date"] = pd.to_datetime(target.race_date).dt.normalize()
    target["umaban"] = pd.to_numeric(target.umaban, errors="coerce").astype("float64")
    numeric_id = target.horse_id.str.fullmatch(r"(?:18|19|20)\d{8}")
    birth_year = target.horse_id.map(synthetic_birth_years).where(
        ~numeric_id, pd.to_numeric(target.horse_id.str[:4], errors="coerce")
    )
    valid_horse = (
        numeric_id | target.horse_id.isin(synthetic_birth_years)
    ) & birth_year.le(target.race_date.dt.year)
    valid_number = (
        target.umaban.notna() & target.umaban.gt(0) & target.umaban.mod(1).eq(0)
    )
    valid_actors = target.jockey_id.fillna("").astype(str).ne(
        ""
    ) & target.trainer_id.fillna("").astype(str).ne("")
    distance = pd.to_numeric(target.distance, errors="coerce")
    valid_race = target.race_id.str.fullmatch(r"\d{12}")
    bad = set(
        target.loc[
            ~valid_race
            | ~valid_horse
            | ~valid_number
            | ~valid_actors
            | distance.isna()
            | distance.le(0),
            "race_id",
        ]
    )
    bad.update(
        target.loc[
            target.duplicated(["race_id", "umaban"], keep=False)
            | target.duplicated(["race_id", "horse_id"], keep=False),
            "race_id",
        ]
    )
    target = target.loc[~target.race_id.isin(bad)].copy()
    target["umaban"] = target.umaban.astype(int)
    e.require(
        target.race_date.lt(CUTOFF).all(), "Extra training crosses historical cutoff"
    )
    sex_age = (
        target.sex_age.fillna("")
        .astype("string[pyarrow]")
        .str.extract(r"([牡牝セ騙せ])\s*(\d+)")
    )
    target["sex"] = sex_age[0].fillna("").replace({"騙": "セ", "せ": "セ"})
    target["age"] = pd.to_numeric(sex_age[1], errors="coerce").astype(float)
    for c in ("handicap", "waku"):
        target[c] = number(target[c])
    target["distance"] = pd.to_numeric(target.distance).astype(float)
    target["race_no"] = pd.to_numeric(target.race_id.str[-2:], errors="raise").astype(
        float
    )
    target["venue_code"] = target.race_id.str[4:6]
    target["venue_name"] = target.venue_code.map(JRA_VENUE_NAMES).fillna(
        target.venue_code
    )
    target["circuit"] = np.where(target.venue_code.between("01", "10"), "JRA", "NAR")
    for c in ("track_type", "track_direction"):
        target[c] = target[c].fillna("").astype(str)
    month = target.race_date.dt.month
    target["season"] = np.select(
        [month.isin([3, 4, 5]), month.isin([6, 7, 8]), month.isin([9, 10, 11])],
        ["spring", "summer", "autumn"],
        default="winter",
    )
    target["race_class"] = target.race_name.map(race_class_from_name)
    e.require(
        not {
            "row_num",
            "finish_position",
            "is_win",
            "odds",
            "time",
            "horse_weight",
        }.intersection(target.columns),
        "Current result entered extra predictors",
    )
    return target.reset_index(drop=True), len(bad)


def bind_extra_labels(features, labels):
    e.require(
        not {"row_num", "finish_position", "is_win"}.intersection(features.columns),
        "Labels entered feature construction",
    )
    labels = labels[e.KEYS + ["row_num"]].copy()
    for c in ("race_id", "horse_id"):
        labels[c] = labels[c].fillna("").astype(str)
    labels = labels.loc[labels.race_id.isin(features.race_id)].copy()
    labels["umaban"] = pd.to_numeric(labels.umaban, errors="coerce").astype("float64")
    valid_key = (
        labels.umaban.notna()
        & labels.umaban.gt(0)
        & labels.umaban.mod(1).eq(0)
        & labels.horse_id.ne("")
    )
    bad = set(labels.loc[~valid_key, "race_id"])
    labels = labels.loc[valid_key].copy()
    labels["umaban"] = labels.umaban.astype(int)
    duplicate = labels.duplicated(
        ["race_id", "umaban"], keep=False
    ) | labels.duplicated(["race_id", "horse_id"], keep=False)
    bad.update(labels.loc[duplicate, "race_id"])
    labels = labels.loc[~labels.race_id.isin(bad)].copy()
    aligned = features[e.KEYS].merge(
        labels[e.KEYS], on=e.KEYS, how="outer", indicator=True, validate="one_to_one"
    )
    bad.update(aligned.loc[aligned._merge.ne("both"), "race_id"])
    labels["finish_position"] = number(labels.row_num)
    joined = features.merge(
        labels.drop(columns="row_num"), on=e.KEYS, how="left", validate="one_to_one"
    )
    valid = joined.groupby("race_id").finish_position.agg(
        lambda x: bool(x.notna().all() and x.ge(1).all() and x.eq(1).sum() == 1)
    )
    valid.loc[valid.index.isin(bad)] = False
    rejected = int((~valid).sum())
    joined = joined.loc[joined.race_id.isin(valid.index[valid])].copy()
    joined["is_win"] = joined.finish_position.eq(1).astype("int8")
    return joined.drop(columns="finish_position"), rejected


def qualify_extra(root):
    import re

    import pyarrow as pa
    import pyarrow.parquet as pq

    from raceai_system.offline_identity import _stable_id

    for name in (
        "champion_stack_oof_refresh_pit91_v1",
        "champion_stack_context_pit91_v1",
    ):
        completed = e.read(root / "research/active" / name / "experiment.json")
        e.require(
            completed["status"] == "COMPLETE" and completed["decision"] == "DROP",
            "Finish the bounded stack family first",
        )
    output = root / SHARED_EXTRA
    temporary = output.with_suffix(".tmp.parquet")
    e.require(
        not output.exists() and not temporary.exists(),
        "Extra data already exists; do not overwrite",
    )
    e.require(
        e.sha(root / "models/active_bundle.json") == e.CHAMPION_SHA, "Champion changed"
    )
    path = root / "research/active/champion_advantage_diagnosis/diagnosis.json"
    diagnosis = e.read(path)
    previous = diagnosis.get("extra_global_input_qualification")
    attempts = diagnosis.setdefault("extra_global_input_qualification_attempts", [])
    if previous is not None:
        e.require(
            previous["status"] == "FAILED",
            "Do not overwrite an active or qualified extra population",
        )
        attempts.append(previous)
    common = diagnosis["historical_input_qualification"]
    e.require(
        e.sha(common["binding"]["path"]) == common["binding"]["sha256"],
        "Common 91-input data changed",
    )
    common_ids = set(
        pd.read_parquet(common["binding"]["path"], columns=["race_id"]).race_id
    )
    snapshot = common["snapshot"]
    stat = Path(snapshot["path"]).stat()
    e.require(
        stat.st_size == snapshot["size"] and stat.st_mtime_ns == snapshot["mtime_ns"],
        "Frozen raw source changed",
    )
    progress = dict(
        status="RECONSTRUCTING_GLOBAL_TRAIN_ONLY",
        attempt=len(attempts) + 1,
        started_at=e.timestamp(),
        worker_pid=os.getpid(),
        source=e.record(Path(__file__)),
        identity_source=e.record(root / "raceai_system/offline_identity.py"),
        snapshot=snapshot,
        common_inputs=common["binding"],
        feature_columns=common["qualified_features"],
        role="TRAIN_ONLY_EXTRA_POPULATION; never validation/calibration/meta; primary JRA universe unchanged",
        label_eligibility="All field transforms first; require exact entry/result identity sets; subsequently reject whole races with missing/nonpositive finish or nonunique winner",
        assumptions=common["assumptions"],
        prospective_rows_used=0,
        production_changes=0,
        target_roster_and_history_source="frozen raw DB only, not the known-inadmissible legacy 149 CSV",
        target_roster_authority="race_entries, populated independently of finish values; race_results is only past history and later labels",
        rows=0,
        races=0,
        invalid_identity_races=0,
        invalid_label_races=0,
    )
    diagnosis["extra_global_input_qualification"] = progress

    def log(phase, **values):
        progress.update(phase=phase, updated_at=e.timestamp(), **values)
        e.save(path, diagnosis)
        print(phase, values, flush=True)

    log("raw_metadata")
    writer = None
    try:
        with sqlite3.connect(
            Path(snapshot["path"]).as_uri() + "?mode=ro&immutable=1", uri=True
        ) as conn:
            conn.execute("PRAGMA query_only=ON")
            profiles = pd.read_sql_query(
                "SELECT horse_id,horse_name,birthday FROM horse_profiles WHERE horse_id LIKE 'nar_horse_%'",
                conn,
            )
            expected = [
                _stable_id("horse", name, re.sub(r"\D", "", birthday or ""))
                for name, birthday in zip(profiles.horse_name, profiles.birthday)
            ]
            e.require(
                profiles.birthday.fillna("").ne("").all()
                and profiles.horse_id.eq(expected).all(),
                "Unresolved synthetic horse identity",
            )
            births = pd.to_datetime(profiles.birthday, format="mixed", errors="coerce")
            allowed = dict(
                zip(
                    profiles.loc[births.notna(), "horse_id"],
                    births.loc[births.notna()].dt.year.astype(int),
                )
            )
            progress["synthetic_identity_check"] = dict(
                profiles=len(profiles),
                exact_hash_matches=len(profiles),
                missing_birthdays=0,
                invalid_calendar_birthdays=int(births.isna().sum()),
                outcome_fields_used=0,
                key="official name + birthday; BLAKE2b digest10",
                target_birth_after_race_rejected=True,
            )
            metadata = pd.read_sql_query(
                """SELECT a.race_id,COALESCE(NULLIF(v.race_date,''),i.race_date) AS race_date
                FROM (SELECT DISTINCT race_id FROM race_results) a LEFT JOIN race_environment v ON a.race_id=v.race_id
                LEFT JOIN race_info i ON a.race_id=i.race_id""",
                conn,
            )
            text = (
                metadata.race_date.fillna("")
                .str.replace("年", "-", regex=False)
                .str.replace("月", "-", regex=False)
                .str.replace("日", "", regex=False)
            )
            metadata["race_date"] = pd.to_datetime(
                text, format="mixed", errors="raise"
            ).dt.normalize()
            e.require(
                metadata.race_id.str[:4].eq(metadata.race_date.dt.strftime("%Y")).all(),
                "History calendar mismatch",
            )
            ids = metadata.loc[metadata.race_date.lt(CUTOFF), "race_id"].tolist()
            e.require(
                len(ids) == len(set(ids)), "Duplicate historical calendar identity"
            )
            extra_ids = [rid for rid in ids if rid not in common_ids]
            query = """SELECT r.race_id,r.umaban,r.row_num,r.horse_id,r.horse_name,r.jockey_id,r.jockey_name,
                r.trainer_id,r.trainer_name,r.time,r.odds,r.popularity,r.horse_weight,r.finish_margin,
                COALESCE(NULLIF(v.race_date,''),i.race_date) AS race_date,v.distance,v.track_type,
                COUNT(*) OVER (PARTITION BY r.race_id) AS listed_field_size
                FROM race_results r LEFT JOIN race_environment v ON r.race_id=v.race_id
                LEFT JOIN race_info i ON r.race_id=i.race_id WHERE r.race_id IN ({})"""
            history_chunks = []
            for offset in range(0, len(ids), 5000):
                batch = ids[offset : offset + 5000]
                raw = pd.read_sql_query(
                    query.format(",".join("?" for _ in batch)),
                    conn,
                    params=batch,
                    dtype_backend="pyarrow",
                )
                text = (
                    raw.race_date.fillna("")
                    .astype(str)
                    .str.replace("年", "-", regex=False)
                    .str.replace("月", "-", regex=False)
                    .str.replace("日", "", regex=False)
                )
                raw["race_date"] = pd.to_datetime(
                    text, format="mixed", errors="raise"
                ).dt.normalize()
                e.require(raw.race_date.lt(CUTOFF).all(), "Post-cutoff history read")
                history_chunks.append(prepare_history(raw))
                log("history_read", historical_races_read=offset + len(batch))
            history = (
                pd.concat(history_chunks, ignore_index=True)
                .sort_values(["race_date", "race_id", "umaban"], kind="stable")
                .reset_index(drop=True)
            )
            del history_chunks, profiles, raw
            for c in (
                "horse_key",
                "jockey_key",
                "trainer_key",
                "track_type",
                "venue_code",
                "distance_bin",
            ):
                history[c] = history[c].astype("category")
            gc.collect()
            feature_hash = hashlib.sha256()
            circuits = {}
            for offset in range(0, len(extra_ids), 60000):
                pieces = []
                for inner in range(offset, min(offset + 60000, len(extra_ids)), 5000):
                    batch = extra_ids[inner : min(inner + 5000, offset + 60000)]
                    pieces.append(
                        pd.read_sql_query(
                            EXTRA_TARGET_QUERY.format(",".join("?" for _ in batch)),
                            conn,
                            params=batch,
                            dtype_backend="pyarrow",
                        )
                    )
                raw = pd.concat(pieces, ignore_index=True)
                del pieces
                if raw.empty:
                    log(
                        "extra_batch_no_entry_records",
                        completed_extra_races=min(offset + 60000, len(extra_ids)),
                    )
                    continue
                text = (
                    raw.race_date.fillna("")
                    .astype(str)
                    .str.replace("年", "-", regex=False)
                    .str.replace("月", "-", regex=False)
                    .str.replace("日", "", regex=False)
                )
                raw["race_date"] = pd.to_datetime(
                    text, format="mixed", errors="raise"
                ).dt.normalize()
                target, rejected = declared_extra_target(raw, allowed)
                progress["invalid_identity_races"] += rejected
                e.require(
                    not target.race_id.isin(common_ids).any(),
                    "Extra training duplicates common race",
                )
                if target.empty:
                    del raw, target
                    gc.collect()
                    log(
                        "extra_batch_no_qualified_roster",
                        completed_extra_races=min(offset + 60000, len(extra_ids)),
                    )
                    continue
                log(
                    "extra_feature_construction",
                    batch=offset // 60000 + 1,
                    target_rows=len(target),
                )
                frame = reconstruct_features(
                    target, history, progress["feature_columns"]
                )
                feature_hash.update(
                    pd.util.hash_pandas_object(frame, index=False).values.tobytes()
                )
                label_pieces = []
                label_ids = frame.race_id.unique().tolist()
                for inner in range(0, len(label_ids), 5000):
                    batch = label_ids[inner : inner + 5000]
                    label_pieces.append(
                        pd.read_sql_query(
                            "SELECT race_id,umaban,horse_id,row_num FROM race_results WHERE race_id IN ("
                            + ",".join("?" for _ in batch)
                            + ")",
                            conn,
                            params=batch,
                            dtype_backend="pyarrow",
                        )
                    )
                frame, rejected = bind_extra_labels(
                    frame, pd.concat(label_pieces, ignore_index=True)
                )
                del label_pieces
                progress["invalid_label_races"] += rejected
                if len(frame):
                    table = pa.Table.from_pandas(frame, preserve_index=False)
                    if writer is None:
                        output.parent.mkdir(parents=True, exist_ok=True)
                        writer = pq.ParquetWriter(
                            temporary, table.schema, compression="snappy"
                        )
                    writer.write_table(table)
                    progress["rows"] += len(frame)
                    progress["races"] += int(frame.race_id.nunique())
                    for circuit, count in frame.circuit.value_counts().items():
                        circuits[circuit] = circuits.get(circuit, 0) + int(count)
                del frame, raw, target
                gc.collect()
                log(
                    "extra_batch_frozen",
                    completed_extra_races=min(offset + 60000, len(extra_ids)),
                )
            e.require(
                writer is not None and progress["rows"] > 0,
                "No qualified extra training data",
            )
            writer.close()
            writer = None
            e.require(
                pq.ParquetFile(temporary).metadata.num_rows == progress["rows"],
                "Incomplete extra dataset",
            )
            temporary.replace(output)
        progress.update(
            status="PIT_GLOBAL_TRAIN_ONLY_INPUTS_QUALIFIED",
            binding=e.record(output),
            completed_at=e.timestamp(),
            feature_hash_before_current_label_joins=feature_hash.hexdigest().upper(),
            runner_counts_by_circuit=circuits,
            common_race_overlap=0,
            same_day_history_violations=0,
            future_history_violations=0,
            current_outcomes_used_as_predictors=False,
            primary_comparison_universe_unchanged=True,
        )
        e.save(path, diagnosis)
        print(progress["status"], flush=True)
    except Exception as exc:
        progress.update(
            status="FAILED",
            error=dict(
                type=type(exc).__name__, message=str(exc), timestamp=e.timestamp()
            ),
        )
        e.save(path, diagnosis)
        raise
    finally:
        if writer is not None:
            writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--qualify-extra", action="store_true")
    args = parser.parse_args()
    (qualify_extra if args.qualify_extra else qualify)(args.root.resolve())


if __name__ == "__main__":
    main()
