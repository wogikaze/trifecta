"""Adopted v3 sectional-unit repair; not a database writer."""

from __future__ import annotations

import re  # noqa: F401

import numpy as np
import pandas as pd

AVERAGE = "jump_avg_1f_seconds"

AVERAGE = "jump_avg_1f_seconds"


def clock_seconds(values):
    parts = (
        values.fillna("")
        .astype(str)
        .str.extract("^([0-9]+):([0-5][0-9](?:\\.[0-9]+)?)$")
    )
    return pd.to_numeric(parts[0], errors="coerce") * 60 + pd.to_numeric(
        parts[1], errors="coerce"
    )


def split_sectionals(frame):
    required = {"race_kind", "last_3f", "time", "distance", "repair_source_sha256"}
    if not required.issubset(frame):
        raise ValueError("Missing input columns: " + str(sorted(required - set(frame))))
    if AVERAGE in frame:
        raise ValueError(
            "Already version3; refuse to overwrite an existing average-1F column"
        )
    if not frame.race_kind.isin({"FLAT", "JUMP"}).all():
        raise ValueError("Unknown race kind; do not guess the sectional unit")
    source = frame.last_3f.fillna("").astype(str)
    present = source.ne("")
    numeric = source.str.fullmatch("[0-9]+(?:\\.[0-9]+)?")
    if (present & ~numeric).any():
        raise ValueError("Invalid source sectional value; no substring extraction")
    values = pd.to_numeric(source.where(present), errors="raise")
    if (present & (~np.isfinite(values) | values.le(0))).any():
        raise ValueError("Sectional seconds must be finite and positive")
    jump = frame.race_kind.eq("JUMP") & present
    if (
        not frame.loc[jump, "repair_source_sha256"]
        .fillna("")
        .astype(str)
        .str.fullmatch("[A-Fa-f0-9]{64}")
        .all()
    ):
        raise ValueError("Average-1F relocation requires an original-source binding")
    seconds = clock_seconds(frame.time)
    distance = pd.to_numeric(frame.distance, errors="coerce")
    expected = seconds / distance * 200
    plausible = (
        seconds.notna()
        & distance.gt(0)
        & np.isfinite(expected)
        & values.sub(expected).abs().le(0.051)
    )
    if (jump & ~plausible).any():
        raise ValueError(
            "Obstacle value is not the verified whole-race average1F; review the source"
        )
    flat = frame.race_kind.eq("FLAT") & present
    if (flat & seconds.notna() & values.gt(seconds)).any():
        raise ValueError("Closing3F exceeds the entire known running time")
    out = frame.copy()
    out[AVERAGE] = np.nan
    out.loc[jump, AVERAGE] = values[jump].to_numpy(float)
    out.loc[jump, "last_3f"] = ""
    return out
