"""Adopted historical clock and margin transforms."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd  # noqa: F401

TIME_FEATURES = (
    "hq_median_r1",
    "hq_median_mean3",
    "hq_median_mean5",
    "hq_median_best5",
    "hq_median_ewma5",
    "hq_median_std5",
    "hq_median_trend5",
    "hq_winner_r1",
    "hq_winner_mean3",
    "hq_winner_mean5",
    "hq_winner_best5",
    "hq_field_z_r1",
    "hq_field_z_mean3",
    "hq_field_z_mean5",
    "hq_field_z_std5",
    "hq_field_z_trend5",
    "hq_sec_per_m_mean3",
    "hq_sec_per_m_mean5",
    "hq_sec_per_m_best5",
    "hq_sec_per_m_std5",
    "hq_sec_per_m_trend5",
    "hq_margin_mean5",
    "hq_margin_best5",
    "hq_margin_trend5",
    "hq_margin_missing_rate5",
)


def parse_time(value: object) -> float:
    """Phase9 clock convention, additionally accepting literal seconds."""
    text = str(value).strip()
    clock = re.fullmatch("([0-9]+):([0-9]{2}(?:\\.[0-9]+)?)", text)
    if clock:
        seconds = float(clock[2])
        if seconds >= 60:
            return np.nan
        value = int(clock[1]) * 60 + seconds
    elif re.fullmatch("[0-9]+(?:\\.[0-9]+)?", text):
        value = float(text)
    else:
        return np.nan
    return float(value) if 30 <= float(value) <= 600 else np.nan


def parse_margin(value: object) -> float:
    """Frozen Phase9 literal numeric/fraction semantics; no text approximations."""
    text = str(value).strip()
    if re.fullmatch("[0-9]+(?:\\.[0-9]+)?", text):
        return float(text)
    match = re.fullmatch("(?:([0-9]+)\\.)?([0-9]+)/([0-9]+)", text)
    if match and int(match[3]):
        return float(match[1] or 0) + int(match[2]) / int(match[3])
    return np.nan


def _mean(values: np.ndarray) -> np.ndarray:
    ok = np.isfinite(values)
    count = ok.sum(axis=1)
    return np.divide(
        np.where(ok, values, 0).sum(axis=1),
        count,
        out=np.full(len(values), np.nan),
        where=count > 0,
    )


def _best(values: np.ndarray) -> np.ndarray:
    ok = np.isfinite(values)
    result = np.where(ok, values, np.inf).min(axis=1)
    return np.where(ok.any(axis=1), result, np.nan)


def _std(values: np.ndarray) -> np.ndarray:
    center = _mean(values)
    result = np.sqrt(_mean((values - center[:, None]) ** 2))
    return np.where(np.isfinite(values).sum(axis=1) >= 2, result, np.nan)


def _slope(y: np.ndarray, x: np.ndarray | None = None, minimum: int = 2) -> np.ndarray:
    if x is None:
        x = np.broadcast_to(-np.arange(y.shape[1], dtype=float), y.shape)
    ok = np.isfinite(y) & np.isfinite(x)
    xx, yy = (np.where(ok, x, np.nan), np.where(ok, y, np.nan))
    dx, dy = (xx - _mean(xx)[:, None], yy - _mean(yy)[:, None])
    numerator = np.where(ok, dx * dy, 0).sum(axis=1)
    denominator = np.where(ok, dx * dx, 0).sum(axis=1)
    return np.divide(
        numerator,
        denominator,
        out=np.full(len(y), np.nan),
        where=(ok.sum(axis=1) >= minimum) & (denominator > 1e-20),
    )


def _ewma(values: np.ndarray) -> np.ndarray:
    ok = np.isfinite(values)
    weights = np.power(0.5, np.arange(values.shape[1]))[None, :]
    numerator = np.where(ok, values, 0) * weights
    denominator = (ok * weights).sum(axis=1)
    return np.divide(
        numerator.sum(axis=1),
        denominator,
        out=np.full(len(values), np.nan),
        where=denominator > 0,
    )
