"""Adopted strict previous-day indexing only."""

import numpy as np
import pandas as pd

from ..utils import JRA_VENUE_NAMES  # noqa: F401


def require(value, message):
    if not value:
        raise ValueError(message)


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


class PriorIndex:
    """Strict prior-day lookup; target values never participate in aggregates."""

    def __init__(self, history, target, keys):
        require(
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
            require(
                codes.max(initial=0) <= np.iinfo(np.int64).max // max(len(unique), 1),
                "PIT identity encoding overflow",
            )
            codes = codes * max(len(unique), 1) + local
        hcode, tcode = (codes[: len(history)], codes[len(history) :])
        require(
            codes.max(initial=0) <= np.iinfo(np.int64).max // stride,
            "PIT date encoding overflow",
        )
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
            require((observed < required).all(), "Same-day or future history")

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
