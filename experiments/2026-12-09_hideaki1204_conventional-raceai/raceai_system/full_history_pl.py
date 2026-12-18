from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import sqlite3
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from numpy.lib.format import open_memmap
from torch import nn

from .artifact_lock import build_artifact_metadata, workspace_job_lock
from .dataset import LEAK_COLUMNS
from .plackett_luce import (
    FIT_END,
    FORMAL_SEEDS,
    TRAIN_END,
    VALIDATION_END,
    censored_top3_log_probability,
    pl_probabilities,
    top3_options_from_finish,
)

MODEL_VERSION = "censored_top3_pl_full_history_v1"
CHUNK_ROWS = 100_000
HYPERPARAMETERS = {
    "hidden_units": [256, 64],
    "dropout": 0.10,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "batch_races": 512,
    "shuffle_block_races": 8192,
    "max_epochs": 60,
    "patience": 8,
    "min_delta": 1e-5,
    "gradient_clip": 5.0,
}
FORBIDDEN_PREFIXES = ("prob_", "order_")
FORBIDDEN_SUFFIXES = ("_rank_model",)
EXTRA_FORBIDDEN = {
    "scored_probability",
    "predicted_payout",
    "expected_value",
    "actual_hit",
    "return_amount",
}


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def _status(output_dir: Path, stage: str, detail: str = "", **extra: object) -> None:
    payload = {"updated_at": _now(), "stage": stage, "detail": detail, **extra}
    _write_json(output_dir / "status.json", payload)
    print(f"[full-history-pl] stage={stage} {detail}", flush=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest().upper()


def _normalize_text(value: object) -> str:
    if value is None or pd.isna(value):
        return "missing"
    text = str(value).strip()
    return text if text and text not in {"nan", "None", "<NA>"} else "missing"


def _feature_schema(
    manifest_path: Path, dataset_path: Path
) -> tuple[list[str], list[str], dict]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    numeric = list(
        dict.fromkeys(str(value) for value in manifest.get("numeric_columns", []))
    )
    categorical = list(
        dict.fromkeys(str(value) for value in manifest.get("categorical_columns", []))
    )
    forbidden = set(LEAK_COLUMNS) | EXTRA_FORBIDDEN
    bad = [
        column
        for column in numeric + categorical
        if column in forbidden
        or column.startswith(FORBIDDEN_PREFIXES)
        or column.endswith(FORBIDDEN_SUFFIXES)
    ]
    if bad:
        raise ValueError(f"feature manifest contains forbidden columns: {sorted(bad)}")
    overlap = sorted(set(numeric) & set(categorical))
    if overlap:
        raise ValueError(f"numeric/categorical columns overlap: {overlap}")
    if not numeric:
        raise ValueError("full-history PL requires numeric features")
    header = pd.read_csv(dataset_path, nrows=0).columns.tolist()
    missing = [column for column in numeric + categorical if column not in header]
    audit = {
        "manifest": str(manifest_path),
        "manifest_version": manifest.get("version"),
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "missing_columns_filled": missing,
    }
    return numeric, categorical, audit


def _selected_ids_for_limit(
    dataset_path: Path, max_races: int | None
) -> set[str] | None:
    if not max_races:
        return None
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        dataset_path,
        usecols=["race_id", "race_date"],
        dtype={"race_id": str},
        chunksize=CHUNK_ROWS,
        low_memory=False,
    ):
        chunk["race_date"] = pd.to_datetime(chunk["race_date"], errors="coerce")
        chunks.append(chunk.dropna(subset=["race_date"]).drop_duplicates("race_id"))
    dates = pd.concat(chunks, ignore_index=True).drop_duplicates("race_id", keep="last")
    dates = dates[dates["race_date"] <= FIT_END].sort_values(["race_date", "race_id"])
    requested = max(9, int(max_races))
    allocation = {
        "train": max(3, int(requested * 0.60)),
        "validation": max(3, int(requested * 0.20)),
    }
    allocation["selection"] = max(3, requested - sum(allocation.values()))
    masks = {
        "train": dates["race_date"] <= TRAIN_END,
        "validation": (dates["race_date"] > TRAIN_END)
        & (dates["race_date"] <= VALIDATION_END),
        "selection": (dates["race_date"] > VALIDATION_END)
        & (dates["race_date"] <= FIT_END),
    }
    selected: set[str] = set()
    for name, mask in masks.items():
        values = dates.loc[mask, "race_id"].astype(str).tolist()
        count = min(len(values), allocation[name])
        if count:
            positions = np.linspace(0, len(values) - 1, num=count, dtype=int)
            selected.update(values[position] for position in positions)
    return selected


def _entry_counts(
    root: Path, selected_ids: set[str] | None
) -> tuple[dict[str, int], str]:
    db_path = root / "data" / "race_database.db"
    counts: dict[str, int] = {}
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=60.0) as conn:
        if selected_ids is None:
            rows = conn.execute(
                """
                SELECT race_id, count(*)
                FROM race_entries
                WHERE trim(coalesce(entry_status, ''))=''
                GROUP BY race_id
                """
            )
            counts = {str(race_id): int(count) for race_id, count in rows}
        else:
            identifiers = sorted(selected_ids)
            for start in range(0, len(identifiers), 800):
                part = identifiers[start : start + 800]
                placeholders = ",".join("?" for _ in part)
                rows = conn.execute(
                    f"""
                    SELECT race_id, count(*)
                    FROM race_entries
                    WHERE trim(coalesce(entry_status, ''))=''
                      AND race_id IN ({placeholders})
                    GROUP BY race_id
                    """,
                    part,
                )
                counts.update({str(race_id): int(count) for race_id, count in rows})
    digest = hashlib.sha256()
    for race_id, count in sorted(counts.items()):
        digest.update(f"{race_id}|{count}\n".encode("utf-8"))
    return counts, digest.hexdigest().upper()


def _iter_races(
    dataset_path: Path,
    numeric: Sequence[str],
    categorical: Sequence[str],
    selected_ids: set[str] | None,
) -> Iterator[pd.DataFrame]:
    header = set(pd.read_csv(dataset_path, nrows=0).columns)
    required = ["race_id", "umaban", "race_date", "finish_position"]
    usecols = [
        column
        for column in required + list(numeric) + list(categorical)
        if column in header
    ]
    carry = pd.DataFrame()
    completed: set[str] = set()
    previous_date: pd.Timestamp | None = None
    for chunk in pd.read_csv(
        dataset_path,
        usecols=usecols,
        dtype={"race_id": str, "umaban": str},
        chunksize=CHUNK_ROWS,
        low_memory=False,
    ):
        chunk["race_id"] = chunk["race_id"].astype(str)
        if selected_ids is not None:
            chunk = chunk[chunk["race_id"].isin(selected_ids)].copy()
            if chunk.empty:
                continue
        for column in numeric:
            if column not in chunk:
                chunk[column] = np.nan
            chunk[column] = pd.to_numeric(chunk[column], errors="coerce")
        for column in categorical:
            if column not in chunk:
                chunk[column] = "missing"
        chunk["umaban"] = (
            chunk["umaban"].astype(str).str.replace(r"\.0$", "", regex=True)
        )
        chunk["race_date"] = pd.to_datetime(chunk["race_date"], errors="coerce")
        chunk["finish_position"] = pd.to_numeric(
            chunk["finish_position"], errors="coerce"
        )
        if not carry.empty:
            chunk = pd.concat([carry, chunk], ignore_index=True)
        last_id = str(chunk["race_id"].iloc[-1])
        carry = chunk[chunk["race_id"] == last_id].copy()
        complete = chunk[chunk["race_id"] != last_id]
        for race_id, race in complete.groupby("race_id", sort=False):
            identifier = str(race_id)
            if identifier in completed:
                raise RuntimeError(f"dataset is not race-contiguous: {identifier}")
            completed.add(identifier)
            if selected_ids is not None and identifier not in selected_ids:
                continue
            current_date = race["race_date"].dropna()
            if not current_date.empty:
                date = pd.Timestamp(current_date.iloc[0])
                if previous_date is not None and date < previous_date:
                    raise RuntimeError("dataset is not ordered by race_date")
                previous_date = date
            yield race.reset_index(drop=True)
    if not carry.empty:
        identifier = str(carry["race_id"].iloc[0])
        if identifier in completed:
            raise RuntimeError(f"dataset is not race-contiguous: {identifier}")
        if selected_ids is None or identifier in selected_ids:
            yield carry.reset_index(drop=True)


def _eligibility(
    race: pd.DataFrame, entry_counts: dict[str, int]
) -> tuple[bool, str, np.ndarray]:
    race_id = str(race["race_id"].iloc[0])
    date = race["race_date"].dropna()
    if date.empty or pd.Timestamp(date.iloc[0]) > FIT_END:
        return False, "outside_fixed_period", np.empty((0, 3), dtype=np.int64)
    if race_id not in entry_counts:
        return False, "race_entries_missing", np.empty((0, 3), dtype=np.int64)
    if len(race) < 3:
        return False, "fewer_than_three_rows", np.empty((0, 3), dtype=np.int64)
    if int(entry_counts[race_id]) != len(race):
        return (
            False,
            "starter_feature_result_mismatch",
            np.empty((0, 3), dtype=np.int64),
        )
    if race["umaban"].astype(str).nunique() != len(race):
        return False, "duplicate_umaban", np.empty((0, 3), dtype=np.int64)
    finish = race["finish_position"].to_numpy(dtype=float)
    if not np.isfinite(finish).all():
        return False, "non_numeric_finish", np.empty((0, 3), dtype=np.int64)
    options = top3_options_from_finish(finish)
    if not len(options):
        return False, "top3_unavailable", options
    return True, "", options


def _scan_statistics(
    dataset_path: Path,
    numeric: list[str],
    categorical: list[str],
    selected_ids: set[str] | None,
    entry_counts: dict[str, int],
    output_dir: Path,
) -> dict:
    sums = np.zeros(len(numeric), dtype=np.float64)
    sums_squared = np.zeros(len(numeric), dtype=np.float64)
    counts = np.zeros(len(numeric), dtype=np.int64)
    categories: dict[str, set[str]] = {column: set() for column in categorical}
    excluded: dict[str, int] = defaultdict(int)
    split_races = {"train": 0, "validation": 0, "selection_forbidden": 0}
    split_rows = {"train": 0, "validation": 0, "selection_forbidden": 0}
    eligible_races = 0
    eligible_rows = 0
    tie_races = 0
    for race in _iter_races(dataset_path, numeric, categorical, selected_ids):
        accepted, reason, options = _eligibility(race, entry_counts)
        if not accepted:
            excluded[reason] += 1
            continue
        date = pd.Timestamp(race["race_date"].dropna().iloc[0])
        if date <= TRAIN_END:
            split = "train"
        elif date <= VALIDATION_END:
            split = "validation"
        else:
            split = "selection_forbidden"
        eligible_races += 1
        eligible_rows += len(race)
        split_races[split] += 1
        split_rows[split] += len(race)
        tie_races += int(len(options) > 1)
        if split == "train":
            values = race[numeric].to_numpy(dtype=np.float64, copy=False)
            finite = np.isfinite(values)
            safe = np.where(finite, values, 0.0)
            sums += safe.sum(axis=0)
            sums_squared += np.square(safe).sum(axis=0)
            counts += finite.sum(axis=0)
            for column in categorical:
                categories[column].update(
                    _normalize_text(value) for value in race[column]
                )
        if eligible_races % 25_000 == 0:
            _status(
                output_dir,
                "cache_scan",
                f"eligible_races={eligible_races:,} rows={eligible_rows:,}",
                eligible_races=eligible_races,
                eligible_rows=eligible_rows,
            )
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    variances = np.divide(
        sums_squared, counts, out=np.ones_like(sums_squared), where=counts > 0
    ) - np.square(means)
    standard_deviations = np.sqrt(np.maximum(variances, 1e-12))
    standard_deviations[
        ~np.isfinite(standard_deviations) | (standard_deviations < 1e-6)
    ] = 1.0
    vocabularies: dict[str, list[str]] = {}
    for column, values in categories.items():
        if len(values) > 512:
            raise ValueError(
                f"unexpected high-cardinality categorical feature: {column}={len(values)}"
            )
        vocabularies[column] = sorted(values)
    return {
        "eligible_races": eligible_races,
        "eligible_rows": eligible_rows,
        "tie_races": tie_races,
        "excluded": dict(excluded),
        "split_races": split_races,
        "split_rows": split_rows,
        "numeric_mean": means.tolist(),
        "numeric_std": standard_deviations.tolist(),
        "numeric_observed": counts.tolist(),
        "all_missing_numeric": [
            numeric[index] for index in np.flatnonzero(counts == 0)
        ],
        "categorical_vocabularies": vocabularies,
    }


def _build_cache(
    root: Path,
    dataset_path: Path,
    feature_manifest_path: Path,
    output_dir: Path,
    max_races: int | None,
) -> Path:
    numeric, categorical, feature_audit = _feature_schema(
        feature_manifest_path, dataset_path
    )
    _status(output_dir, "hash_inputs", "hashing dataset and feature manifest")
    dataset_hash = _sha256(dataset_path)
    manifest_hash = _sha256(feature_manifest_path)
    cache_dir = output_dir / "cache"
    cache_manifest = cache_dir / "cache_manifest.json"
    if cache_manifest.exists():
        payload = json.loads(cache_manifest.read_text(encoding="utf-8"))
        if (
            payload.get("dataset_sha256") == dataset_hash
            and payload.get("feature_manifest_sha256") == manifest_hash
            and payload.get("max_races") == max_races
        ):
            _status(output_dir, "cache_reused", str(cache_manifest))
            return cache_manifest

    selected_ids = _selected_ids_for_limit(dataset_path, max_races)
    _status(
        output_dir,
        "entry_snapshot",
        f"selected={len(selected_ids) if selected_ids is not None else 'all'}",
    )
    entry_counts, entry_digest = _entry_counts(root, selected_ids)
    statistics = _scan_statistics(
        dataset_path,
        numeric,
        categorical,
        selected_ids,
        entry_counts,
        output_dir,
    )
    if (
        statistics["split_races"]["train"] < 3
        or statistics["split_races"]["validation"] < 2
    ):
        raise RuntimeError(
            f"insufficient full-history cohort: {statistics['split_races']}"
        )

    temporary = output_dir / f"cache.tmp.{os.getpid()}"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    row_count = int(statistics["eligible_rows"])
    race_count = int(statistics["eligible_races"])
    numeric_matrix = open_memmap(
        temporary / "numeric.npy",
        mode="w+",
        dtype=np.float32,
        shape=(row_count, len(numeric)),
    )
    categorical_matrix = open_memmap(
        temporary / "categorical.npy",
        mode="w+",
        dtype=np.int16,
        shape=(row_count, len(categorical)),
    )
    offsets = open_memmap(
        temporary / "race_offsets.npy",
        mode="w+",
        dtype=np.int64,
        shape=(race_count + 1,),
    )
    dates = open_memmap(
        temporary / "race_dates.npy", mode="w+", dtype=np.int32, shape=(race_count,)
    )
    top3 = open_memmap(
        temporary / "top3.npy", mode="w+", dtype=np.int16, shape=(race_count, 3)
    )
    means = np.asarray(statistics["numeric_mean"], dtype=np.float64)
    standard_deviations = np.asarray(statistics["numeric_std"], dtype=np.float64)
    mappings = {
        column: {
            value: index + 1
            for index, value in enumerate(
                statistics["categorical_vocabularies"][column]
            )
        }
        for column in categorical
    }
    tie_options: dict[str, list[list[int]]] = {}
    race_ids: list[str] = []
    row_position = 0
    race_position = 0
    offsets[0] = 0
    digest = hashlib.sha256()
    _status(output_dir, "cache_write", f"races={race_count:,} rows={row_count:,}")
    for race in _iter_races(dataset_path, numeric, categorical, selected_ids):
        accepted, _, options = _eligibility(race, entry_counts)
        if not accepted:
            continue
        length = len(race)
        values = race[numeric].to_numpy(dtype=np.float64, copy=False)
        values = np.where(np.isfinite(values), values, means)
        values = (values - means) / standard_deviations
        numeric_matrix[row_position : row_position + length] = values.astype(np.float32)
        for column_position, column in enumerate(categorical):
            mapping = mappings[column]
            categorical_matrix[
                row_position : row_position + length, column_position
            ] = [mapping.get(_normalize_text(value), 0) for value in race[column]]
        race_id = str(race["race_id"].iloc[0])
        date = pd.Timestamp(race["race_date"].dropna().iloc[0])
        race_ids.append(race_id)
        digest.update(f"{race_id}\n".encode("utf-8"))
        dates[race_position] = int((date.normalize() - pd.Timestamp("1970-01-01")).days)
        top3[race_position] = options[0].astype(np.int16)
        if len(options) > 1:
            tie_options[str(race_position)] = options.astype(int).tolist()
        row_position += length
        race_position += 1
        offsets[race_position] = row_position
        if race_position % 25_000 == 0:
            _status(
                output_dir,
                "cache_write",
                f"races={race_position:,}/{race_count:,} rows={row_position:,}/{row_count:,}",
                races=race_position,
                target_races=race_count,
                rows=row_position,
                target_rows=row_count,
            )
    if row_position != row_count or race_position != race_count:
        raise RuntimeError(
            f"cache count mismatch rows={row_position}/{row_count} races={race_position}/{race_count}"
        )
    arrays = (numeric_matrix, categorical_matrix, offsets, dates, top3)
    for value in arrays:
        value.flush()
    (temporary / "race_ids.txt").write_text(
        "\n".join(race_ids) + "\n", encoding="utf-8"
    )
    _write_json(temporary / "tie_options.json", tie_options)
    payload = {
        "version": MODEL_VERSION,
        "created_at": _now(),
        "dataset": str(dataset_path),
        "dataset_sha256": dataset_hash,
        "feature_manifest": str(feature_manifest_path),
        "feature_manifest_sha256": manifest_hash,
        "entry_count_snapshot_sha256": entry_digest,
        "entry_count_races": len(entry_counts),
        "max_races": max_races,
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "feature_audit": feature_audit,
        "statistics": statistics,
        "race_id_sha256": digest.hexdigest().upper(),
        "array_files": {
            "numeric": "numeric.npy",
            "categorical": "categorical.npy",
            "race_offsets": "race_offsets.npy",
            "race_dates": "race_dates.npy",
            "top3": "top3.npy",
            "tie_options": "tie_options.json",
            "race_ids": "race_ids.txt",
        },
    }
    _write_json(temporary / "cache_manifest.json", payload)
    # Windows keeps the directory locked while a memmap handle is open.
    for value in arrays:
        mmap = getattr(value, "_mmap", None)
        if mmap is not None:
            mmap.close()
    del numeric_matrix, categorical_matrix, offsets, dates, top3, arrays
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    os.replace(temporary, cache_dir)
    _status(output_dir, "cache_completed", str(cache_manifest))
    return cache_manifest


@dataclass
class FullHistoryCache:
    directory: Path
    manifest: dict
    numeric: np.ndarray
    categorical: np.ndarray
    offsets: np.ndarray
    dates: np.ndarray
    top3: np.ndarray
    tie_options: dict[int, np.ndarray]

    @classmethod
    def load(cls, manifest_path: str | Path) -> "FullHistoryCache":
        path = Path(manifest_path)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        directory = path.parent
        files = manifest["array_files"]
        ties = json.loads(
            (directory / files["tie_options"]).read_text(encoding="utf-8")
        )
        return cls(
            directory=directory,
            manifest=manifest,
            numeric=np.load(directory / files["numeric"], mmap_mode="r"),
            categorical=np.load(directory / files["categorical"], mmap_mode="r"),
            offsets=np.load(directory / files["race_offsets"], mmap_mode="r"),
            dates=np.load(directory / files["race_dates"], mmap_mode="r"),
            top3=np.load(directory / files["top3"], mmap_mode="r"),
            tie_options={
                int(key): np.asarray(value, dtype=np.int64)
                for key, value in ties.items()
            },
        )


class FullHistoryPLNetwork(nn.Module):
    def __init__(self, numeric_count: int, category_sizes: Sequence[int]) -> None:
        super().__init__()
        self.numeric_count = int(numeric_count)
        self.category_sizes = [int(value) for value in category_sizes]
        self.embedding_dimensions = [
            min(16, max(2, int(math.ceil(math.sqrt(size + 1)))))
            for size in self.category_sizes
        ]
        self.embeddings = nn.ModuleList(
            nn.Embedding(size + 1, dimension)
            for size, dimension in zip(
                self.category_sizes, self.embedding_dimensions, strict=True
            )
        )
        input_dim = self.numeric_count + sum(self.embedding_dimensions)
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(64, 1),
        )

    def forward(self, numeric: torch.Tensor, categorical: torch.Tensor) -> torch.Tensor:
        parts = [numeric]
        for index, embedding in enumerate(self.embeddings):
            parts.append(embedding(categorical[..., index]))
        return self.network(torch.cat(parts, dim=-1)).squeeze(-1)


def _set_device(seed: int, requested: str) -> torch.device:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    if requested == "gpu":
        if not torch.cuda.is_available():
            raise RuntimeError("GPU was requested but torch.cuda is unavailable")
        return torch.device("cuda")
    return torch.device("cpu")


def _model_utilities(
    model: nn.Module,
    numeric: torch.Tensor,
    categorical: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    forward_race = getattr(model, "forward_race", None)
    if callable(forward_race):
        return forward_race(numeric, categorical, valid)
    return model(numeric, categorical)


def _batch_loss(
    model: nn.Module,
    cache: FullHistoryCache,
    race_indices: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    lengths = cache.offsets[race_indices + 1] - cache.offsets[race_indices]
    maximum = int(lengths.max())
    numeric = np.zeros(
        (len(race_indices), maximum, cache.numeric.shape[1]), dtype=np.float32
    )
    categorical = np.zeros(
        (len(race_indices), maximum, cache.categorical.shape[1]), dtype=np.int64
    )
    valid = np.zeros((len(race_indices), maximum), dtype=bool)
    for row, (race_index, length) in enumerate(zip(race_indices, lengths, strict=True)):
        start = int(cache.offsets[race_index])
        end = int(cache.offsets[race_index + 1])
        numeric[row, :length] = cache.numeric[start:end]
        categorical[row, :length] = cache.categorical[start:end]
        valid[row, :length] = True
    numeric_tensor = torch.as_tensor(numeric, dtype=torch.float32, device=device)
    categorical_tensor = torch.as_tensor(categorical, dtype=torch.long, device=device)
    valid_tensor = torch.as_tensor(valid, dtype=torch.bool, device=device)
    labels = torch.as_tensor(cache.top3[race_indices], dtype=torch.long, device=device)
    utilities = _model_utilities(
        model, numeric_tensor, categorical_tensor, valid_tensor
    )
    masked = utilities.masked_fill(~valid_tensor, float("-inf"))
    first = labels[:, 0:1]
    second = labels[:, 1:2]
    third = labels[:, 2:3]
    log_probability = utilities.gather(1, first).squeeze(1) - torch.logsumexp(
        masked, dim=1
    )
    after_first = valid_tensor.clone()
    after_first.scatter_(1, first, False)
    log_probability = (
        log_probability
        + utilities.gather(1, second).squeeze(1)
        - torch.logsumexp(utilities.masked_fill(~after_first, float("-inf")), dim=1)
    )
    after_second = after_first.clone()
    after_second.scatter_(1, second, False)
    log_probability = (
        log_probability
        + utilities.gather(1, third).squeeze(1)
        - torch.logsumexp(utilities.masked_fill(~after_second, float("-inf")), dim=1)
    )
    losses = -log_probability
    tie_rows: list[torch.Tensor] = []
    non_tie = torch.ones(len(race_indices), dtype=torch.bool, device=device)
    for row, race_index in enumerate(race_indices):
        options = cache.tie_options.get(int(race_index))
        if options is None:
            continue
        non_tie[row] = False
        tie_rows.append(
            -censored_top3_log_probability(utilities[row, : int(lengths[row])], options)
        )
    total = losses[non_tie].sum()
    if tie_rows:
        total = total + torch.stack(tie_rows).sum()
    return total / len(race_indices)


def _race_batches(
    indices: np.ndarray, rng: np.random.Generator | None
) -> Iterator[np.ndarray]:
    batch_size = int(HYPERPARAMETERS["batch_races"])
    block_size = int(HYPERPARAMETERS["shuffle_block_races"])
    if rng is None:
        for start in range(0, len(indices), batch_size):
            yield indices[start : start + batch_size]
        return
    block_starts = np.arange(0, len(indices), block_size)
    rng.shuffle(block_starts)
    for block_start in block_starts:
        part = indices[block_start : min(len(indices), block_start + block_size)].copy()
        rng.shuffle(part)
        for start in range(0, len(part), batch_size):
            yield part[start : start + batch_size]


def _mean_loss(
    model: nn.Module,
    cache: FullHistoryCache,
    indices: np.ndarray,
    device: torch.device,
) -> float:
    model.eval()
    weighted = 0.0
    rows = 0
    with torch.no_grad():
        for batch in _race_batches(indices, None):
            loss = float(_batch_loss(model, cache, batch, device).detach().cpu())
            weighted += loss * len(batch)
            rows += len(batch)
    return weighted / rows if rows else float("nan")


def _new_model(cache: FullHistoryCache) -> FullHistoryPLNetwork:
    vocabularies = cache.manifest["statistics"]["categorical_vocabularies"]
    category_sizes = [
        len(vocabularies[column]) for column in cache.manifest["categorical_columns"]
    ]
    return FullHistoryPLNetwork(cache.numeric.shape[1], category_sizes)


def _fit_validation(
    cache: FullHistoryCache,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    seed: int,
    requested_device: str,
    output_dir: Path,
    max_epochs: int,
    patience: int,
    model_factory: Callable[[FullHistoryCache], nn.Module] = _new_model,
) -> tuple[dict[str, torch.Tensor], int, list[dict], str]:
    device = _set_device(seed, requested_device)
    model = model_factory(cache).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(HYPERPARAMETERS["learning_rate"]),
        weight_decay=float(HYPERPARAMETERS["weight_decay"]),
    )
    rng = np.random.default_rng(seed)
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    history: list[dict] = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        total = 0.0
        races = 0
        for batch in _race_batches(train_indices, rng):
            optimizer.zero_grad(set_to_none=True)
            loss = _batch_loss(model, cache, batch, device)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite full-history PL loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(HYPERPARAMETERS["gradient_clip"])
            )
            optimizer.step()
            total += float(loss.detach().cpu()) * len(batch)
            races += len(batch)
        validation_loss = _mean_loss(model, cache, validation_indices, device)
        row = {
            "epoch": epoch,
            "train_nll": total / races,
            "validation_nll": validation_loss,
        }
        history.append(row)
        _status(
            output_dir,
            "fit_validation",
            f"seed={seed} epoch={epoch}/{max_epochs} validation_nll={validation_loss:.6f}",
            seed=seed,
            epoch=epoch,
            max_epochs=max_epochs,
            device=device.type,
        )
        if validation_loss < best_loss - float(HYPERPARAMETERS["min_delta"]):
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError("full-history PL produced no checkpoint")
    return best_state, best_epoch, history, device.type


def _fit_fixed(
    cache: FullHistoryCache,
    indices: np.ndarray,
    seed: int,
    requested_device: str,
    epochs: int,
    output_dir: Path,
    model_factory: Callable[[FullHistoryCache], nn.Module] = _new_model,
) -> tuple[nn.Module, str]:
    device = _set_device(seed, requested_device)
    model = model_factory(cache).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(HYPERPARAMETERS["learning_rate"]),
        weight_decay=float(HYPERPARAMETERS["weight_decay"]),
    )
    rng = np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        races = 0
        for batch in _race_batches(indices, rng):
            optimizer.zero_grad(set_to_none=True)
            loss = _batch_loss(model, cache, batch, device)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite full-history PL final loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(HYPERPARAMETERS["gradient_clip"])
            )
            optimizer.step()
            total += float(loss.detach().cpu()) * len(batch)
            races += len(batch)
        _status(
            output_dir,
            "final_fit",
            f"seed={seed} epoch={epoch}/{epochs} nll={total / races:.6f}",
            seed=seed,
            epoch=epoch,
            max_epochs=epochs,
            device=device.type,
        )
    return model.cpu(), device.type


def _run_full_history_pl_experiment(
    root: str | Path,
    dataset: str | Path,
    feature_manifest: str | Path,
    output_dir: str | Path,
    device: str = "gpu",
    preflight: bool = False,
    max_races: int | None = None,
) -> Path:
    root_path = Path(root).resolve()
    dataset_path = Path(dataset).resolve()
    feature_manifest_path = Path(feature_manifest).resolve()
    output = Path(output_dir)
    if not output.is_absolute():
        output = root_path / output
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if device == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("GPU was requested but torch.cuda is unavailable")
    _status(output, "start", f"preflight={preflight} device={device}")
    cache_manifest = _build_cache(
        root_path,
        dataset_path,
        feature_manifest_path,
        output,
        max_races if max_races is not None else (300 if preflight else None),
    )
    cache = FullHistoryCache.load(cache_manifest)
    train_end_day = int((TRAIN_END.normalize() - pd.Timestamp("1970-01-01")).days)
    validation_end_day = int(
        (VALIDATION_END.normalize() - pd.Timestamp("1970-01-01")).days
    )
    fit_end_day = int((FIT_END.normalize() - pd.Timestamp("1970-01-01")).days)
    train_indices = np.flatnonzero(cache.dates <= train_end_day)
    validation_indices = np.flatnonzero(
        (cache.dates > train_end_day) & (cache.dates <= validation_end_day)
    )
    fit_indices = np.flatnonzero(cache.dates <= fit_end_day)
    seeds = (17,) if preflight else FORMAL_SEEDS
    max_epochs = 2 if preflight else int(HYPERPARAMETERS["max_epochs"])
    patience = max_epochs if preflight else int(HYPERPARAMETERS["patience"])
    best_epochs: dict[str, int] = {}
    histories: dict[str, list[dict]] = {}
    devices: dict[str, str] = {}
    states: dict[int, dict[str, torch.Tensor]] = {}
    for seed in seeds:
        state, best_epoch, history, used_device = _fit_validation(
            cache,
            train_indices,
            validation_indices,
            seed,
            device,
            output,
            max_epochs,
            patience,
        )
        states[seed] = state
        best_epochs[str(seed)] = best_epoch
        histories[str(seed)] = history
        devices[str(seed)] = used_device

    probe_model = _new_model(cache)
    probe_model.load_state_dict(states[seeds[0]])
    race_index = int(validation_indices[0])
    start = int(cache.offsets[race_index])
    end = int(cache.offsets[race_index + 1])
    with torch.no_grad():
        values = probe_model(
            torch.as_tensor(
                np.array(cache.numeric[start:end], copy=True), dtype=torch.float32
            ),
            torch.as_tensor(
                np.array(cache.categorical[start:end], copy=True), dtype=torch.long
            ),
        ).numpy()
    probability = pl_probabilities(values - float(values.mean()))
    checks = {
        "cuda_available": torch.cuda.is_available(),
        "requested_device": device,
        "used_devices": devices,
        "win_sum": float(probability["win"].sum()),
        "exacta_sum": float(probability["exacta"].sum()),
        "trifecta_sum": float(probability["trifecta"].sum()),
    }
    if preflight:
        result = {
            "version": MODEL_VERSION,
            "status": "preflight_passed",
            "created_at": _now(),
            "elapsed_seconds": time.perf_counter() - started,
            "cache_manifest": str(cache_manifest),
            "best_epochs": best_epochs,
            "history": histories,
            "numerical_checks": checks,
            "production_connected": False,
        }
        path = output / "preflight.json"
        _write_json(path, result)
        _status(output, "preflight_completed", str(path))
        return path

    model_paths: dict[str, str] = {}
    final_devices: dict[str, str] = {}
    for seed in FORMAL_SEEDS:
        model, used_device = _fit_fixed(
            cache,
            fit_indices,
            seed,
            device,
            best_epochs[str(seed)],
            output,
        )
        path = output / f"full_history_pl_seed_{seed}.pt"
        torch.save(
            {
                "version": MODEL_VERSION,
                "numeric_count": int(cache.numeric.shape[1]),
                "category_sizes": model.category_sizes,
                "seed": seed,
                "state_dict": model.state_dict(),
            },
            path,
        )
        model_paths[str(seed)] = str(path)
        final_devices[str(seed)] = used_device
    manifest = {
        "version": MODEL_VERSION,
        "status": "trained_not_activated",
        "created_at": _now(),
        "preregistration": "reports/research_vnext/h2f_full_history_pl_preregistration_20260722.md",
        "dataset_cutoff": str(FIT_END.date()),
        "cache_manifest": str(cache_manifest),
        "device_requested": device,
        "development_devices": devices,
        "final_devices": final_devices,
        "seeds": list(FORMAL_SEEDS),
        "best_epochs": best_epochs,
        "hyperparameters": HYPERPARAMETERS,
        "model_paths": model_paths,
        "numerical_checks": checks,
        "elapsed_seconds": time.perf_counter() - started,
        "production_connected": False,
        "forward_activated": False,
        "artifact_lock": build_artifact_metadata(
            root_path,
            dataset_path,
            FORMAL_SEEDS,
            db_snapshot_collected_at=str(cache.manifest.get("created_at") or ""),
        ),
    }
    manifest_path = output / "full_history_pl_manifest.json"
    _write_json(manifest_path, manifest)
    _write_json(output / "development_history.json", histories)
    _status(output, "trained_not_activated", str(manifest_path))
    return manifest_path


def run_full_history_pl_experiment(
    root: str | Path,
    dataset: str | Path,
    feature_manifest: str | Path,
    output_dir: str | Path,
    device: str = "gpu",
    preflight: bool = False,
    max_races: int | None = None,
) -> Path:
    with workspace_job_lock(root, "heavy_model_pipeline", timeout_seconds=1.0):
        return _run_full_history_pl_experiment(
            root,
            dataset,
            feature_manifest,
            output_dir,
            device=device,
            preflight=preflight,
            max_races=max_races,
        )


def load_full_history_pl_models(
    manifest_path: str | Path,
) -> tuple[dict, FullHistoryCache, list[FullHistoryPLNetwork]]:
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    cache = FullHistoryCache.load(manifest["cache_manifest"])
    models: list[FullHistoryPLNetwork] = []
    for seed in manifest["seeds"]:
        payload = torch.load(
            manifest["model_paths"][str(seed)],
            map_location="cpu",
            weights_only=True,
        )
        model = FullHistoryPLNetwork(
            payload["numeric_count"], payload["category_sizes"]
        )
        model.load_state_dict(payload["state_dict"])
        model.eval()
        models.append(model)
    return manifest, cache, models


def transform_full_history_features(
    frame: pd.DataFrame, cache: FullHistoryCache
) -> tuple[np.ndarray, np.ndarray]:
    numeric_columns = cache.manifest["numeric_columns"]
    categorical_columns = cache.manifest["categorical_columns"]
    statistics = cache.manifest["statistics"]
    source = frame.copy()
    for column in numeric_columns:
        if column not in source:
            source[column] = np.nan
        source[column] = pd.to_numeric(source[column], errors="coerce")
    means = np.asarray(statistics["numeric_mean"], dtype=np.float64)
    standard_deviations = np.asarray(statistics["numeric_std"], dtype=np.float64)
    numeric = source[numeric_columns].to_numpy(dtype=np.float64)
    numeric = np.where(np.isfinite(numeric), numeric, means)
    numeric = ((numeric - means) / standard_deviations).astype(np.float32)
    categorical = np.zeros((len(source), len(categorical_columns)), dtype=np.int64)
    for position, column in enumerate(categorical_columns):
        if column not in source:
            source[column] = "missing"
        vocabulary = statistics["categorical_vocabularies"][column]
        mapping = {value: index + 1 for index, value in enumerate(vocabulary)}
        categorical[:, position] = [
            mapping.get(_normalize_text(value), 0) for value in source[column]
        ]
    return numeric, categorical


def predict_full_history_pl_utilities(
    frame: pd.DataFrame,
    cache: FullHistoryCache,
    models: Iterable[FullHistoryPLNetwork],
) -> np.ndarray:
    numeric, categorical = transform_full_history_features(frame, cache)
    values: list[np.ndarray] = []
    with torch.no_grad():
        numeric_tensor = torch.as_tensor(numeric, dtype=torch.float32)
        categorical_tensor = torch.as_tensor(categorical, dtype=torch.long)
        for model in models:
            utility = (
                model(numeric_tensor, categorical_tensor).numpy().astype(np.float64)
            )
            values.append(utility - float(utility.mean()))
    return np.mean(np.stack(values), axis=0)
