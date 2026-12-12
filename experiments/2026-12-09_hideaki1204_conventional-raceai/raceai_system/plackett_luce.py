from __future__ import annotations

import hashlib
import json
import os
import random
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime
from itertools import permutations
from pathlib import Path
from typing import Iterable, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

from .order_models import _engineer_order_features, _normalize_keys

TRAIN_END = pd.Timestamp("2025-09-14")
VALIDATION_END = pd.Timestamp("2026-02-01")
FIT_END = pd.Timestamp("2026-07-21")
FORMAL_SEEDS = (17, 29, 43)
MODEL_VERSION = "censored_top3_pl_v1"
HYPERPARAMETERS = {
    "hidden_units": [256, 64],
    "dropout": 0.10,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "batch_races": 128,
    "max_epochs": 100,
    "patience": 10,
    "min_delta": 1e-5,
    "gradient_clip": 5.0,
}


@dataclass(frozen=True)
class RaceRecord:
    race_id: str
    indices: np.ndarray
    options: np.ndarray


class PLUtilityNetwork(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(int(input_dim), 256),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(64, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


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
    print(f"[pl] stage={stage} {detail}", flush=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest().upper()


def set_deterministic(seed: int, device: str = "cpu") -> torch.device:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    if device == "gpu" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _center(utilities: torch.Tensor) -> torch.Tensor:
    return utilities - utilities.mean()


def sequence_log_probability(
    utilities: torch.Tensor, order: Sequence[int] | torch.Tensor
) -> torch.Tensor:
    values = _center(utilities)
    remaining = list(range(len(values)))
    result = values.new_zeros(())
    for raw_index in order:
        index = int(raw_index)
        if index not in remaining:
            raise ValueError("order contains an invalid or duplicate horse index")
        denominator_indices = torch.as_tensor(
            remaining, dtype=torch.long, device=values.device
        )
        result = (
            result + values[index] - torch.logsumexp(values[denominator_indices], dim=0)
        )
        remaining.remove(index)
    return result


def censored_top3_log_probability(
    utilities: torch.Tensor, options: Sequence[Sequence[int]] | np.ndarray
) -> torch.Tensor:
    option_array = np.asarray(options, dtype=np.int64)
    if option_array.ndim != 2 or option_array.shape[1] != 3 or len(option_array) == 0:
        raise ValueError("top-3 options must have shape (n, 3)")
    log_values = [
        sequence_log_probability(utilities, option) for option in option_array
    ]
    return torch.logsumexp(torch.stack(log_values), dim=0)


def pl_probabilities(utilities: Sequence[float] | np.ndarray) -> dict[str, np.ndarray]:
    values = np.asarray(utilities, dtype=np.float64)
    if values.ndim != 1 or len(values) < 3 or not np.isfinite(values).all():
        raise ValueError(
            "utilities must be a finite one-dimensional array with at least 3 rows"
        )
    count = len(values)
    indices = np.arange(count)

    def logsumexp(source: np.ndarray, axis: int) -> np.ndarray:
        maximum = np.max(source, axis=axis, keepdims=True)
        result = maximum + np.log(
            np.exp(source - maximum).sum(axis=axis, keepdims=True)
        )
        return np.squeeze(result, axis=axis)

    total_log = float(logsumexp(values, axis=0))
    win = np.exp(values - total_log)

    second_pool = np.broadcast_to(values, (count, count)).copy()
    second_pool[indices, indices] = -np.inf
    second_log_denominator = logsumexp(second_pool, axis=1)
    exacta_log = (
        values[:, None] - total_log + values[None, :] - second_log_denominator[:, None]
    )
    exacta_log[indices, indices] = -np.inf
    exacta = np.exp(exacta_log)

    third_pool = np.broadcast_to(values, (count, count, count)).copy()
    first_grid = indices[:, None, None]
    second_grid = indices[None, :, None]
    third_grid = indices[None, None, :]
    invalid_third = (third_grid == first_grid) | (third_grid == second_grid)
    third_pool[invalid_third] = -np.inf
    third_log_denominator = logsumexp(third_pool, axis=2)
    trifecta_log = (
        exacta_log[:, :, None]
        + values[None, None, :]
        - third_log_denominator[:, :, None]
    )
    invalid_pair = first_grid == second_grid
    trifecta_log[invalid_third | invalid_pair] = -np.inf
    trifecta = np.exp(trifecta_log)
    tolerance = 1e-10
    for name, probability in (("win", win), ("exacta", exacta), ("trifecta", trifecta)):
        if abs(float(probability.sum()) - 1.0) > tolerance:
            raise FloatingPointError(f"{name} probabilities do not sum to one")
    return {"win": win, "exacta": exacta, "trifecta": trifecta}


def pl_rank_cdf(
    utilities: Sequence[float] | np.ndarray, quadrature_points: int = 64
) -> np.ndarray:
    """Return P(rank <= k) for each horse using deterministic exponential-race quadrature."""
    values = np.asarray(utilities, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("utilities must be finite and one-dimensional")
    nodes, weights = np.polynomial.laguerre.laggauss(int(quadrature_points))
    count = len(values)
    result = np.zeros((count, count), dtype=np.float64)
    for horse in range(count):
        others = np.delete(values, horse)
        ratios = np.exp(np.clip(others - values[horse], -60.0, 60.0))
        integrated = np.zeros(count, dtype=np.float64)
        for node, weight in zip(nodes, weights, strict=True):
            before = -np.expm1(-ratios * float(node))
            mass = np.zeros(count, dtype=np.float64)
            mass[0] = 1.0
            size = 0
            for probability in before:
                previous = mass.copy()
                mass[0] = previous[0] * (1.0 - probability)
                for selected in range(1, size + 2):
                    mass[selected] = (
                        previous[selected] * (1.0 - probability)
                        + previous[selected - 1] * probability
                    )
                size += 1
            integrated += float(weight) * np.cumsum(mass)
        result[horse] = np.maximum.accumulate(np.clip(integrated, 0.0, 1.0))
        result[horse, -1] = 1.0
    return result


def top3_options_from_finish(finish_position: Sequence[float]) -> np.ndarray:
    finish = np.asarray(finish_position, dtype=np.float64)
    if finish.ndim != 1 or len(finish) < 3 or not np.isfinite(finish).all():
        return np.empty((0, 3), dtype=np.int64)
    prefixes: list[tuple[int, ...]] = [tuple()]
    for position in sorted(np.unique(finish)):
        remaining = 3 - len(prefixes[0])
        if remaining <= 0:
            break
        tied = np.flatnonzero(finish == position).tolist()
        take = min(remaining, len(tied))
        choices = list(permutations(tied, take))
        prefixes = [prefix + choice for prefix in prefixes for choice in choices]
        if take < len(tied) or len(prefixes[0]) >= 3:
            break
    options = sorted({tuple(prefix[:3]) for prefix in prefixes if len(prefix) >= 3})
    return np.asarray(options, dtype=np.int64)


def _resolve_path(value: str | Path, relative_to: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else relative_to / path


def _select_race_ids_by_period(
    race_dates: pd.DataFrame, max_races: int | None
) -> set[str]:
    source = race_dates.dropna(subset=["race_date"]).copy()
    source["race_date"] = pd.to_datetime(source["race_date"], errors="coerce")
    source = source.dropna(subset=["race_date"]).sort_values(["race_date", "race_id"])
    source = source[source["race_date"] <= FIT_END]
    if not max_races or source["race_id"].nunique() <= int(max_races):
        return set(source["race_id"].astype(str))
    limits = {
        "train": max(3, int(max_races * 0.60)),
        "validation": max(2, int(max_races * 0.20)),
    }
    limits["selection"] = max(2, int(max_races) - sum(limits.values()))
    masks = {
        "train": source["race_date"] <= TRAIN_END,
        "validation": (source["race_date"] > TRAIN_END)
        & (source["race_date"] <= VALIDATION_END),
        "selection": (source["race_date"] > VALIDATION_END)
        & (source["race_date"] <= FIT_END),
    }
    selected: set[str] = set()
    for name, mask in masks.items():
        part = source.loc[mask, "race_id"].drop_duplicates().astype(str).tolist()
        limit = min(limits[name], len(part))
        if limit:
            positions = np.linspace(0, len(part) - 1, num=limit, dtype=int)
            selected.update(part[index] for index in positions)
    return selected


def _database_race_dates(root: Path, race_ids: set[str]) -> pd.DataFrame:
    db_path = root / "data" / "race_database.db"
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        values = pd.read_sql_query("select race_id, race_date from race_info", conn)
    values["race_id"] = values["race_id"].astype(str)
    return values[values["race_id"].isin(race_ids)].drop_duplicates(
        "race_id", keep="last"
    )


def _entry_rows(root: Path, race_ids: set[str]) -> pd.DataFrame:
    if not race_ids:
        return pd.DataFrame(columns=["race_id", "umaban", "entry_status"])
    db_path = root / "data" / "race_database.db"
    rows: list[tuple[str, str, str]] = []
    identifiers = sorted(race_ids)
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        for start in range(0, len(identifiers), 800):
            chunk = identifiers[start : start + 800]
            placeholders = ",".join("?" for _ in chunk)
            rows.extend(
                conn.execute(
                    f"select race_id, umaban, entry_status from race_entries where race_id in ({placeholders})",
                    chunk,
                ).fetchall()
            )
    frame = pd.DataFrame(rows, columns=["race_id", "umaban", "entry_status"])
    return _normalize_keys(frame) if not frame.empty else frame


def _load_source_frame(
    root: Path,
    dataset_path: Path,
    order_manifest_path: Path,
    max_races: int | None,
) -> tuple[pd.DataFrame, list[str], list[str], dict]:
    order_manifest = json.loads(order_manifest_path.read_text(encoding="utf-8"))
    base = order_manifest_path.parent.parent
    oof_path = _resolve_path(order_manifest["oof_path"], base)
    oof = pd.read_csv(oof_path, dtype={"race_id": str, "umaban": str}, low_memory=False)
    oof = _normalize_keys(oof).drop_duplicates(["race_id", "umaban"], keep="last")
    race_ids = set(oof["race_id"].astype(str))
    dates = _database_race_dates(root, race_ids)
    selected_ids = _select_race_ids_by_period(dates, max_races)
    oof = oof[oof["race_id"].isin(selected_ids)].copy()

    header = pd.read_csv(dataset_path, nrows=0).columns.tolist()
    numeric = list(order_manifest.get("numeric_columns") or [])
    categorical = list(order_manifest.get("categorical_columns") or [])
    source_columns = [column for column in numeric + categorical if column in header]
    required = ["race_id", "umaban", "race_date", "finish_position"]
    usecols = list(dict.fromkeys(required + source_columns))
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        dataset_path,
        usecols=usecols,
        dtype={"race_id": str, "umaban": str},
        chunksize=200_000,
        low_memory=False,
    ):
        chunk = _normalize_keys(chunk)
        chosen = chunk[chunk["race_id"].isin(selected_ids)]
        if not chosen.empty:
            chunks.append(chosen)
    if not chunks:
        raise RuntimeError("no feature rows matched the fixed H2 cohort")
    static = pd.concat(chunks, ignore_index=True).drop_duplicates(
        ["race_id", "umaban"], keep="last"
    )
    frame = static.merge(
        oof, on=["race_id", "umaban"], how="inner", suffixes=("", "_oof")
    )
    frame["race_date"] = pd.to_datetime(frame["race_date"], errors="coerce")
    frame["finish_position"] = pd.to_numeric(frame["finish_position"], errors="coerce")
    frame = frame.dropna(subset=["race_date", "finish_position"])
    frame = _engineer_order_features(frame)

    for column in numeric:
        if column not in frame:
            frame[column] = np.nan
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in categorical:
        if column not in frame:
            frame[column] = ""
        frame[column] = frame[column].fillna("").astype(str)

    entries = _entry_rows(root, set(frame["race_id"].astype(str)))
    entry_groups = {
        str(race_id): set(
            part.loc[
                part["entry_status"].fillna("").astype(str).str.strip().eq(""),
                "umaban",
            ].astype(str)
        )
        for race_id, part in entries.groupby("race_id", sort=False)
    }
    eligible: list[str] = []
    excluded: dict[str, int] = {}
    for race_id, race in frame.groupby("race_id", sort=False):
        identifier = str(race_id)
        starters = entry_groups.get(identifier)
        available = set(race["umaban"].astype(str))
        reason = ""
        if not starters:
            reason = "race_entries_missing"
        elif len(starters) < 3:
            reason = "fewer_than_three_starters"
        elif starters != available:
            reason = "starter_feature_result_mismatch"
        elif not np.isfinite(race["finish_position"].to_numpy(dtype=float)).all():
            reason = "non_numeric_finish"
        elif (
            len(top3_options_from_finish(race["finish_position"].to_numpy(dtype=float)))
            == 0
        ):
            reason = "top3_unavailable"
        if reason:
            excluded[reason] = excluded.get(reason, 0) + 1
        else:
            eligible.append(identifier)
    frame = frame[frame["race_id"].astype(str).isin(set(eligible))].copy()
    frame = frame.sort_values(["race_date", "race_id", "umaban"]).reset_index(drop=True)
    split = {
        "train": int(frame.loc[frame["race_date"] <= TRAIN_END, "race_id"].nunique()),
        "validation": int(
            frame.loc[
                (frame["race_date"] > TRAIN_END)
                & (frame["race_date"] <= VALIDATION_END),
                "race_id",
            ].nunique()
        ),
        "selection_forbidden": int(
            frame.loc[
                (frame["race_date"] > VALIDATION_END) & (frame["race_date"] <= FIT_END),
                "race_id",
            ].nunique()
        ),
    }
    audit = {
        "candidate_races": int(len(selected_ids)),
        "eligible_races": int(frame["race_id"].nunique()),
        "eligible_rows": int(len(frame)),
        "excluded": excluded,
        "split": split,
        "oof_path": str(oof_path),
        "order_manifest_sha256": _sha256(order_manifest_path),
    }
    return frame, numeric, categorical, audit


def _preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="median", keep_empty_features=True),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="constant",
                                fill_value="missing",
                                keep_empty_features=True,
                            ),
                        ),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                                dtype=np.float32,
                            ),
                        ),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def _records(frame: pd.DataFrame, mask: np.ndarray) -> list[RaceRecord]:
    records: list[RaceRecord] = []
    selected_positions = np.flatnonzero(mask)
    selected = frame.iloc[selected_positions]
    for race_id, indices in selected.groupby("race_id", sort=False).indices.items():
        global_indices = selected_positions[np.asarray(indices, dtype=int)]
        race = frame.iloc[global_indices]
        options = top3_options_from_finish(
            race["finish_position"].to_numpy(dtype=float)
        )
        records.append(RaceRecord(str(race_id), global_indices, options))
    return records


def _race_batch_loss(
    model: PLUtilityNetwork,
    matrix: np.ndarray,
    records: Sequence[RaceRecord],
    device: torch.device,
) -> torch.Tensor:
    lengths = [len(record.indices) for record in records]
    maximum = max(lengths)
    padded = np.zeros((len(records), maximum, matrix.shape[1]), dtype=np.float32)
    for row, record in enumerate(records):
        padded[row, : len(record.indices)] = matrix[record.indices]
    features = torch.as_tensor(padded, dtype=torch.float32, device=device)
    utilities = model(features)
    losses: list[torch.Tensor] = []
    for row, (record, length) in enumerate(zip(records, lengths, strict=True)):
        current = utilities[row, :length]
        losses.append(-censored_top3_log_probability(current, record.options))
    return torch.stack(losses).mean()


def _epoch_loss(
    model: PLUtilityNetwork,
    matrix: np.ndarray,
    records: Sequence[RaceRecord],
    device: torch.device,
    batch_races: int,
) -> float:
    model.eval()
    values: list[float] = []
    with torch.no_grad():
        for start in range(0, len(records), batch_races):
            batch = records[start : start + batch_races]
            values.append(float(_race_batch_loss(model, matrix, batch, device).cpu()))
    return float(np.mean(values)) if values else float("nan")


def _fit_with_validation(
    matrix: np.ndarray,
    train_records: list[RaceRecord],
    validation_records: list[RaceRecord],
    seed: int,
    requested_device: str,
    output_dir: Path,
    max_epochs: int,
    patience: int,
) -> tuple[dict[str, torch.Tensor], int, list[dict], str]:
    device = set_deterministic(seed, requested_device)
    model = PLUtilityNetwork(matrix.shape[1]).to(device)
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
    batch_races = int(HYPERPARAMETERS["batch_races"])
    for epoch in range(1, int(max_epochs) + 1):
        model.train()
        order = rng.permutation(len(train_records))
        training_losses: list[float] = []
        for start in range(0, len(order), batch_races):
            batch = [
                train_records[index] for index in order[start : start + batch_races]
            ]
            optimizer.zero_grad(set_to_none=True)
            loss = _race_batch_loss(model, matrix, batch, device)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite PL training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(HYPERPARAMETERS["gradient_clip"])
            )
            optimizer.step()
            training_losses.append(float(loss.detach().cpu()))
        validation_loss = _epoch_loss(
            model, matrix, validation_records, device, batch_races
        )
        row = {
            "epoch": epoch,
            "train_nll": float(np.mean(training_losses)),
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
            if stale >= int(patience):
                break
    if best_state is None:
        raise RuntimeError("PL training produced no checkpoint")
    return best_state, best_epoch, history, device.type


def _fit_fixed_epochs(
    matrix: np.ndarray,
    records: list[RaceRecord],
    seed: int,
    requested_device: str,
    epochs: int,
    output_dir: Path,
) -> tuple[PLUtilityNetwork, str]:
    device = set_deterministic(seed, requested_device)
    model = PLUtilityNetwork(matrix.shape[1]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(HYPERPARAMETERS["learning_rate"]),
        weight_decay=float(HYPERPARAMETERS["weight_decay"]),
    )
    rng = np.random.default_rng(seed)
    batch_races = int(HYPERPARAMETERS["batch_races"])
    for epoch in range(1, int(epochs) + 1):
        model.train()
        order = rng.permutation(len(records))
        losses: list[float] = []
        for start in range(0, len(order), batch_races):
            batch = [records[index] for index in order[start : start + batch_races]]
            optimizer.zero_grad(set_to_none=True)
            loss = _race_batch_loss(model, matrix, batch, device)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite PL final-fit loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(HYPERPARAMETERS["gradient_clip"])
            )
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        _status(
            output_dir,
            "final_fit",
            f"seed={seed} epoch={epoch}/{epochs} nll={np.mean(losses):.6f}",
            seed=seed,
            epoch=epoch,
            max_epochs=epochs,
        )
    return model.cpu(), device.type


def _utilities_for_records(
    model: PLUtilityNetwork, matrix: np.ndarray, records: Sequence[RaceRecord]
) -> dict[str, np.ndarray]:
    model.eval()
    output: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for record in records:
            features = torch.as_tensor(matrix[record.indices], dtype=torch.float32)
            values = model(features).numpy().astype(np.float64)
            output[record.race_id] = values - float(values.mean())
    return output


def run_plackett_luce_experiment(
    root: str | Path,
    dataset: str | Path,
    order_manifest: str | Path,
    output_dir: str | Path,
    device: str = "gpu",
    preflight: bool = False,
    max_races: int | None = None,
) -> Path:
    root_path = Path(root).resolve()
    dataset_path = Path(dataset).resolve()
    manifest_path = Path(order_manifest).resolve()
    output = Path(output_dir)
    if not output.is_absolute():
        output = root_path / output
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    _status(output, "load", f"preflight={preflight} max_races={max_races}")
    frame, numeric, categorical, audit = _load_source_frame(
        root_path,
        dataset_path,
        manifest_path,
        max_races if max_races is not None else (100 if preflight else None),
    )
    if audit["split"]["train"] < 3 or audit["split"]["validation"] < 2:
        raise RuntimeError(f"H2 cohort is insufficient: {audit['split']}")
    _write_json(output / "eligibility_audit.json", audit)
    input_snapshot: dict | None = None
    if not preflight:
        _status(output, "input_snapshot", "hashing inputs before model fitting")
        cohort_path = output / "eligible_cohort.csv"
        frame[["race_id", "umaban", "race_date", "finish_position"]].to_csv(
            cohort_path,
            index=False,
            encoding="utf-8",
            date_format="%Y-%m-%d",
        )
        oof_path = Path(str(audit["oof_path"]))
        input_snapshot = {
            "created_at": _now(),
            "dataset": str(dataset_path),
            "dataset_sha256": _sha256(dataset_path),
            "oof": str(oof_path),
            "oof_sha256": _sha256(oof_path),
            "order_manifest": str(manifest_path),
            "order_manifest_sha256": _sha256(manifest_path),
            "eligible_cohort": str(cohort_path),
            "eligible_cohort_sha256": _sha256(cohort_path),
            "rows": int(len(frame)),
            "races": int(frame["race_id"].nunique()),
            "date_min": str(frame["race_date"].min().date()),
            "date_max": str(frame["race_date"].max().date()),
            "split": audit["split"],
            "feature_columns": numeric + categorical,
            "race_id_sha256": hashlib.sha256(
                "\n".join(sorted(frame["race_id"].astype(str).unique())).encode("utf-8")
            )
            .hexdigest()
            .upper(),
        }
        _write_json(output / "input_snapshot.json", input_snapshot)
    feature_frame = frame[numeric + categorical]
    train_mask = (frame["race_date"] <= TRAIN_END).to_numpy()
    validation_mask = (
        (frame["race_date"] > TRAIN_END) & (frame["race_date"] <= VALIDATION_END)
    ).to_numpy()
    fit_mask = (frame["race_date"] <= FIT_END).to_numpy()

    development_preprocessor = _preprocessor(numeric, categorical)
    development_preprocessor.fit(feature_frame.loc[train_mask])
    development_matrix = np.asarray(
        development_preprocessor.transform(
            feature_frame.loc[train_mask | validation_mask]
        ),
        dtype=np.float32,
    )
    development_frame = frame.loc[train_mask | validation_mask].reset_index(drop=True)
    development_train_mask = (development_frame["race_date"] <= TRAIN_END).to_numpy()
    development_validation_mask = ~development_train_mask
    train_records = _records(development_frame, development_train_mask)
    validation_records = _records(development_frame, development_validation_mask)

    seeds = (17,) if preflight else FORMAL_SEEDS
    max_epochs = 2 if preflight else int(HYPERPARAMETERS["max_epochs"])
    patience = max_epochs if preflight else int(HYPERPARAMETERS["patience"])
    best_epochs: dict[str, int] = {}
    histories: dict[str, list[dict]] = {}
    development_devices: dict[str, str] = {}
    validation_states: dict[int, dict[str, torch.Tensor]] = {}
    for seed in seeds:
        state, best_epoch, history, used_device = _fit_with_validation(
            development_matrix,
            train_records,
            validation_records,
            seed,
            device,
            output,
            max_epochs,
            patience,
        )
        validation_states[seed] = state
        best_epochs[str(seed)] = int(best_epoch)
        histories[str(seed)] = history
        development_devices[str(seed)] = used_device

    first_model = PLUtilityNetwork(development_matrix.shape[1])
    first_model.load_state_dict(validation_states[seeds[0]])
    first_utilities = _utilities_for_records(
        first_model, development_matrix, validation_records[:1]
    )
    if not first_utilities:
        raise RuntimeError("preflight could not produce validation utilities")
    first_values = next(iter(first_utilities.values()))
    probability = pl_probabilities(first_values)
    rank_cdf = pl_rank_cdf(first_values)
    numerical = {
        "win_sum": float(probability["win"].sum()),
        "exacta_sum": float(probability["exacta"].sum()),
        "trifecta_sum": float(probability["trifecta"].sum()),
        "rank_cdf_min": float(rank_cdf.min()),
        "rank_cdf_max": float(rank_cdf.max()),
    }

    if preflight:
        result = {
            "version": MODEL_VERSION,
            "status": "preflight_passed",
            "created_at": _now(),
            "elapsed_seconds": time.perf_counter() - started,
            "device_requested": device,
            "devices": development_devices,
            "audit": audit,
            "input_dimension": int(development_matrix.shape[1]),
            "best_epochs": best_epochs,
            "history": histories,
            "numerical_checks": numerical,
            "performance_evaluated": False,
        }
        path = output / "preflight.json"
        _write_json(path, result)
        _status(output, "preflight_completed", str(path))
        return path

    _status(output, "final_preprocess", f"rows={int(fit_mask.sum())}")
    final_preprocessor = _preprocessor(numeric, categorical)
    final_matrix = np.asarray(
        final_preprocessor.fit_transform(feature_frame.loc[fit_mask]), dtype=np.float32
    )
    final_frame = frame.loc[fit_mask].reset_index(drop=True)
    final_records = _records(final_frame, np.ones(len(final_frame), dtype=bool))
    preprocessor_path = output / "preprocessor.joblib"
    joblib.dump(final_preprocessor, preprocessor_path)
    model_paths: dict[str, str] = {}
    final_devices: dict[str, str] = {}
    for seed in FORMAL_SEEDS:
        model, used_device = _fit_fixed_epochs(
            final_matrix,
            final_records,
            seed,
            device,
            best_epochs[str(seed)],
            output,
        )
        model_path = output / f"pl_model_seed_{seed}.pt"
        torch.save(
            {
                "version": MODEL_VERSION,
                "input_dim": int(final_matrix.shape[1]),
                "seed": seed,
                "state_dict": model.state_dict(),
            },
            model_path,
        )
        model_paths[str(seed)] = str(model_path)
        final_devices[str(seed)] = used_device

    _status(output, "hash", "hashing fixed inputs and artifacts")
    if input_snapshot is None:
        raise RuntimeError("formal H2 run is missing its pre-fit input snapshot")
    snapshot = {
        "created_at": _now(),
        "input_snapshot": str(output / "input_snapshot.json"),
        "input_snapshot_sha256": _sha256(output / "input_snapshot.json"),
        "dataset": input_snapshot["dataset"],
        "dataset_sha256": input_snapshot["dataset_sha256"],
        "oof": input_snapshot["oof"],
        "oof_sha256": input_snapshot["oof_sha256"],
        "order_manifest": input_snapshot["order_manifest"],
        "order_manifest_sha256": input_snapshot["order_manifest_sha256"],
        "preprocessor_sha256": _sha256(preprocessor_path),
        "model_sha256": {
            seed: _sha256(Path(path)) for seed, path in model_paths.items()
        },
        "rows": input_snapshot["rows"],
        "races": input_snapshot["races"],
        "race_id_sha256": input_snapshot["race_id_sha256"],
        "feature_columns": input_snapshot["feature_columns"],
    }
    snapshot_path = output / "training_snapshot.json"
    _write_json(snapshot_path, snapshot)
    manifest = {
        "version": MODEL_VERSION,
        "status": "trained_not_activated",
        "created_at": _now(),
        "preregistration": "reports/research_vnext/h2_pl_order_model_preregistration_20260722.md",
        "dataset_cutoff": str(FIT_END.date()),
        "device_requested": device,
        "development_devices": development_devices,
        "final_devices": final_devices,
        "seeds": list(FORMAL_SEEDS),
        "best_epochs": best_epochs,
        "hyperparameters": HYPERPARAMETERS,
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "input_dimension": int(final_matrix.shape[1]),
        "preprocessor_path": str(preprocessor_path),
        "model_paths": model_paths,
        "training_snapshot": str(snapshot_path),
        "eligibility_audit": audit,
        "numerical_checks": numerical,
        "elapsed_seconds": time.perf_counter() - started,
        "production_connected": False,
        "forward_activated": False,
    }
    manifest_out = output / "pl_manifest.json"
    _write_json(manifest_out, manifest)
    _write_json(output / "development_history.json", histories)
    _status(output, "trained_not_activated", str(manifest_out))
    return manifest_out


def load_pl_models(
    manifest_path: str | Path,
) -> tuple[dict, object, list[PLUtilityNetwork]]:
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    preprocessor = joblib.load(manifest["preprocessor_path"])
    models: list[PLUtilityNetwork] = []
    for seed in manifest["seeds"]:
        payload = torch.load(manifest["model_paths"][str(seed)], map_location="cpu")
        model = PLUtilityNetwork(int(payload["input_dim"]))
        model.load_state_dict(payload["state_dict"])
        model.eval()
        models.append(model)
    return manifest, preprocessor, models


def predict_pl_utilities(
    feature_frame: pd.DataFrame,
    manifest: dict,
    preprocessor: object,
    models: Iterable[PLUtilityNetwork],
) -> np.ndarray:
    columns = list(manifest["numeric_columns"]) + list(manifest["categorical_columns"])
    source = feature_frame.copy()
    for column in manifest["numeric_columns"]:
        if column not in source:
            source[column] = np.nan
    for column in manifest["categorical_columns"]:
        if column not in source:
            source[column] = ""
    matrix = np.asarray(preprocessor.transform(source[columns]), dtype=np.float32)
    values: list[np.ndarray] = []
    with torch.no_grad():
        features = torch.as_tensor(matrix, dtype=torch.float32)
        for model in models:
            utility = model(features).numpy().astype(np.float64)
            values.append(utility - float(utility.mean()))
    return np.mean(np.stack(values), axis=0)
