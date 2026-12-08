from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn

from .artifact_lock import workspace_job_lock
from .full_history_pl import (
    HYPERPARAMETERS,
    FullHistoryCache,
    _fit_fixed,
    _fit_validation,
    _now,
    _sha256,
    _status,
    _write_json,
    transform_full_history_features,
)
from .plackett_luce import (
    FIT_END,
    FORMAL_SEEDS,
    TRAIN_END,
    VALIDATION_END,
    pl_probabilities,
)

MODEL_VERSION = "censored_top3_pl_deepsets_context_v1"
PREREGISTRATION = (
    "reports/research_vnext/h2b_race_context_pl_preregistration_20260722.md"
)


class DeepSetsContextPLNetwork(nn.Module):
    """Permutation-equivariant PL utility model with pooled race context."""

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
        self.element_encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.10),
        )
        # Created before the new gate so a fixed seed initializes the horse-only
        # path identically to FullHistoryPLNetwork.
        self.utility_head = nn.Linear(64, 1)
        self.context_gate = nn.Linear(64, 64)
        nn.init.zeros_(self.context_gate.weight)
        nn.init.zeros_(self.context_gate.bias)

    def _encode(self, numeric: torch.Tensor, categorical: torch.Tensor) -> torch.Tensor:
        parts = [numeric]
        for index, embedding in enumerate(self.embeddings):
            parts.append(embedding(categorical[..., index]))
        return self.element_encoder(torch.cat(parts, dim=-1))

    def forward_race(
        self,
        numeric: torch.Tensor,
        categorical: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        encoded = self._encode(numeric, categorical)
        mask = valid.unsqueeze(-1).to(encoded.dtype)
        context = (encoded * mask).sum(dim=-2, keepdim=True) / mask.sum(
            dim=-2, keepdim=True
        ).clamp_min(1.0)
        modulation = 1.0 + torch.tanh(self.context_gate(context))
        utilities = self.utility_head(encoded * modulation).squeeze(-1)
        return utilities.masked_fill(~valid, 0.0)

    def forward(self, numeric: torch.Tensor, categorical: torch.Tensor) -> torch.Tensor:
        valid = torch.ones(numeric.shape[:-1], dtype=torch.bool, device=numeric.device)
        return self.forward_race(numeric, categorical, valid)


def _new_model(cache: FullHistoryCache) -> DeepSetsContextPLNetwork:
    vocabularies = cache.manifest["statistics"]["categorical_vocabularies"]
    category_sizes = [
        len(vocabularies[column]) for column in cache.manifest["categorical_columns"]
    ]
    return DeepSetsContextPLNetwork(cache.numeric.shape[1], category_sizes)


def _split_indices(
    cache: FullHistoryCache,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    epoch = pd.Timestamp("1970-01-01")
    train_end = int((TRAIN_END.normalize() - epoch).days)
    validation_end = int((VALIDATION_END.normalize() - epoch).days)
    fit_end = int((FIT_END.normalize() - epoch).days)
    train = np.flatnonzero(cache.dates <= train_end)
    validation = np.flatnonzero(
        (cache.dates > train_end) & (cache.dates <= validation_end)
    )
    fit = np.flatnonzero(cache.dates <= fit_end)
    if len(train) < 3 or len(validation) < 2:
        raise RuntimeError(
            f"insufficient race-context cohort: train={len(train)} validation={len(validation)}"
        )
    return train, validation, fit


def _baseline_audit(
    baseline_manifest: str | Path | None,
    cache_manifest: Path,
    preflight: bool,
) -> dict:
    if baseline_manifest is None:
        if preflight:
            return {"required": False}
        raise ValueError("formal race-context training requires --baseline-manifest")
    path = Path(baseline_manifest).resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    baseline_cache = Path(payload["cache_manifest"]).resolve()
    if baseline_cache != cache_manifest:
        raise ValueError("candidate and baseline must use the identical cache manifest")
    return {
        "required": True,
        "path": str(path),
        "sha256": _sha256(path),
        "status": payload.get("status"),
        "cache_manifest": str(baseline_cache),
    }


def _run_race_context_pl_experiment(
    cache_manifest: str | Path,
    output_dir: str | Path,
    baseline_manifest: str | Path | None = None,
    device: str = "gpu",
    preflight: bool = False,
) -> Path:
    cache_path = Path(cache_manifest).resolve()
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if device == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("GPU was requested but torch.cuda is unavailable")
    baseline = _baseline_audit(baseline_manifest, cache_path, preflight)
    cache = FullHistoryCache.load(cache_path)
    train_indices, validation_indices, fit_indices = _split_indices(cache)
    seeds = (17,) if preflight else FORMAL_SEEDS
    max_epochs = 2 if preflight else int(HYPERPARAMETERS["max_epochs"])
    patience = max_epochs if preflight else int(HYPERPARAMETERS["patience"])
    _status(output, "start", f"preflight={preflight} device={device}")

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
            model_factory=_new_model,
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
        utility = probe_model(
            torch.as_tensor(
                np.array(cache.numeric[start:end], copy=True), dtype=torch.float32
            ),
            torch.as_tensor(
                np.array(cache.categorical[start:end], copy=True), dtype=torch.long
            ),
        ).numpy()
    probability = pl_probabilities(utility - float(utility.mean()))
    checks = {
        "cuda_available": torch.cuda.is_available(),
        "requested_device": device,
        "used_devices": devices,
        "win_sum": float(probability["win"].sum()),
        "exacta_sum": float(probability["exacta"].sum()),
        "trifecta_sum": float(probability["trifecta"].sum()),
    }
    common = {
        "version": MODEL_VERSION,
        "created_at": _now(),
        "architecture_change": "masked_mean_race_context_feature_gate_only",
        "preregistration": PREREGISTRATION,
        "cache_manifest": str(cache_path),
        "cache_manifest_sha256": _sha256(cache_path),
        "baseline": baseline,
        "dataset_cutoff": str(FIT_END.date()),
        "best_epochs": best_epochs,
        "history": histories,
        "numerical_checks": checks,
        "elapsed_seconds": time.perf_counter() - started,
        "production_connected": False,
        "forward_activated": False,
    }
    if preflight:
        path = output / "preflight.json"
        _write_json(path, {**common, "status": "preflight_passed"})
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
            model_factory=_new_model,
        )
        path = output / f"race_context_pl_seed_{seed}.pt"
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
        **common,
        "status": "trained_not_activated",
        "development_devices": devices,
        "final_devices": final_devices,
        "seeds": list(FORMAL_SEEDS),
        "hyperparameters": HYPERPARAMETERS,
        "model_paths": model_paths,
    }
    manifest_path = output / "race_context_pl_manifest.json"
    _write_json(manifest_path, manifest)
    _write_json(output / "development_history.json", histories)
    _status(output, "trained_not_activated", str(manifest_path))
    return manifest_path


def run_race_context_pl_experiment(
    cache_manifest: str | Path,
    output_dir: str | Path,
    baseline_manifest: str | Path | None = None,
    device: str = "gpu",
    preflight: bool = False,
) -> Path:
    cache_path = Path(cache_manifest).resolve()
    root = cache_path
    for parent in (cache_path.parent, *cache_path.parents):
        if (parent / "data" / "race_database.db").exists():
            root = parent
            break
    with workspace_job_lock(root, "heavy_model_pipeline", timeout_seconds=1.0):
        return _run_race_context_pl_experiment(
            cache_manifest,
            output_dir,
            baseline_manifest=baseline_manifest,
            device=device,
            preflight=preflight,
        )


def load_race_context_pl_models(
    manifest_path: str | Path,
) -> tuple[dict, FullHistoryCache, list[DeepSetsContextPLNetwork]]:
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    cache = FullHistoryCache.load(manifest["cache_manifest"])
    models: list[DeepSetsContextPLNetwork] = []
    for seed in manifest["seeds"]:
        payload = torch.load(manifest["model_paths"][str(seed)], map_location="cpu")
        model = DeepSetsContextPLNetwork(
            payload["numeric_count"], payload["category_sizes"]
        )
        model.load_state_dict(payload["state_dict"])
        model.eval()
        models.append(model)
    return manifest, cache, models


def predict_race_context_pl_utilities(
    frame: pd.DataFrame,
    cache: FullHistoryCache,
    models: Iterable[DeepSetsContextPLNetwork],
) -> np.ndarray:
    numeric, categorical = transform_full_history_features(frame, cache)
    numeric_tensor = torch.as_tensor(numeric, dtype=torch.float32)
    categorical_tensor = torch.as_tensor(categorical, dtype=torch.long)
    values: list[np.ndarray] = []
    with torch.no_grad():
        for model in models:
            utility = (
                model(numeric_tensor, categorical_tensor).numpy().astype(np.float64)
            )
            values.append(utility - float(utility.mean()))
    return np.mean(np.stack(values), axis=0)
