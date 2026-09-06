"""Production one-shot evaluation runtime for frozen E1-v2 validation v15."""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import subprocess
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, cast
from uuid import uuid4

import numpy as np
import pandas as pd
from jsonschema import Draft202012Validator, FormatChecker

from ad_diag import e1_v2_candidate_v4 as candidate_v4
from ad_diag import e1_v2_candidate_v5 as candidate_v5
from ad_diag import e1_v2_validation_determinism_v10_1 as deterministic
from ad_diag import e1_v2_validation_science_v10 as science
from ad_diag import e1_v2_validation_v12_runtime as population_v12
from ad_diag.util import load_json, sha

FAMILIES = ("D0", "D1", "D2", "D3", "D4", "D5")
CAUSES = tuple(science.CANONICAL_LABELS)
CAMPAIGNS = 120
INTERVALS_PER_CAMPAIGN = 28 * 96
ROWS = CAMPAIGNS * INTERVALS_PER_CAMPAIGN
BURN_IN = 672
FAULT_INTERVALS = 96
REQUIRED_GPU = "NVIDIA GeForce RTX 4090 Laptop GPU"
REQUIRED_CUDA = "12.8"
REQUIRED_NCCL = "2.26.2"
REQUIRED_LIGHTGBM_VERSION = "4.7.0"
REQUIRED_LIGHTGBM_LIBRARY_SHA256 = (
    "301c2199de0bc2d5e40dfd45bcdeb0241ff3a7c32a26dccc8835d368b4e42cb9"
)
FEATURE_SCHEMA_SHA256 = "7315f55af1d8d4cd8bd0af4836565c54e01f53a2d7442a1f8ab26813b1d3d6c4"
VALIDATION_MANIFEST_SHA256 = "7cf355c278b05c74a5e2223e3900e8c6d041275cc0e132f8f709e5d49a44f89f"
POPULATION_SHA256 = "a62b5216b590272874ce4ab65c1f6f56561e9686cb85485051271d47394c5537"
INVENTORY_SHA256 = "4f6b7bfa201527e78fb8fa33a385b8b6eca7878a036dd812e8b6d285139a2b10"
V9_LOCK_SHA256 = "5e02396ed44760212a474807626bc3acb01eb2fe58e2d9f101519da77a0c350a"
V9_MARKER_SHA256 = "f77d486941f93a57f5427705527043ab084d2183d8880497c8c6d4d48b73bdd6"


class Predictor(Protocol):
    def predict(self, data: object) -> object: ...


@dataclass(frozen=True)
class EvaluationRoots:
    repository: Path
    population: Path
    population_manifest: Path
    candidate_lock: Path
    candidate_marker: Path
    ledger: Path
    result: Path


@dataclass(frozen=True)
class IncidentOutcome:
    cause: str
    severity: float
    detected: bool
    detected_delay: int | None
    censored_delay: int
    false_alarms: int
    clean_exposure_intervals: int


def production_roots(repository: Path) -> EvaluationRoots:
    return EvaluationRoots(
        repository=repository,
        population=repository / "data/prepared/e1_v2_validation",
        population_manifest=repository / "data/prepared/e1_v2_validation_manifest.json",
        candidate_lock=repository / "artifacts/cache/e1_v2_v9/candidate_lock.json",
        candidate_marker=repository / "artifacts/cache/e1_v2_v9/candidate_run.json",
        ledger=repository / "artifacts/cache/e1_v2/one_shot_ledger.json",
        result=repository / "artifacts/experiments/E1_v2/result.json",
    )


def canonical_json(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def canonical_hash(value: object) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be an object")
    return value


def _sequence(value: object, label: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{label} must be an array")
    return value


def _schema(path: Path) -> Draft202012Validator:
    payload = load_json(path)
    if not isinstance(payload, Mapping):
        raise TypeError("schema must be an object")
    Draft202012Validator.check_schema(payload)
    return Draft202012Validator(payload, format_checker=FormatChecker())


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_exclusive_json(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(canonical_json(value) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        if path.exists():
            path.unlink()
        raise
    _fsync_directory(path.parent)


def _atomic_new_json(path: Path, value: Mapping[str, object], schema: Path) -> str:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite {path.name}")
    _schema(schema).validate(dict(value))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        _write_exclusive_json(temporary, value)
        reread = population_v12.strict_json_line(temporary.read_bytes())
        _schema(schema).validate(reread)
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()
    return sha(path)


def _terminal_path(ledger: Path, state: str) -> Path:
    return ledger.with_name(f"{ledger.name}.{state.lower()}.json")


def claim_one_shot(
    roots: EvaluationRoots,
    payload: Mapping[str, object],
    ledger_schema: Path,
) -> None:
    """Publish the immutable authorization claim with create-if-absent semantics."""
    paths = [
        roots.ledger,
        *(
            _terminal_path(roots.ledger, state)
            for state in ("accessed", "complete", "failed", "interrupted")
        ),
    ]
    if any(path.exists() or path.is_symlink() for path in paths):
        raise PermissionError("one-shot evaluation was already claimed")
    _schema(ledger_schema).validate(dict(payload))
    temporary = roots.ledger.with_name(f".{roots.ledger.name}.{uuid4().hex}.tmp")
    _write_exclusive_json(temporary, payload)
    try:
        os.link(temporary, roots.ledger)
    except FileExistsError as error:
        raise PermissionError("one-shot evaluation was concurrently claimed") from error
    finally:
        if temporary.exists():
            temporary.unlink()
    _fsync_directory(roots.ledger.parent)


def publish_ledger_state(
    roots: EvaluationRoots,
    claim: Mapping[str, object],
    state: str,
    *,
    accessed: bool,
    ledger_schema: Path,
    failure: BaseException | None = None,
    result_sha256: str | None = None,
) -> Mapping[str, object]:
    updated = dict(claim)
    updated["state"] = state
    updated["validation_accessed"] = accessed
    updated["validation_access_count"] = int(accessed)
    if failure is not None:
        updated["failure"] = {"type": type(failure).__name__, "message": str(failure)}
    if result_sha256 is not None:
        updated["result_sha256"] = result_sha256
    path = _terminal_path(roots.ledger, state.lower().replace("_claimed", "ed"))
    _atomic_new_json(path, updated, ledger_schema)
    return updated


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    return value


def _median(values: Sequence[float]) -> float | None:
    return float(np.median(np.asarray(values, dtype=float))) if values else None


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(np.asarray(values, dtype=float))) if values else None


def _recall(rows: Sequence[IncidentOutcome]) -> float | None:
    if not rows:
        return None
    return sum(row.detected for row in rows) / len(rows)


def _metric_core(rows: Sequence[IncidentOutcome]) -> dict[str, object]:
    detected_delays = [float(row.detected_delay) for row in rows if row.detected_delay is not None]
    censored = [float(row.censored_delay) for row in rows]
    grouped_causes = {cause: [row for row in rows if row.cause == cause] for cause in CAUSES}
    severities = sorted({row.severity for row in rows})
    cause_recall = {cause: _recall(grouped_causes[cause]) for cause in CAUSES}
    severity_recall = {
        format(severity, ".12g"): _recall([row for row in rows if row.severity == severity])
        for severity in severities
    }
    estimable_causes = [float(value) for value in cause_recall.values() if value is not None]
    false_alarms = sum(row.false_alarms for row in rows)
    clean_intervals = sum(row.clean_exposure_intervals for row in rows)
    return {
        "incident_count": len(rows),
        "detected_count": sum(row.detected for row in rows),
        "micro_incident_recall": _recall(rows),
        "macro_nine_cause_recall": float(np.mean(estimable_causes)) if estimable_causes else None,
        "cause_specific_recall": cause_recall,
        "severity_specific_recall": severity_recall,
        "false_alarm_count": false_alarms,
        "clean_exposure_intervals": clean_intervals,
        "clean_campaign_days": clean_intervals / 96.0,
        "false_alarms_per_clean_campaign_day": false_alarms / (clean_intervals / 96.0)
        if clean_intervals
        else None,
        "detected_delay_count": len(detected_delays),
        "median_detected_delay_intervals": _median(detected_delays),
        "mean_detected_delay_intervals": _mean(detected_delays),
        "median_censored_delay_intervals": _median(censored),
        "mean_censored_delay_intervals": _mean(censored),
    }


def _interval(values: Sequence[float]) -> list[float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=float)
    return [
        float(np.quantile(array, 0.025, method="linear")),
        float(np.quantile(array, 0.975, method="linear")),
    ]


def bootstrap_metrics(rows: Sequence[IncidentOutcome]) -> dict[str, object]:
    if len(rows) != CAMPAIGNS:
        raise ValueError("bootstrap requires exactly 120 campaign outcomes")
    values: dict[str, list[float]] = defaultdict(list)
    cause_values: dict[str, list[float]] = {cause: [] for cause in CAUSES}
    severity_keys = tuple(format(value, ".12g") for value in sorted({row.severity for row in rows}))
    severity_values: dict[str, list[float]] = {key: [] for key in severity_keys}
    keys = (
        "micro_incident_recall",
        "macro_nine_cause_recall",
        "false_alarms_per_clean_campaign_day",
        "median_detected_delay_intervals",
        "mean_detected_delay_intervals",
        "median_censored_delay_intervals",
        "mean_censored_delay_intervals",
    )
    for replicate in range(2000):
        indices = deterministic.bootstrap_indices(replicate)
        sampled = [rows[int(index)] for index in indices]
        metric = _metric_core(sampled)
        for key in keys:
            value = metric[key]
            if value is not None:
                values[key].append(_number(value, key))
        for cause, value in cast(Mapping[str, object], metric["cause_specific_recall"]).items():
            if value is not None:
                cause_values[cause].append(_number(value, f"cause recall {cause}"))
        for severity, value in cast(
            Mapping[str, object], metric["severity_specific_recall"]
        ).items():
            if value is not None:
                severity_values[severity].append(_number(value, f"severity recall {severity}"))
    result: dict[str, object] = {key: _interval(values[key]) for key in keys}
    result["cause_specific_recall"] = {cause: _interval(cause_values[cause]) for cause in CAUSES}
    result["severity_specific_recall"] = {
        severity: _interval(severity_values[severity]) for severity in severity_keys
    }
    return result


def aggregate_metrics(
    rows: Sequence[IncidentOutcome], *, bootstrap: bool = True
) -> dict[str, object]:
    metric = _metric_core(rows)
    metric["bootstrap_95pct"] = (
        bootstrap_metrics(rows)
        if bootstrap
        else {
            "micro_incident_recall": None,
            "macro_nine_cause_recall": None,
            "cause_specific_recall": {cause: None for cause in CAUSES},
            "severity_specific_recall": {
                format(value, ".12g"): None for value in sorted({row.severity for row in rows})
            },
            "false_alarms_per_clean_campaign_day": None,
            "median_detected_delay_intervals": None,
            "mean_detected_delay_intervals": None,
            "median_censored_delay_intervals": None,
            "mean_censored_delay_intervals": None,
        }
    )
    return metric


def acceptance_gates(metric: Mapping[str, object]) -> dict[str, bool]:
    recall = _number(metric["micro_incident_recall"], "micro recall")
    false_alarms = _number(
        metric["false_alarms_per_clean_campaign_day"], "false alarms per clean day"
    )
    detected_delay = metric["median_detected_delay_intervals"]
    delay_for_gate = 96.0 if detected_delay is None else _number(detected_delay, "median delay")
    result = {
        "event_recall": recall >= 0.90,
        "false_alarms_per_campaign_day": false_alarms <= 0.25,
        "median_detection_delay_intervals": delay_for_gate <= 96.0,
    }
    result["all_pass"] = all(result.values())
    return result


def _candidate_flags(
    family: str,
    parameters: Mapping[str, object],
    actual: np.ndarray,
    seasonal: np.ndarray,
    quantiles: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    from ad_diag.detectors import (
        cusum_flags,
        ewma_flags,
        pelt_change_flags,
        persistent_flags,
        seasonal_residual_flags,
        two_sided_interval_violation,
    )

    if family == "D0":
        return persistent_flags(
            seasonal_residual_flags(
                actual,
                seasonal,
                _number(parameters["ratio"], "ratio"),
                _integer(parameters["window"], "window"),
            ),
            _integer(parameters["consecutive"], "consecutive"),
        )
    if family == "D1":
        window = _integer(parameters["window"], "window")
        series = pd.Series(actual)
        median = series.rolling(window, min_periods=window // 4).median().shift(1)
        mad = (
            series.rolling(window, min_periods=window // 4)
            .apply(lambda values: float(np.median(np.abs(values - np.median(values)))), raw=True)
            .shift(1)
        )
        return persistent_flags(
            actual
            < median.to_numpy()
            - _number(parameters["multiplier"], "multiplier") * np.maximum(mad.to_numpy(), 1.0),
            _integer(parameters["consecutive"], "consecutive"),
        )
    if family == "D5":
        residual = (seasonal - actual) / np.maximum(seasonal, 1.0)
        return pelt_change_flags(
            residual,
            _number(parameters["penalty"], "penalty"),
            _integer(parameters["min_size"], "min_size"),
        )
    if quantiles is None:
        raise ValueError("D2-D4 require frozen quantile predictions")
    lower, median, upper = quantiles
    if family == "D2":
        return persistent_flags(
            two_sided_interval_violation(actual, lower, upper),
            _integer(parameters["consecutive"], "consecutive"),
        )
    residual = (median - actual) / np.maximum(median - lower, 1.0)
    if family == "D3":
        return cusum_flags(
            residual,
            _number(parameters["drift"], "drift"),
            _number(parameters["threshold"], "threshold"),
        )
    if family == "D4":
        return ewma_flags(
            residual,
            _number(parameters["alpha"], "alpha"),
            _number(parameters["threshold"], "threshold"),
        )
    raise ValueError(f"unknown locked family {family}")


def _prediction_triplet(
    features: np.ndarray, boosters: Mapping[str, Predictor]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = [
        np.asarray(boosters[quantile].predict(features), dtype=float)
        for quantile in ("0.1", "0.5", "0.9")
    ]
    if any(values.ndim != 1 or len(values) != len(features) for values in raw):
        raise ValueError("quantile prediction trajectory shape mismatch")
    adjusted = candidate_v5.rearrange_quantiles(*raw)
    return tuple(
        np.asarray(values, dtype=float)
        for values in (adjusted.adjusted_q10, adjusted.adjusted_q50, adjusted.adjusted_q90)
    )  # type: ignore[return-value]


def evaluate_campaign(
    records: Sequence[Mapping[str, object]],
    representatives: Mapping[str, Mapping[str, object]],
    boosters: Mapping[str, Mapping[str, Predictor]],
) -> dict[str, IncidentOutcome]:
    from ad_diag.detectors import alarm_onsets
    from ad_diag.digital_twin import trajectory_features

    if len(records) != INTERVALS_PER_CAMPAIGN:
        raise ValueError("campaign length mismatch")
    science_manifest = science.validate_manifest()
    observability = _mapping(science_manifest["observability_contract"], "observability")
    visible_names = tuple(
        str(value)
        for value in _sequence(observability["detector_visible_fields"], "visible fields")
    )
    frame = pd.DataFrame([{name: record[name] for name in visible_names} for record in records])
    timestamps = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    frame["timestamp"] = (timestamps.astype("int64") // 1_000_000_000).astype("int64")
    observed = frame["impressions"].to_numpy(float)
    features, valid = trajectory_features(frame, observed)
    if len(valid) == 0 or int(valid[0]) != BURN_IN:
        raise ValueError("frozen trajectory burn-in mismatch")
    actual = observed[valid]
    seasonal = features[:, 2]
    first = records[0]
    onset = _integer(first["fault_onset"], "fault_onset") - BURN_IN
    end = _integer(first["fault_end_exclusive"], "fault_end_exclusive") - BURN_IN
    if onset < 0 or end - onset != FAULT_INTERVALS or end > len(actual):
        raise ValueError("fault window is outside detector-evaluable trajectory")
    config_predictions: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    outcomes: dict[str, IncidentOutcome] = {}
    for family in FAMILIES:
        representative = representatives[family]
        config = representative.get("model_configuration")
        quantiles = None
        if family in {"D2", "D3", "D4"}:
            config_id = str(_mapping(config, "model configuration")["identity"])
            if config_id not in config_predictions:
                config_predictions[config_id] = _prediction_triplet(features, boosters[config_id])
            quantiles = config_predictions[config_id]
        flags = _candidate_flags(
            family,
            _mapping(representative["parameters"], "candidate parameters"),
            actual,
            seasonal,
            quantiles,
        )
        alarms = alarm_onsets(flags)
        incident = alarms[(alarms >= onset) & (alarms < end)]
        detected = len(incident) > 0
        delay = int(incident[0] - onset) if detected else None
        false_alarm_count = int(np.sum((alarms < onset) | (alarms >= end)))
        clean_intervals = onset + (len(actual) - end)
        outcomes[family] = IncidentOutcome(
            cause=str(first["canonical_cause_label"]),
            severity=_number(first["severity"], "severity"),
            detected=detected,
            detected_delay=delay,
            censored_delay=delay if delay is not None else FAULT_INTERVALS,
            false_alarms=false_alarm_count,
            clean_exposure_intervals=clean_intervals,
        )
    return outcomes


def _locked_representatives(lock: Mapping[str, object]) -> dict[str, Mapping[str, object]]:
    raw = _mapping(lock["family_selections"], "family selections")
    if set(raw) != set(FAMILIES):
        raise ValueError("candidate lock does not bind exactly D0-D5")
    representatives = {family: _mapping(raw[family], family) for family in FAMILIES}
    science_scope = _mapping(science.validate_manifest()["evaluation_scope"], "evaluation scope")
    primary = _mapping(science_scope["confirmatory_primary"], "confirmatory primary")
    if representatives["D0"]["candidate_identity"] != primary["candidate_identity"]:
        raise ValueError("locked D0 primary identity mismatch")
    return representatives


def verify_candidate_lock(
    roots: EvaluationRoots,
) -> tuple[Mapping[str, object], list[dict[str, object]]]:
    if (
        sha(roots.candidate_lock) != V9_LOCK_SHA256
        or sha(roots.candidate_marker) != V9_MARKER_SHA256
    ):
        raise ValueError("v9 candidate lock or completion marker identity mismatch")
    lock = _mapping(load_json(roots.candidate_lock), "v9 candidate lock")
    if (
        lock.get("status") != "COMPLETE"
        or lock.get("feature_schema_sha256") != FEATURE_SCHEMA_SHA256
    ):
        raise ValueError("v9 candidate lock state or feature schema mismatch")
    gates = _mapping(lock["acceptance_gates"], "acceptance gates")
    if gates != {
        "event_recall_min": 0.9,
        "false_alarms_per_campaign_day_max": 0.25,
        "median_detection_delay_intervals_max": 96,
    }:
        raise ValueError("v9 acceptance gate mismatch")
    _locked_representatives(lock)
    raw_models = _sequence(lock["fitted_model_artifact_hashes"], "model artifacts")
    if len(raw_models) != 36:
        raise ValueError("v9 model artifact cardinality mismatch")
    configurations = {
        str(item["identity"]): item
        for item in candidate_v4.v3.model_configurations(candidate_v4.load_protocol())
    }
    if len(configurations) != 12:
        raise ValueError("frozen model configuration cardinality mismatch")
    models: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()
    for value in raw_models:
        row = dict(_mapping(value, "model artifact"))
        key = (str(row["model_configuration_id"]), str(row["quantile"]))
        path = roots.repository / str(row["path"])
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or path.is_symlink() or sha(path) != row["sha256"]:
            raise ValueError("v9 fitted-model identity mismatch")
        if key in seen:
            raise ValueError("duplicate fitted-model binding")
        seen.add(key)
        configuration = _mapping(configurations.get(key[0]), "frozen model configuration")
        row["trained_device_type"] = "cuda"
        row["seed"] = _integer(configuration["seed"], "model seed")
        row["configuration"] = dict(configuration)
        models.append(row)
    expected_matrix = {
        (configuration_id, quantile)
        for configuration_id in configurations
        for quantile in ("0.1", "0.5", "0.9")
    }
    if seen != expected_matrix:
        raise ValueError("v9 fitted-model matrix mismatch")
    return lock, models


def inspect_backend(repository: Path) -> dict[str, object]:
    """Resolve the production environment; called only by authorized production evaluation."""
    import lightgbm as lgb
    import torch
    from lightgbm.libpath import find_lib_path

    module = Path(lgb.__file__).resolve()
    expected_prefix = (repository / ".venv").resolve()
    if expected_prefix not in module.parents:
        raise RuntimeError("LightGBM did not resolve from the repository virtual environment")
    library = Path(find_lib_path()[0]).resolve()
    nccl_value = torch.cuda.nccl.version()
    nccl = (
        ".".join(str(item) for item in nccl_value)
        if isinstance(nccl_value, tuple)
        else str(nccl_value)
    )
    identity = {
        "gpu_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "cuda_runtime": str(torch.version.cuda),
        "nccl": nccl,
        "lightgbm_version": str(lgb.__version__),
        "lightgbm_module": str(module),
        "lightgbm_library": str(library),
        "lightgbm_library_sha256": sha(library),
        "trained_device_type": "cuda",
        "trained_gpu_device_id": 0,
        "trained_num_gpu": 1,
        "prediction_backend": "cpu_native_tree_traversal",
    }
    required = {
        "gpu_available": True,
        "gpu_name": REQUIRED_GPU,
        "cuda_runtime": REQUIRED_CUDA,
        "nccl": REQUIRED_NCCL,
        "lightgbm_version": REQUIRED_LIGHTGBM_VERSION,
        "lightgbm_library_sha256": REQUIRED_LIGHTGBM_LIBRARY_SHA256,
        "trained_device_type": "cuda",
        "trained_gpu_device_id": 0,
        "trained_num_gpu": 1,
        "prediction_backend": "cpu_native_tree_traversal",
    }
    if {key: identity[key] for key in required} != required:
        raise RuntimeError("CUDA-trained artifact or runtime identity mismatch")
    return identity


def load_locked_boosters(
    roots: EvaluationRoots,
    lock: Mapping[str, object],
) -> dict[str, dict[str, Predictor]]:
    import lightgbm as lgb

    from ad_diag.digital_twin import _booster_has_cuda_device_zero

    representatives = _locked_representatives(lock)
    needed = {
        str(_mapping(representatives[family]["model_configuration"], "configuration")["identity"])
        for family in ("D2", "D3", "D4")
    }
    artifacts = _sequence(lock["fitted_model_artifact_hashes"], "model artifacts")
    result: dict[str, dict[str, Predictor]] = {}
    for config_id in needed:
        result[config_id] = {}
        for quantile in ("0.1", "0.5", "0.9"):
            row = next(
                _mapping(item, "model artifact")
                for item in artifacts
                if isinstance(item, Mapping)
                and item.get("model_configuration_id") == config_id
                and item.get("quantile") == quantile
            )
            booster = lgb.Booster(model_file=str(roots.repository / str(row["path"])))
            _booster_has_cuda_device_zero(booster)
            if booster.num_feature() != 14:
                raise RuntimeError("LightGBM feature width mismatch")
            result[config_id][quantile] = booster
    return result


def verify_population_manifest_only(
    roots: EvaluationRoots, schema_path: Path
) -> Mapping[str, object]:
    if sha(roots.population_manifest) != VALIDATION_MANIFEST_SHA256:
        raise ValueError("v14 completion manifest identity mismatch")
    manifest = _mapping(load_json(roots.population_manifest), "validation completion manifest")
    _schema(schema_path).validate(dict(manifest))
    if (
        manifest.get("status") != "COMPLETE"
        or manifest.get("atomic_completion") is not True
        or manifest.get("population_sha256") != POPULATION_SHA256
        or manifest.get("inventory_sha256") != INVENTORY_SHA256
        or manifest.get("validation_evaluated") is not False
        or manifest.get("one_shot_ledger_created") is not False
    ):
        raise ValueError("validation completion manifest binding mismatch")
    return manifest


def _iter_campaigns_and_verify(
    roots: EvaluationRoots,
    manifest: Mapping[str, object],
    record_schema: Path,
) -> Iterator[list[dict[str, object]]]:
    inventory = _sequence(manifest["inventory"], "population inventory")
    if len(inventory) != 1:
        raise ValueError("v15 expects the frozen one-file population inventory")
    entry = _mapping(inventory[0], "population inventory entry")
    if entry.get("path") != "population.jsonl":
        raise ValueError("unexpected population inventory path")
    data = roots.population / "population.jsonl"
    info = data.lstat()
    if not stat.S_ISREG(info.st_mode) or data.is_symlink() or info.st_size != entry["size"]:
        raise ValueError("population data filesystem identity mismatch")
    validator = _schema(record_schema)
    science_manifest = science.validate_manifest()
    observability = _mapping(science_manifest["observability_contract"], "observability")
    visible = {
        str(value)
        for value in _sequence(observability["detector_visible_fields"], "visible fields")
    }
    hidden = {
        str(value)
        for value in _sequence(observability["detector_hidden_ground_truth"], "hidden ground truth")
    }
    physical = hashlib.sha256()
    logical = hashlib.sha256()
    current: list[dict[str, object]] = []
    current_id: str | None = None
    rows = 0
    campaigns = 0
    completed: set[str] = set()
    with data.open("rb") as handle:
        for raw in handle:
            physical.update(raw)
            record = population_v12.strict_json_line(raw)
            validator.validate(record)
            population_v12._validate_record_invariants(record, visible, hidden)
            canonical = canonical_json(record) + b"\n"
            if canonical != raw:
                raise ValueError("population record is not canonical JSONL")
            logical.update(canonical)
            identifier = str(record["campaign_identity"])
            if not identifier.startswith("E1V2V10_1_"):
                raise ValueError("non-validation campaign namespace")
            if current_id is None:
                current_id = identifier
            elif identifier != current_id:
                population_v12._validate_campaign(current, INTERVALS_PER_CAMPAIGN)
                yield current
                campaigns += 1
                completed.add(current_id)
                if identifier in completed:
                    raise ValueError("campaign records are non-contiguous or duplicated")
                current = []
                current_id = identifier
            current.append(record)
            rows += 1
    if current:
        population_v12._validate_campaign(current, INTERVALS_PER_CAMPAIGN)
        yield current
        campaigns += 1
    if rows != ROWS or campaigns != CAMPAIGNS:
        raise ValueError("streamed population cardinality mismatch")
    if physical.hexdigest() != entry["sha256"] or logical.hexdigest() != POPULATION_SHA256:
        raise ValueError("population physical or logical hash mismatch")


def evaluate_stream(
    roots: EvaluationRoots,
    manifest: Mapping[str, object],
    record_schema: Path,
    representatives: Mapping[str, Mapping[str, object]],
    boosters: Mapping[str, Mapping[str, Predictor]],
    *,
    bootstrap: bool = True,
) -> tuple[dict[str, dict[str, object]], dict[str, object]]:
    outcomes: dict[str, list[IncidentOutcome]] = {family: [] for family in FAMILIES}
    causes: Counter[str] = Counter()
    severities: Counter[float] = Counter()
    for records in _iter_campaigns_and_verify(roots, manifest, record_schema):
        evaluated = evaluate_campaign(records, representatives, boosters)
        cause = str(records[0]["canonical_cause_label"])
        severity = _number(records[0]["severity"], "severity")
        causes[cause] += 1
        severities[severity] += 1
        for family in FAMILIES:
            outcomes[family].append(evaluated[family])
    if tuple(causes[cause] for cause in CAUSES) != (14, 14, 14, 13, 13, 13, 13, 13, 13):
        raise ValueError("validation cause allocation mismatch")
    if len(severities) != 20 or set(severities.values()) != {6}:
        raise ValueError("validation severity allocation mismatch")
    results: dict[str, dict[str, object]] = {}
    for family in FAMILIES:
        metric = aggregate_metrics(outcomes[family], bootstrap=bootstrap)
        results[family] = {
            "candidate_identity": representatives[family]["candidate_identity"],
            "parameters": dict(_mapping(representatives[family]["parameters"], "parameters")),
            "seeds": list(_sequence(representatives[family]["seeds"], "seeds")),
            "model_configuration": (
                dict(_mapping(representatives[family]["model_configuration"], "configuration"))
                if representatives[family].get("model_configuration") is not None
                else None
            ),
            "metrics": metric,
            "acceptance_gates": acceptance_gates(metric),
            "descriptive_only": family != "D0",
        }
    integrity = {
        "manifest_sha256": VALIDATION_MANIFEST_SHA256,
        "population_sha256": POPULATION_SHA256,
        "inventory_sha256": INVENTORY_SHA256,
        "file_count": 1,
        "total_bytes": _integer(
            _mapping(_sequence(manifest["inventory"], "inventory")[0], "entry")["size"],
            "inventory size",
        ),
        "rows": ROWS,
        "campaigns": CAMPAIGNS,
        "incidents": CAMPAIGNS,
    }
    return results, integrity


@contextmanager
def evaluation_singleton(repository: Path) -> Iterator[None]:
    if os.name != "posix":
        raise RuntimeError("production one-shot evaluation requires WSL/Linux flock")
    import fcntl

    digest = hashlib.sha256(f"{repository.resolve()}|e1-v2-v15-evaluator".encode()).hexdigest()
    lock_path = Path("/tmp") / f"ad-diag-e1-v2-v15-{digest}.lock"
    descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise RuntimeError("evaluation lock path is not a regular file")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another E1-v2 v15 evaluator is active") from error
        os.ftruncate(descriptor, 0)
        os.write(
            descriptor,
            canonical_json({"pid": os.getpid(), "repository": str(repository.resolve())}),
        )
        os.fsync(descriptor)
        yield
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


def _git_head(repository: Path) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "--verify", "HEAD"], cwd=repository, text=True
    ).strip()


def execute_one_shot(
    roots: EvaluationRoots,
    *,
    freeze_commit: str,
    evaluator_identities: Mapping[str, str],
    evaluation_manifest: Mapping[str, object],
    population_manifest_schema: Path,
    record_schema: Path,
    ledger_schema: Path,
    result_schema: Path,
    backend_inspector: Callable[[Path], Mapping[str, object]] = inspect_backend,
    booster_loader: Callable[
        [EvaluationRoots, Mapping[str, object]], Mapping[str, Mapping[str, Predictor]]
    ] = load_locked_boosters,
    bootstrap: bool = True,
) -> Mapping[str, object]:
    """Run one production attempt. All tests pass explicit temporary roots."""
    with evaluation_singleton(roots.repository):
        if evaluation_manifest.get("protocol_identifier") not in {
            "ad-diag-e1-v2-validation-evaluation-v15",
            None,
        }:
            raise ValueError("v15 evaluation protocol identity mismatch")
        if _git_head(roots.repository) != freeze_commit:
            raise ValueError("authorized v15 freeze commit does not equal HEAD")
        if subprocess.run(
            ["git", "status", "--porcelain=v1"],
            cwd=roots.repository,
            text=True,
            capture_output=True,
            check=True,
        ).stdout:
            raise RuntimeError("production evaluation requires a clean worktree")
        if roots.ledger.exists() or roots.result.exists():
            raise PermissionError("one-shot ledger or result already exists")
        manifest = verify_population_manifest_only(roots, population_manifest_schema)
        lock, model_rows = verify_candidate_lock(roots)
        representatives = _locked_representatives(lock)
        backend = dict(backend_inspector(roots.repository))
        boosters = booster_loader(roots, lock)
        inputs = {
            "validation_manifest_sha256": VALIDATION_MANIFEST_SHA256,
            "population_sha256": POPULATION_SHA256,
            "inventory_sha256": INVENTORY_SHA256,
            "v9_candidate_lock_sha256": V9_LOCK_SHA256,
            "v9_completion_marker_sha256": V9_MARKER_SHA256,
        }
        claimed_at = datetime.now(timezone.utc).isoformat()
        run_identity = canonical_hash(
            {"freeze_commit": freeze_commit, "evaluator": evaluator_identities, "inputs": inputs}
        )
        claim: dict[str, object] = {
            "kind": "e1_v2_validation_one_shot_v15",
            "schema_version": "v15",
            "state": "IN_PROGRESS",
            "run_identity": run_identity,
            "claimed_at": claimed_at,
            "evaluator": dict(evaluator_identities),
            "inputs": inputs,
            "locked_representatives": {
                family: str(representatives[family]["candidate_identity"]) for family in FAMILIES
            },
            "backend": backend,
            "validation_accessed": False,
            "validation_access_count": 0,
            "production_model_fits": 0,
            "production_tuning_operations": 0,
            "production_recalibrations": 0,
            "production_candidate_reselections": 0,
            "E10_accessed": False,
            "E11_accessed": False,
        }
        claim_one_shot(roots, claim, ledger_schema)
        accessed = False
        try:
            publish_ledger_state(
                roots, claim, "ACCESS_CLAIMED", accessed=True, ledger_schema=ledger_schema
            )
            accessed = True
            family_results, integrity = evaluate_stream(
                roots,
                manifest,
                record_schema,
                representatives,
                boosters,
                bootstrap=bootstrap,
            )
            d0_gates = _mapping(family_results["D0"]["acceptance_gates"], "D0 gates")
            passed = bool(d0_gates["all_pass"])
            result: dict[str, object] = {
                "kind": "e1_v2_validation_result_v15",
                "schema_version": "v15",
                "status": "COMPLETE",
                "disposition": "PASS" if passed else "ITERATE",
                "run_identity": run_identity,
                "evaluator": dict(evaluator_identities),
                "inputs": inputs,
                "population_integrity": integrity,
                "model_artifacts": [
                    {
                        "model_configuration_id": row["model_configuration_id"],
                        "quantile": row["quantile"],
                        "path": row["path"],
                        "sha256": row["sha256"],
                        "trained_device_type": row["trained_device_type"],
                        "seed": row["seed"],
                        "configuration": row["configuration"],
                    }
                    for row in model_rows
                ],
                "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
                "backend": backend,
                "family_results": family_results,
                "confirmatory_primary": {
                    "family": "D0",
                    "candidate_identity": representatives["D0"]["candidate_identity"],
                    "gate_results": {
                        key: bool(d0_gates[key])
                        for key in (
                            "event_recall",
                            "false_alarms_per_campaign_day",
                            "median_detection_delay_intervals",
                        )
                    },
                    "all_gates_pass": passed,
                },
                "counters": {
                    "validation_access_count": 1,
                    "production_model_fits": 0,
                    "production_inference_campaigns": CAMPAIGNS,
                    "production_tuning_operations": 0,
                    "production_recalibrations": 0,
                    "production_candidate_reselections": 0,
                },
                "access_attestations": {
                    "validation_accessed": True,
                    "validation_evaluated": True,
                    "E10_accessed": False,
                    "E11_accessed": False,
                },
            }
            result_hash = _atomic_new_json(roots.result, result, result_schema)
            publish_ledger_state(
                roots,
                claim,
                "COMPLETE",
                accessed=True,
                ledger_schema=ledger_schema,
                result_sha256=result_hash,
            )
            return result
        except BaseException as error:
            try:
                publish_ledger_state(
                    roots,
                    claim,
                    "FAILED" if accessed else "INTERRUPTED",
                    accessed=accessed,
                    ledger_schema=ledger_schema,
                    failure=error,
                )
            except FileExistsError:
                pass
            raise


def verify_result_read_only(
    roots: EvaluationRoots, result_schema: Path, ledger_schema: Path
) -> Mapping[str, object]:
    result = _mapping(load_json(roots.result), "v15 result")
    _schema(result_schema).validate(dict(result))
    claim = _mapping(load_json(roots.ledger), "v15 claim")
    terminal = _mapping(load_json(_terminal_path(roots.ledger, "complete")), "v15 terminal ledger")
    _schema(ledger_schema).validate(dict(claim))
    _schema(ledger_schema).validate(dict(terminal))
    if terminal.get("result_sha256") != sha(roots.result) or terminal.get("state") != "COMPLETE":
        raise ValueError("v15 result and terminal ledger do not agree")
    return result


def feature_contract_hash() -> str:
    protocol = candidate_v4.load_protocol()
    return candidate_v4.canonical_hash(
        candidate_v4.feature_schema(candidate_v4.candidate_program(protocol))
    )
