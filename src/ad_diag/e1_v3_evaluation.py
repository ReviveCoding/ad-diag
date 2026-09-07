"""Frozen exactly-once E1-v3 validation evaluator.

The contract verifier reads only manifests, locks, models, and schemas.  The
production command creates and fsyncs an immutable one-shot claim and ACCESS
ledger before the first population shard is opened.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import stat
import subprocess
import time
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol
from uuid import uuid4

import numpy as np
import pandas as pd
from jsonschema import Draft202012Validator, FormatChecker

from ad_diag import e1_v3
from ad_diag import e1_v3_population_v3_1 as population
from ad_diag.e1_v2 import canonical_hash
from ad_diag.util import ROOT, load_json, sha

PROTOCOL_IDENTIFIER = "ad-diag-e1-v3-evaluation-v1"
CONTRACT_PATH = ROOT / "artifacts/manifests/e1_v3_evaluation_contract.json"
CONTRACT_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v3_evaluation_contract_schema.json"
LEDGER_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v3_one_shot_ledger_schema.json"
RESULT_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v3_result_schema.json"
POPULATION_MANIFEST_PATH = population.MANIFEST_PATH
POPULATION_SCHEMA_PATH = population.MANIFEST_SCHEMA_PATH
RECORD_SCHEMA_PATH = population.RECORD_SCHEMA_PATH
CANDIDATE_LOCK_PATH = e1_v3.LOCK_PATH
PREREGISTRATION_PATH = e1_v3.PROTOCOL_PATH
LEDGER_PATH = ROOT / "artifacts/cache/e1_v3/one_shot_ledger.json"
RESULT_PATH = ROOT / "artifacts/experiments/E1_v3/result.json"

FAMILIES = ("D0", "D1", "D2", "D3", "D4", "D5")
CAUSES = (
    "BUDGET_EXHAUSTION",
    "PACING_THROTTLE",
    "UNDER_BIDDING",
    "COMPETITION_SHOCK",
    "SUPPLY_COLLAPSE",
    "DEAL_ELIGIBILITY_FAILURE",
    "TARGETING_RESTRICTION",
    "PERFORMANCE_REGIME_SHIFT",
    "TELEMETRY_CORRUPTION",
)
ROWS = 725_760
CAMPAIGNS = 270
FAULT_CAMPAIGNS = 180
INTERVALS = 2_688
BURN_IN = 672
FAULT_INTERVALS = 96
BOOTSTRAP_REPLICATES = 2_000
BOOTSTRAP_SEED = 2026090604
REQUIRED_GPU = "NVIDIA GeForce RTX 4090 Laptop GPU"
REQUIRED_TORCH = "2.7.1+cu128"
REQUIRED_CUDA = "12.8"
REQUIRED_NCCL = "2.26.2"
REQUIRED_LIGHTGBM = "4.7.0"
REQUIRED_LIBRARY_SHA256 = "301c2199de0bc2d5e40dfd45bcdeb0241ff3a7c32a26dccc8835d368b4e42cb9"


class Predictor(Protocol):
    def predict(self, data: object) -> object: ...


@dataclass(frozen=True)
class CampaignOutcome:
    cause: str
    severity: float
    incident: bool
    detected: bool
    detected_delay: int | None
    censored_delay: int | None
    false_alarms: int
    clean_exposure_intervals: int
    latency_ms: float


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be an object")
    return value


def _sequence(value: object, label: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{label} must be an array")
    return value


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


def _schema(path: Path) -> Draft202012Validator:
    schema = _mapping(load_json(path), f"schema {path.name}")
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def contract() -> Mapping[str, object]:
    payload = _mapping(load_json(CONTRACT_PATH), "E1-v3 evaluation contract")
    _schema(CONTRACT_SCHEMA_PATH).validate(dict(payload))
    identities = _mapping(payload["identities"], "evaluation identities")
    actual = {
        "source_sha256": sha(Path(__file__)),
        "contract_schema_sha256": sha(CONTRACT_SCHEMA_PATH),
        "ledger_schema_sha256": sha(LEDGER_SCHEMA_PATH),
        "result_schema_sha256": sha(RESULT_SCHEMA_PATH),
        "preregistration_sha256": sha(PREREGISTRATION_PATH),
        "candidate_lock_sha256": sha(CANDIDATE_LOCK_PATH),
        "population_contract_sha256": sha(population.CONTRACT_PATH),
        "population_manifest_sha256": sha(POPULATION_MANIFEST_PATH),
        "population_schema_sha256": sha(POPULATION_SCHEMA_PATH),
        "record_schema_sha256": sha(RECORD_SCHEMA_PATH),
    }
    if dict(identities) != actual:
        raise ValueError("E1-v3 evaluation frozen identity mismatch")
    return payload


def _git_state() -> tuple[str, list[str]]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain=v1"], cwd=ROOT, text=True
    ).splitlines()
    return head, status


def _terminal_path(state: str) -> Path:
    return LEDGER_PATH.with_name(f"{LEDGER_PATH.name}.{state.lower()}.json")


def protected_paths_absent() -> None:
    population.protected_paths_absent()


def evaluation_outputs_absent() -> None:
    paths = (
        LEDGER_PATH,
        _terminal_path("accessed"),
        _terminal_path("complete"),
        _terminal_path("failed"),
        _terminal_path("interrupted"),
        RESULT_PATH,
    )
    if any(path.exists() or path.is_symlink() for path in paths):
        raise PermissionError("E1-v3 one-shot evaluation was already claimed")


def verify_candidate_lock() -> tuple[Mapping[str, object], dict[str, Mapping[str, object]]]:
    frozen = contract()
    e1_v3.verify_lock(
        "e5ff8d2d916b0d35271a75f58aa6f10991304f4c",
        "e6341c263df366bfcea99e3f4664905053145a29484dd2803436bf964b159c80",
    )
    lock = _mapping(load_json(CANDIDATE_LOCK_PATH), "E1-v3 candidate lock")
    if (
        sha(CANDIDATE_LOCK_PATH)
        != _mapping(frozen["identities"], "identities")["candidate_lock_sha256"]
    ):
        raise ValueError("E1-v3 evaluation candidate-lock mismatch")
    raw = _mapping(lock["family_representatives"], "family representatives")
    representatives = {family: _mapping(raw[family], family) for family in FAMILIES}
    expected = _mapping(frozen["locked_representatives"], "locked representatives")
    for family in FAMILIES:
        item = representatives[family]
        binding = _mapping(expected[family], f"{family} binding")
        actual = {
            "candidate_identity": item["candidate_identity"],
            "parameters": item["parameters"],
            "model_configuration_id": item["model_configuration_id"],
        }
        if actual != dict(binding):
            raise ValueError(f"E1-v3 locked representative mismatch: {family}")
    primary = _mapping(lock["primary"], "primary")
    if (
        primary["family"] != "D0"
        or primary["candidate_identity"] != representatives["D0"]["candidate_identity"]
    ):
        raise ValueError("E1-v3 D0 primary binding mismatch")
    return lock, representatives


def verify_population_manifest_only() -> Mapping[str, object]:
    frozen = contract()
    manifest = _mapping(load_json(POPULATION_MANIFEST_PATH), "population manifest")
    _schema(POPULATION_SCHEMA_PATH).validate(dict(manifest))
    if (
        sha(POPULATION_MANIFEST_PATH)
        != _mapping(frozen["identities"], "identities")["population_manifest_sha256"]
        or manifest.get("status") != "COMPLETE"
        or manifest.get("validation_evaluated") is not False
        or manifest.get("validation_access_count") != 0
    ):
        raise ValueError("E1-v3 population pre-evaluation state mismatch")
    return manifest


def inspect_backend() -> dict[str, object]:
    import lightgbm as lgb
    import torch
    from lightgbm.libpath import find_lib_path

    module = Path(lgb.__file__).resolve()
    expected = (ROOT / ".venv").resolve()
    if expected not in module.parents:
        raise RuntimeError("LightGBM is outside the repository virtual environment")
    library = Path(find_lib_path()[0]).resolve()
    nccl_value = torch.cuda.nccl.version()
    nccl = (
        ".".join(str(item) for item in nccl_value)
        if isinstance(nccl_value, tuple)
        else str(nccl_value)
    )
    actual = {
        "gpu_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "torch_version": str(torch.__version__),
        "cuda_runtime": str(torch.version.cuda),
        "nccl": nccl,
        "lightgbm_version": str(lgb.__version__),
        "lightgbm_module": str(module),
        "lightgbm_library": str(library),
        "lightgbm_library_sha256": sha(library),
        "trained_device_type": "cuda",
        "trained_gpu_device_id": 0,
        "trained_num_gpu": 1,
        "prediction_backend": "lightgbm-native-tree-traversal",
    }
    required = {
        "gpu_available": True,
        "gpu_name": REQUIRED_GPU,
        "torch_version": REQUIRED_TORCH,
        "cuda_runtime": REQUIRED_CUDA,
        "nccl": REQUIRED_NCCL,
        "lightgbm_version": REQUIRED_LIGHTGBM,
        "lightgbm_library_sha256": REQUIRED_LIBRARY_SHA256,
        "trained_device_type": "cuda",
        "trained_gpu_device_id": 0,
        "trained_num_gpu": 1,
        "prediction_backend": "lightgbm-native-tree-traversal",
    }
    if {key: actual[key] for key in required} != required:
        raise RuntimeError("E1-v3 CUDA/backend identity mismatch")
    return actual


def _configuration(config_id: str) -> Mapping[str, object]:
    configurations = e1_v3.model_configurations(e1_v3.protocol())
    matches = [item for item in configurations if item["identity"] == config_id]
    if len(matches) != 1:
        raise ValueError("E1-v3 model configuration binding mismatch")
    return matches[0]


def load_boosters(
    lock: Mapping[str, object], representatives: Mapping[str, Mapping[str, object]]
) -> tuple[dict[str, dict[str, Predictor]], list[dict[str, object]]]:
    import lightgbm as lgb

    from ad_diag.digital_twin import _booster_has_cuda_device_zero

    artifact_hashes = _mapping(lock["model_artifacts"], "model artifacts")
    required_configs = {
        str(representatives[family]["model_configuration_id"]) for family in ("D2", "D3", "D4")
    }
    boosters: dict[str, dict[str, Predictor]] = {}
    evidence: list[dict[str, object]] = []
    for config_id in sorted(required_configs):
        configuration = _configuration(config_id)
        boosters[config_id] = {}
        for quantile in ("0.1", "0.5", "0.9"):
            relative = f"artifacts/cache/e1_v3/models/{config_id}/q{quantile.replace('.', '_')}.txt"
            expected_hash = str(artifact_hashes[relative])
            path = ROOT / relative
            if sha(path) != expected_hash:
                raise ValueError("E1-v3 fitted-model identity mismatch")
            booster = lgb.Booster(model_file=str(path))
            _booster_has_cuda_device_zero(booster)
            if booster.num_feature() != 14:
                raise RuntimeError("E1-v3 LightGBM feature width mismatch")
            boosters[config_id][quantile] = booster
            evidence.append(
                {
                    "model_configuration_id": config_id,
                    "quantile": quantile,
                    "path": relative,
                    "sha256": expected_hash,
                    "trained_device_type": "cuda",
                    "seed": configuration["seed"],
                    "configuration": dict(configuration),
                }
            )
    return boosters, evidence


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf8")


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_new_json(path: Path, payload: Mapping[str, object], schema: Path) -> str:
    _schema(schema).validate(dict(payload))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(_canonical_json(payload) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as error:
            raise PermissionError(f"immutable output already exists: {path.name}") from error
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()
    return sha(path)


def claim_one_shot(payload: Mapping[str, object]) -> str:
    evaluation_outputs_absent()
    return _atomic_new_json(LEDGER_PATH, payload, LEDGER_SCHEMA_PATH)


def publish_ledger_state(
    claim: Mapping[str, object],
    state: str,
    *,
    accessed: bool,
    result_sha256: str | None = None,
    failure: BaseException | None = None,
) -> str:
    updated = dict(claim)
    updated["state"] = state
    updated["validation_accessed"] = accessed
    updated["validation_access_count"] = int(accessed)
    if result_sha256 is not None:
        updated["result_sha256"] = result_sha256
    if failure is not None:
        updated["failure"] = {"type": type(failure).__name__, "message": str(failure)}
    name = "accessed" if state == "ACCESS_CLAIMED" else state.lower()
    return _atomic_new_json(_terminal_path(name), updated, LEDGER_SCHEMA_PATH)


@contextmanager
def evaluation_singleton() -> Iterator[None]:
    if os.name != "posix":
        raise RuntimeError("E1-v3 production evaluation requires WSL/Linux")
    import fcntl

    digest = hashlib.sha256(f"{ROOT.resolve()}|e1-v3-evaluator-v1".encode()).hexdigest()
    path = Path("/tmp") / f"ad-diag-e1-v3-evaluator-{digest[:32]}.lock"
    descriptor = os.open(
        path, os.O_RDWR | os.O_CREAT | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0), 0o600
    )
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid():
            raise RuntimeError("E1-v3 evaluation lock path is unsafe")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another E1-v3 evaluator is active") from error
        os.ftruncate(descriptor, 0)
        os.write(descriptor, _canonical_json({"pid": os.getpid(), "root": str(ROOT.resolve())}))
        os.fsync(descriptor)
        yield
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


def _strict_record(raw: bytes) -> dict[str, object]:
    try:
        text = raw.decode("utf8")
        value = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("E1-v3 population contains invalid JSONL") from error
    record = dict(_mapping(value, "population record"))
    if _canonical_json(record) + b"\n" != raw:
        raise ValueError("E1-v3 population record is not canonical JSONL")
    return record


def _iter_campaigns(manifest: Mapping[str, object]) -> Iterator[list[dict[str, object]]]:
    inventory = _sequence(manifest["inventory"], "population inventory")
    if len(inventory) != CAMPAIGNS:
        raise ValueError("E1-v3 population inventory count mismatch")
    validator = _schema(RECORD_SCHEMA_PATH)
    rows = 0
    for ordinal, raw_entry in enumerate(inventory):
        entry = _mapping(raw_entry, "inventory entry")
        expected_name = f"campaign-{ordinal:06d}.jsonl"
        if entry["path"] != expected_name:
            raise ValueError("E1-v3 inventory order/path mismatch")
        path = population.POPULATION_ROOT / expected_name
        metadata = path.lstat()
        if (
            not stat.S_ISREG(metadata.st_mode)
            or path.is_symlink()
            or metadata.st_size != entry["size"]
        ):
            raise ValueError("E1-v3 shard filesystem identity mismatch")
        digest = hashlib.sha256()
        campaign: list[dict[str, object]] = []
        with path.open("rb") as handle:
            for raw in handle:
                digest.update(raw)
                record = _strict_record(raw)
                validator.validate(record)
                campaign.append(record)
                rows += 1
        if digest.hexdigest() != entry["sha256"] or len(campaign) != INTERVALS:
            raise ValueError("E1-v3 shard hash/cardinality mismatch")
        yield campaign
    if rows != ROWS:
        raise ValueError("E1-v3 streamed population row mismatch")


def _prediction_triplet(
    features: np.ndarray, boosters: Mapping[str, Predictor]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = tuple(
        np.asarray(boosters[quantile].predict(features), dtype=float)
        for quantile in ("0.1", "0.5", "0.9")
    )
    if any(item.ndim != 1 or len(item) != len(features) for item in values):
        raise ValueError("E1-v3 quantile prediction shape mismatch")
    return values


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
        return pelt_change_flags(
            (seasonal - actual) / np.maximum(seasonal, 1.0),
            _number(parameters["penalty"], "penalty"),
            _integer(parameters["min_size"], "min size"),
        )
    if quantiles is None:
        raise ValueError("D2-D4 require frozen q10/q50/q90 predictions")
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
    raise ValueError(f"unknown E1-v3 family {family}")


def evaluate_campaign(
    records: Sequence[Mapping[str, object]],
    representatives: Mapping[str, Mapping[str, object]],
    boosters: Mapping[str, Mapping[str, Predictor]],
) -> dict[str, CampaignOutcome]:
    from ad_diag.detectors import alarm_onsets
    from ad_diag.digital_twin import trajectory_features

    if len(records) != INTERVALS:
        raise ValueError("E1-v3 campaign length mismatch")
    frame = pd.DataFrame(records)
    timestamps = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    frame["timestamp"] = (timestamps.astype("int64") // 1_000_000_000).astype("int64")
    observed = frame["impressions"].to_numpy(float)
    features, valid = trajectory_features(frame, observed)
    if len(valid) == 0 or int(valid[0]) != BURN_IN or len(features) != INTERVALS - BURN_IN:
        raise ValueError("E1-v3 feature burn-in mismatch")
    actual = observed[valid]
    seasonal = features[:, 2]
    first = records[0]
    cause = str(first["cause"])
    clean = cause == "CLEAN"
    onset = len(actual) if clean else _integer(first["fault_onset"], "fault onset") - BURN_IN
    end = len(actual) if clean else _integer(first["fault_end_exclusive"], "fault end") - BURN_IN
    if not clean and (onset < 0 or end - onset != FAULT_INTERVALS or end > len(actual)):
        raise ValueError("E1-v3 fault window is outside evaluable trajectory")
    predictions: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    outcomes: dict[str, CampaignOutcome] = {}
    for family in FAMILIES:
        representative = representatives[family]
        quantiles = None
        if family in {"D2", "D3", "D4"}:
            config_id = str(representative["model_configuration_id"])
            if config_id not in predictions:
                predictions[config_id] = _prediction_triplet(features, boosters[config_id])
            quantiles = predictions[config_id]
        started = time.perf_counter_ns()
        flags = _candidate_flags(
            family,
            _mapping(representative["parameters"], "parameters"),
            actual,
            seasonal,
            quantiles,
        )
        latency_ms = (time.perf_counter_ns() - started) / 1e6
        alarms = alarm_onsets(flags)
        incident_alarms = alarms[(alarms >= onset) & (alarms < end)] if not clean else alarms[:0]
        detected = len(incident_alarms) > 0
        delay = int(incident_alarms[0] - onset) if detected else None
        false_alarms = len(alarms) if clean else int(np.sum((alarms < onset) | (alarms >= end)))
        clean_exposure = len(actual) if clean else onset + (len(actual) - end)
        outcomes[family] = CampaignOutcome(
            cause=cause,
            severity=_number(first["severity"], "severity"),
            incident=not clean,
            detected=detected,
            detected_delay=delay,
            censored_delay=(delay if delay is not None else FAULT_INTERVALS) if not clean else None,
            false_alarms=false_alarms,
            clean_exposure_intervals=clean_exposure,
            latency_ms=latency_ms,
        )
    return outcomes


def _quantile(values: Sequence[float], probability: float) -> float | None:
    return float(np.quantile(np.asarray(values, float), probability)) if values else None


def metric_core(rows: Sequence[CampaignOutcome]) -> dict[str, object]:
    incidents = [row for row in rows if row.incident]
    if len(incidents) == 0:
        raise ValueError("E1-v3 metric sample contains no incidents")
    cause_recall = {
        cause: sum(row.detected for row in incidents if row.cause == cause)
        / sum(1 for row in incidents if row.cause == cause)
        for cause in CAUSES
        if any(row.cause == cause for row in incidents)
    }
    severity_values = sorted({row.severity for row in incidents})
    severity_recall = {
        format(severity, ".12g"): sum(row.detected for row in incidents if row.severity == severity)
        / sum(1 for row in incidents if row.severity == severity)
        for severity in severity_values
    }
    delays = [float(row.detected_delay) for row in incidents if row.detected_delay is not None]
    censored = [float(row.censored_delay) for row in incidents if row.censored_delay is not None]
    false_alarms = sum(row.false_alarms for row in rows)
    clean_intervals = sum(row.clean_exposure_intervals for row in rows)
    return {
        "campaign_count": len(rows),
        "incident_count": len(incidents),
        "detected_count": sum(row.detected for row in incidents),
        "micro_incident_recall": sum(row.detected for row in incidents) / len(incidents),
        "macro_nine_cause_recall": float(np.mean(list(cause_recall.values()))),
        "cause_specific_recall": cause_recall,
        "severity_specific_recall": severity_recall,
        "minimum_cause_recall": min(cause_recall.values()),
        "minimum_severity_recall": min(severity_recall.values()),
        "false_alarm_count": false_alarms,
        "clean_exposure_intervals": clean_intervals,
        "clean_campaign_days": clean_intervals / 96.0,
        "false_alarms_per_clean_campaign_day": false_alarms / (clean_intervals / 96.0),
        "detected_delay_count": len(delays),
        "median_detected_delay_intervals": _quantile(delays, 0.5),
        "mean_detected_delay_intervals": float(np.mean(delays)) if delays else None,
        "p95_detected_delay_intervals": _quantile(delays, 0.95),
        "median_censored_delay_intervals": _quantile(censored, 0.5),
        "mean_censored_delay_intervals": float(np.mean(censored)),
        "p95_censored_delay_intervals": _quantile(censored, 0.95),
        "p95_detector_latency_ms": _quantile([row.latency_ms for row in rows], 0.95),
    }


def bootstrap_metrics(rows: Sequence[CampaignOutcome]) -> dict[str, object]:
    values: dict[str, list[float]] = defaultdict(list)
    cause_values: dict[str, list[float]] = {cause: [] for cause in CAUSES}
    severity_keys = tuple(
        format(value, ".12g") for value in sorted({row.severity for row in rows if row.incident})
    )
    severity_values: dict[str, list[float]] = {key: [] for key in severity_keys}
    scalar_keys = (
        "micro_incident_recall",
        "macro_nine_cause_recall",
        "minimum_cause_recall",
        "minimum_severity_recall",
        "false_alarms_per_clean_campaign_day",
        "median_detected_delay_intervals",
        "mean_detected_delay_intervals",
        "p95_detected_delay_intervals",
        "median_censored_delay_intervals",
        "mean_censored_delay_intervals",
        "p95_censored_delay_intervals",
    )
    for replicate in range(BOOTSTRAP_REPLICATES):
        generator = np.random.Generator(np.random.Philox(BOOTSTRAP_SEED + replicate))
        sampled = [rows[int(index)] for index in generator.integers(0, len(rows), len(rows))]
        metric = metric_core(sampled)
        for key in scalar_keys:
            value = metric[key]
            if value is not None:
                values[key].append(_number(value, key))
        for cause, value in _mapping(metric["cause_specific_recall"], "cause recall").items():
            cause_values[str(cause)].append(_number(value, f"cause {cause}"))
        for severity, value in _mapping(
            metric["severity_specific_recall"], "severity recall"
        ).items():
            severity_values[str(severity)].append(_number(value, f"severity {severity}"))

    def interval(items: Sequence[float]) -> list[float] | None:
        if not items:
            return None
        return [float(np.quantile(items, 0.025)), float(np.quantile(items, 0.975))]

    result: dict[str, object] = {key: interval(values[key]) for key in scalar_keys}
    result["cause_specific_recall"] = {cause: interval(cause_values[cause]) for cause in CAUSES}
    result["severity_specific_recall"] = {
        severity: interval(severity_values[severity]) for severity in severity_keys
    }
    return result


def acceptance_gates(
    metric: Mapping[str, object], contract_payload: Mapping[str, object]
) -> dict[str, bool]:
    gates = _mapping(contract_payload["acceptance_gates"], "acceptance gates")
    bootstrap = _mapping(metric["bootstrap_95pct"], "bootstrap")
    recall_interval = _sequence(bootstrap["micro_incident_recall"], "recall interval")
    false_alarm_interval = _sequence(
        bootstrap["false_alarms_per_clean_campaign_day"], "false-alarm interval"
    )
    delay = metric["median_detected_delay_intervals"]
    result = {
        "event_recall": _number(metric["micro_incident_recall"], "recall")
        >= _number(gates["event_recall_min"], "recall gate"),
        "false_alarms_per_clean_campaign_day": _number(
            metric["false_alarms_per_clean_campaign_day"], "false alarms"
        )
        <= _number(gates["false_alarms_per_campaign_day_max"], "false-alarm gate"),
        "median_detection_delay_intervals": delay is not None
        and _number(delay, "median delay")
        <= _number(gates["median_delay_intervals_max"], "delay gate"),
        "cause_macro_recall": _number(metric["macro_nine_cause_recall"], "macro recall")
        >= _number(gates["cause_macro_recall_min"], "macro gate"),
        "minimum_cause_recall": _number(metric["minimum_cause_recall"], "minimum cause")
        >= _number(gates["minimum_cause_recall"], "minimum cause gate"),
        "minimum_severity_recall": _number(metric["minimum_severity_recall"], "minimum severity")
        >= _number(gates["minimum_severity_recall"], "minimum severity gate"),
        "recall_cluster_bootstrap_lower_95": _number(recall_interval[0], "recall lower")
        >= _number(gates["recall_cluster_bootstrap_lower_95_min"], "recall lower gate"),
        "false_alarm_rate_upper_95": _number(false_alarm_interval[1], "false alarm upper")
        <= _number(gates["false_alarm_rate_upper_95_max"], "false alarm upper gate"),
    }
    result["all_pass"] = all(result.values())
    return result


def evaluate_stream(
    manifest: Mapping[str, object],
    representatives: Mapping[str, Mapping[str, object]],
    boosters: Mapping[str, Mapping[str, Predictor]],
    contract_payload: Mapping[str, object],
    *,
    bootstrap: bool = True,
) -> tuple[dict[str, dict[str, object]], dict[str, object]]:
    outcomes: dict[str, list[CampaignOutcome]] = {family: [] for family in FAMILIES}
    cause_counts: dict[str, int] = defaultdict(int)
    severity_counts: dict[str, int] = defaultdict(int)
    for records in _iter_campaigns(manifest):
        first = records[0]
        cause = str(first["cause"])
        cause_counts[cause] += 1
        if cause != "CLEAN":
            severity_counts[format(_number(first["severity"], "severity"), ".12g")] += 1
        evaluated = evaluate_campaign(records, representatives, boosters)
        for family in FAMILIES:
            outcomes[family].append(evaluated[family])
    if cause_counts != {**{cause: 20 for cause in CAUSES}, "CLEAN": 90}:
        raise ValueError("E1-v3 evaluated cause allocation mismatch")
    if len(severity_counts) != 20 or set(severity_counts.values()) != {9}:
        raise ValueError("E1-v3 evaluated severity allocation mismatch")
    results: dict[str, dict[str, object]] = {}
    for family in FAMILIES:
        metric = metric_core(outcomes[family])
        metric["bootstrap_95pct"] = bootstrap_metrics(outcomes[family]) if bootstrap else None
        gates = acceptance_gates(metric, contract_payload) if bootstrap else {}
        representative = representatives[family]
        results[family] = {
            "candidate_identity": representative["candidate_identity"],
            "parameters": dict(_mapping(representative["parameters"], "parameters")),
            "model_configuration_id": representative["model_configuration_id"],
            "metrics": metric,
            "acceptance_gates": gates,
            "descriptive_only": family != "D0",
        }
    inventory = _sequence(manifest["inventory"], "inventory")
    integrity = {
        "manifest_sha256": sha(POPULATION_MANIFEST_PATH),
        "population_identity": manifest["population_identity"],
        "allocation_identity": manifest["allocation_identity"],
        "aggregate_inventory_sha256": manifest["aggregate_inventory_sha256"],
        "file_count": len(inventory),
        "total_bytes": sum(
            _integer(_mapping(item, "inventory entry")["size"], "inventory size")
            for item in inventory
        ),
        "rows": ROWS,
        "campaigns": CAMPAIGNS,
        "incidents": FAULT_CAMPAIGNS,
    }
    return results, integrity


def _claim_payload(
    freeze_commit: str,
    contract_payload: Mapping[str, object],
    manifest: Mapping[str, object],
    representatives: Mapping[str, Mapping[str, object]],
    backend: Mapping[str, object],
) -> dict[str, object]:
    identities = _mapping(contract_payload["identities"], "identities")
    evaluator = {
        "freeze_commit": freeze_commit,
        "protocol_identifier": PROTOCOL_IDENTIFIER,
        "source_sha256": identities["source_sha256"],
        "contract_sha256": sha(CONTRACT_PATH),
        "ledger_schema_sha256": identities["ledger_schema_sha256"],
        "result_schema_sha256": identities["result_schema_sha256"],
    }
    inputs = {
        "population_manifest_sha256": identities["population_manifest_sha256"],
        "population_identity": manifest["population_identity"],
        "allocation_identity": manifest["allocation_identity"],
        "aggregate_inventory_sha256": manifest["aggregate_inventory_sha256"],
        "candidate_lock_sha256": identities["candidate_lock_sha256"],
        "preregistration_sha256": identities["preregistration_sha256"],
        "population_contract_sha256": identities["population_contract_sha256"],
    }
    run_identity = canonical_hash({"evaluator": evaluator, "inputs": inputs})
    return {
        "kind": "e1_v3_validation_one_shot",
        "schema_version": "e1-v3-evaluation-v1",
        "state": "IN_PROGRESS",
        "run_identity": run_identity,
        "claimed_at": datetime.now(timezone.utc).isoformat(),
        "evaluator": evaluator,
        "inputs": inputs,
        "locked_representatives": {
            family: representatives[family]["candidate_identity"] for family in FAMILIES
        },
        "backend": dict(backend),
        "validation_accessed": False,
        "validation_access_count": 0,
        "production_model_fits": 0,
        "production_tuning_operations": 0,
        "production_recalibrations": 0,
        "production_candidate_reselections": 0,
        "E10_accessed": False,
        "E11_accessed": False,
    }


def authorize(freeze_commit: str, contract_sha256: str) -> Mapping[str, object]:
    payload = contract()
    head, status = _git_state()
    if head != freeze_commit or status:
        raise PermissionError("E1-v3 evaluation requires its exact clean freeze commit")
    if sha(CONTRACT_PATH) != contract_sha256:
        raise PermissionError("E1-v3 evaluation contract authorization mismatch")
    protected_paths_absent()
    evaluation_outputs_absent()
    return payload


def execute_one_shot(freeze_commit: str, contract_sha256: str) -> Mapping[str, object]:
    with evaluation_singleton():
        contract_payload = authorize(freeze_commit, contract_sha256)
        manifest = verify_population_manifest_only()
        lock, representatives = verify_candidate_lock()
        backend = inspect_backend()
        boosters, model_artifacts = load_boosters(lock, representatives)
        claim = _claim_payload(freeze_commit, contract_payload, manifest, representatives, backend)
        claim_one_shot(claim)
        accessed = False
        try:
            publish_ledger_state(claim, "ACCESS_CLAIMED", accessed=True)
            accessed = True
            family_results, integrity = evaluate_stream(
                manifest, representatives, boosters, contract_payload
            )
            d0_gates = _mapping(family_results["D0"]["acceptance_gates"], "D0 gates")
            passed = d0_gates["all_pass"] is True
            comparisons = {
                family: {
                    "micro_recall_delta_vs_D0": _number(
                        _mapping(family_results[family]["metrics"], "metrics")[
                            "micro_incident_recall"
                        ],
                        "family recall",
                    )
                    - _number(
                        _mapping(family_results["D0"]["metrics"], "D0 metrics")[
                            "micro_incident_recall"
                        ],
                        "D0 recall",
                    ),
                    "false_alarm_rate_delta_vs_D0": _number(
                        _mapping(family_results[family]["metrics"], "metrics")[
                            "false_alarms_per_clean_campaign_day"
                        ],
                        "family false alarms",
                    )
                    - _number(
                        _mapping(family_results["D0"]["metrics"], "D0 metrics")[
                            "false_alarms_per_clean_campaign_day"
                        ],
                        "D0 false alarms",
                    ),
                }
                for family in FAMILIES
            }
            result: dict[str, object] = {
                "kind": "e1_v3_validation_result",
                "schema_version": "e1-v3-evaluation-v1",
                "status": "COMPLETE",
                "disposition": "PASS" if passed else "FAIL",
                "run_identity": claim["run_identity"],
                "evaluator": claim["evaluator"],
                "inputs": claim["inputs"],
                "population_integrity": integrity,
                "model_artifacts": model_artifacts,
                "feature_schema": _mapping(
                    _mapping(e1_v3.protocol()["feature_schema"], "feature schema"),
                    "feature schema",
                ),
                "backend": dict(backend),
                "family_results": family_results,
                "baseline_comparisons": comparisons,
                "confirmatory_primary": {
                    "family": "D0",
                    "candidate_identity": representatives["D0"]["candidate_identity"],
                    "gate_results": dict(d0_gates),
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
            result_hash = _atomic_new_json(RESULT_PATH, result, RESULT_SCHEMA_PATH)
            publish_ledger_state(claim, "COMPLETE", accessed=True, result_sha256=result_hash)
            return result
        except BaseException as error:
            try:
                publish_ledger_state(
                    claim,
                    "FAILED" if accessed else "INTERRUPTED",
                    accessed=accessed,
                    failure=error,
                )
            except (FileExistsError, PermissionError):
                pass
            raise


def verify_result() -> Mapping[str, object]:
    result = _mapping(load_json(RESULT_PATH), "E1-v3 result")
    _schema(RESULT_SCHEMA_PATH).validate(dict(result))
    claim = _mapping(load_json(LEDGER_PATH), "E1-v3 claim")
    accessed = _mapping(load_json(_terminal_path("accessed")), "E1-v3 accessed ledger")
    complete = _mapping(load_json(_terminal_path("complete")), "E1-v3 complete ledger")
    validator = _schema(LEDGER_SCHEMA_PATH)
    for payload in (claim, accessed, complete):
        validator.validate(dict(payload))
    expected_states = (
        (claim, "IN_PROGRESS", False, 0),
        (accessed, "ACCESS_CLAIMED", True, 1),
        (complete, "COMPLETE", True, 1),
    )
    for payload, state, touched, count in expected_states:
        if (
            payload["state"] != state
            or payload["validation_accessed"] is not touched
            or payload["validation_access_count"] != count
        ):
            raise ValueError("E1-v3 one-shot ledger transition mismatch")
    immutable = (
        "run_identity",
        "claimed_at",
        "evaluator",
        "inputs",
        "locked_representatives",
        "backend",
        "production_model_fits",
        "production_tuning_operations",
        "production_recalibrations",
        "production_candidate_reselections",
        "E10_accessed",
        "E11_accessed",
    )
    for field in immutable:
        if accessed[field] != claim[field] or complete[field] != claim[field]:
            raise ValueError(f"E1-v3 ledger changed immutable field {field}")
    if (
        result["run_identity"] != claim["run_identity"]
        or result["evaluator"] != claim["evaluator"]
        or result["inputs"] != claim["inputs"]
        or complete.get("result_sha256") != sha(RESULT_PATH)
    ):
        raise ValueError("E1-v3 terminal result/ledger binding mismatch")
    return {
        "status": "VERIFIED",
        "disposition": result["disposition"],
        "run_identity": result["run_identity"],
        "validation_access_count": 1,
        "claim_sha256": sha(LEDGER_PATH),
        "accessed_sha256": sha(_terminal_path("accessed")),
        "complete_sha256": sha(_terminal_path("complete")),
        "result_sha256": sha(RESULT_PATH),
        "population_manifest_sha256": sha(POPULATION_MANIFEST_PATH),
        "candidate_lock_sha256": sha(CANDIDATE_LOCK_PATH),
        "E10_accessed": False,
        "E11_accessed": False,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Frozen E1-v3 one-shot evaluator")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify-contract")
    evaluator = commands.add_parser("evaluate")
    evaluator.add_argument("--freeze-commit", required=True)
    evaluator.add_argument("--contract-sha256", required=True)
    evaluator.add_argument("--acknowledge-one-shot", action="store_true")
    commands.add_parser("verify-result")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    options = _parser().parse_args(argv)
    if options.command == "verify-contract":
        contract()
        verify_population_manifest_only()
        verify_candidate_lock()
        output: object = {
            "status": "FROZEN",
            "contract_sha256": sha(CONTRACT_PATH),
            "validation_records_opened": False,
        }
    elif options.command == "evaluate":
        if not options.acknowledge_one_shot:
            raise PermissionError("E1-v3 production evaluation requires one-shot acknowledgement")
        output = execute_one_shot(options.freeze_commit, options.contract_sha256)
    else:
        output = verify_result()
    print(json.dumps(output, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
