"""Prospectively frozen E1-v3 train/calibration tournament.

This module never resolves a development, validation, or final-data path.  Its
only data reader delegates to the role-guarded normal-twin reader for the
``train`` and ``calibration`` partitions.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from jsonschema import Draft202012Validator

from ad_diag import e1_v2_candidate as historical
from ad_diag import e1_v2_candidate_v3 as reference
from ad_diag.e1_v2 import canonical_hash
from ad_diag.util import ROOT, atomic_json, load_json, now, sha

PROTOCOL_IDENTIFIER = "ad-diag-e1-v3-preregistration-v1"
PROTOCOL_PATH = ROOT / "artifacts/manifests/e1_v3_preregistration.json"
PROTOCOL_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v3_preregistration_schema.json"
LOCK_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v3_candidate_lock_schema.json"
CACHE_ROOT = ROOT / "artifacts/cache/e1_v3"
CHECKPOINT_ROOT = CACHE_ROOT / "candidates"
MODEL_ROOT = CACHE_ROOT / "models"
RUN_PATH = CACHE_ROOT / "candidate_run.json"
METRICS_PATH = CACHE_ROOT / "candidate_metrics.json"
LOCK_PATH = CACHE_ROOT / "candidate_lock.json"
REQUIRED_GPU = "NVIDIA GeForce RTX 4090 Laptop GPU"
REQUIRED_LIGHTGBM_VERSION = "4.7.0"
REQUIRED_LIGHTGBM_LIBRARY_SHA256 = (
    "301c2199de0bc2d5e40dfd45bcdeb0241ff3a7c32a26dccc8835d368b4e42cb9"
)
ALLOWED_ROLES = frozenset({"train", "calibration"})


@dataclass(frozen=True)
class CandidateSpec:
    identity: str
    family: str
    parameters: Mapping[str, object]
    model_configuration_id: str | None


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be an object")
    return value


def _sequence(value: object, name: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be an array")
    return value


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    return float(value)


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return value


def protocol() -> Mapping[str, object]:
    payload = _mapping(load_json(PROTOCOL_PATH), "E1-v3 preregistration")
    schema = _mapping(load_json(PROTOCOL_SCHEMA_PATH), "E1-v3 preregistration schema")
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(dict(payload))
    if payload.get("protocol_identifier") != PROTOCOL_IDENTIFIER:
        raise ValueError("E1-v3 protocol identity mismatch")
    implementation = _mapping(payload["implementation"], "implementation")
    if implementation.get("runner_sha256") != sha(Path(__file__)):
        raise ValueError("E1-v3 runner source identity mismatch")
    if implementation.get("lock_schema_sha256") != sha(LOCK_SCHEMA_PATH):
        raise ValueError("E1-v3 lock schema identity mismatch")
    return payload


def guard_role(role: str) -> str:
    normalized = role.strip().lower()
    if normalized not in ALLOWED_ROLES:
        raise PermissionError("E1-v3 candidate execution permits train/calibration only")
    return normalized


def load_partition(role: str) -> object:
    return historical.load_partition(guard_role(role))


def _grid(grid: Mapping[str, object]) -> list[dict[str, object]]:
    names = sorted(grid)
    values = [_sequence(grid[name], f"grid {name}") for name in names]
    return [
        dict(zip(names, combination, strict=True)) for combination in itertools.product(*values)
    ]


def model_configurations(payload: Mapping[str, object] | None = None) -> list[dict[str, object]]:
    payload = protocol() if payload is None else payload
    program = _mapping(payload["candidate_program"], "candidate program")
    configurations = [
        dict(_mapping(item, "model configuration"))
        for item in _sequence(program["model_configurations"], "model configurations")
    ]
    for item in configurations:
        identity = canonical_hash(
            {name: value for name, value in item.items() if name != "identity"}
        )
        if item.get("identity") != identity:
            raise ValueError("E1-v3 model configuration identity mismatch")
    budget = _mapping(program["search_budget"], "search budget")
    if len(configurations) > _integer(budget["lightgbm_training_configurations_max"], "job cap"):
        raise ValueError("E1-v3 LightGBM search exceeds the frozen budget")
    return configurations


def enumerate_candidate_specs(
    payload: Mapping[str, object] | None = None,
) -> list[CandidateSpec]:
    payload = protocol() if payload is None else payload
    program = _mapping(payload["candidate_program"], "candidate program")
    families = _mapping(program["families"], "candidate families")
    configurations = model_configurations(payload)
    result: list[CandidateSpec] = []
    for family in sorted(families):
        contract = _mapping(families[family], family)
        linked: Sequence[Mapping[str, object] | None]
        linked = configurations if contract["requires_lightgbm"] else [None]
        for configuration in linked:
            model_id = None if configuration is None else str(configuration["identity"])
            for parameters in _grid(_mapping(contract["grid"], f"{family} grid")):
                identity = canonical_hash(
                    {"family": family, "parameters": parameters, "model_configuration_id": model_id}
                )
                result.append(CandidateSpec(identity, family, parameters, model_id))
    expected = _integer(program["candidate_count"], "candidate count")
    if len(result) != expected or len({item.identity for item in result}) != expected:
        raise ValueError("E1-v3 frozen candidate enumeration mismatch")
    return result


def _git_state() -> tuple[str, list[str]]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.splitlines()
    return head, status


def authorize(freeze_commit: str, protocol_sha256: str) -> Mapping[str, object]:
    payload = protocol()
    head, status = _git_state()
    if head != freeze_commit or status:
        raise PermissionError("E1-v3 execution requires the exact clean preregistration commit")
    if protocol_sha256 != sha(PROTOCOL_PATH):
        raise PermissionError("E1-v3 protocol hash authorization mismatch")
    if freeze_commit == payload["parent_commit"]:
        raise PermissionError("E1-v3 fitting may start only after the preregistration commit")
    return payload


def _partition_identity(
    role: str, frame: object, payload: Mapping[str, object]
) -> dict[str, object]:
    import pandas as pd

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("E1-v3 partition must be a DataFrame")
    role = guard_role(role)
    frozen = _mapping(_mapping(payload["inputs"], "inputs")[role], role)
    columns = [str(column) for column in frame.columns]
    digest = hashlib.sha256()
    digest.update(json.dumps(columns, separators=(",", ":")).encode())
    digest.update(pd.util.hash_pandas_object(frame[columns], index=False).values.tobytes())
    campaigns = sorted(frame["campaign_id"].astype(str).unique().tolist())
    actual = {
        "role": role,
        "rows": len(frame),
        "campaigns": len(campaigns),
        "campaign_ids_sha256": canonical_hash(campaigns),
        "partition_sha256": digest.hexdigest(),
    }
    if actual != dict(frozen):
        raise ValueError(f"E1-v3 {role} partition identity mismatch")
    return actual


def dry_run(freeze_commit: str, protocol_sha256: str) -> dict[str, object]:
    payload = authorize(freeze_commit, protocol_sha256)
    train = load_partition("train")
    calibration = load_partition("calibration")
    train_identity = _partition_identity("train", train, payload)
    calibration_identity = _partition_identity("calibration", calibration, payload)
    train_campaigns = set(train["campaign_id"].astype(str))  # type: ignore[index]
    calibration_campaigns = set(calibration["campaign_id"].astype(str))  # type: ignore[index]
    if train_campaigns & calibration_campaigns:
        raise ValueError("E1-v3 train/calibration campaign overlap")
    return {
        "status": "VERIFIED",
        "candidate_count": len(enumerate_candidate_specs(payload)),
        "train_input": train_identity,
        "calibration_input": calibration_identity,
        "campaign_overlap": 0,
        "validation_accessed": False,
        "E10_accessed": False,
        "E11_accessed": False,
    }


def inspect_backend() -> dict[str, object]:
    import lightgbm as lgb
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("E1-v3 requires CUDA device 0")
    name = torch.cuda.get_device_name(0)
    if name != REQUIRED_GPU or "Intel" in name:
        raise RuntimeError("E1-v3 GPU identity mismatch")
    library = Path(lgb.__file__).resolve().parent / "lib/lib_lightgbm.so"
    if (
        lgb.__version__ != REQUIRED_LIGHTGBM_VERSION
        or sha(library) != REQUIRED_LIGHTGBM_LIBRARY_SHA256
    ):
        raise RuntimeError("E1-v3 source-built LightGBM identity mismatch")
    return {
        "device_type": "cuda",
        "gpu_device_id": 0,
        "num_gpu": 1,
        "gpu_name": name,
        "torch_version": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "lightgbm_version": lgb.__version__,
        "lightgbm_library_sha256": sha(library),
    }


def _with_uncertainty(metrics: Mapping[str, object]) -> dict[str, object]:
    import math

    result = dict(metrics)
    records = [
        dict(_mapping(item, "case record"))
        for item in _sequence(result["case_records"], "case records")
    ]
    total = len(records)
    detected = sum(1 for item in records if bool(item["detected"]))
    proportion = detected / total
    z = 1.959963984540054
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    radius = (
        z
        * ((proportion * (1 - proportion) / total + z * z / (4 * total * total)) ** 0.5)
        / denominator
    )
    false_alarms = sum(_integer(item["pre_false_alarms"], "false alarms") for item in records)
    exposure = sum(_number(item["pre_days"], "pre-fault exposure") for item in records)
    poisson_upper = (false_alarms + z * math.sqrt(false_alarms + 1) + z * z / 2) / exposure
    severities = sorted(_number(item["severity"], "severity") for item in records)
    median_severity = severities[len(severities) // 2]
    slices = [
        [item for item in records if _number(item["severity"], "severity") <= median_severity],
        [item for item in records if _number(item["severity"], "severity") > median_severity],
    ]
    result["uncertainty"] = {
        "recall_wilson_lower_95": max(0.0, center - radius),
        "false_alarm_rate_upper_95": poisson_upper,
        "minimum_severity_slice_recall": min(
            sum(1 for item in group if bool(item["detected"])) / len(group) for group in slices
        ),
    }
    return result


def _evaluate_reference(
    spec: CandidateSpec, cases: Sequence[reference.CalibrationCase]
) -> dict[str, object]:
    mapped = reference.CandidateSpec(
        spec.identity, spec.family, spec.parameters, spec.model_configuration_id
    )
    return _with_uncertainty(reference.evaluate_candidate(mapped, cases))  # type: ignore[arg-type]


def _evaluate_variant(
    spec: CandidateSpec, cases: Sequence[reference.CalibrationCase]
) -> dict[str, object]:
    import time

    import numpy as np
    import pandas as pd

    from ad_diag.detectors import (
        alarm_onsets,
        cusum_flags,
        persistent_flags,
        seasonal_residual_flags,
        two_sided_interval_violation,
    )

    records: list[dict[str, object]] = []
    for case in cases:
        actual = np.asarray(case.actual, float)
        seasonal = np.asarray(case.seasonal, float)
        if case.lower is None or case.median is None or case.upper is None:
            raise ValueError(f"{spec.family} requires frozen q10/q50/q90 predictions")
        lower = np.asarray(case.lower, float)
        median = np.asarray(case.median, float)
        upper = np.asarray(case.upper, float)
        started = time.perf_counter_ns()
        if spec.family == "D6":
            scale = _number(spec.parameters["interval_scale"], "interval scale")
            widened_lower = median - scale * (median - lower)
            widened_upper = median + scale * (upper - median)
            flags = persistent_flags(
                two_sided_interval_violation(actual, widened_lower, widened_upper),
                _integer(spec.parameters["consecutive"], "consecutive"),
            )
        elif spec.family == "D7":
            seasonal_flags = persistent_flags(seasonal_residual_flags(actual, seasonal, 0.65, 8), 2)
            series = pd.Series(actual)
            rolling = series.rolling(96, min_periods=24).median().shift(1).to_numpy()
            mad = (
                series.rolling(96, min_periods=24)
                .apply(
                    lambda values: float(np.median(np.abs(values - np.median(values)))), raw=True
                )
                .shift(1)
                .to_numpy()
            )
            robust_flags = actual < rolling - 3.5 * np.maximum(mad, 1.0)
            interval_flags = two_sided_interval_violation(actual, lower, upper)
            residual = (median - actual) / np.maximum(median - lower, 1.0)
            cusum = cusum_flags(residual, 0.25, 5.0)
            votes = (
                seasonal_flags.astype(int)
                + robust_flags.astype(int)
                + interval_flags.astype(int)
                + cusum.astype(int)
            )
            flags = persistent_flags(
                votes >= _integer(spec.parameters["votes_required"], "votes required"),
                _integer(spec.parameters["consecutive"], "consecutive"),
            )
        else:
            raise ValueError("unknown E1-v3 variant family")
        latency_ms = (time.perf_counter_ns() - started) / 1e6
        alarms = alarm_onsets(flags)
        post = alarms[(alarms >= case.onset) & (alarms < case.onset + 96)]
        delay = int(post[0] - case.onset) if len(post) else None
        records.append(
            {
                "campaign_id": case.campaign_id,
                "fault_family": "TRAIN_SIDE_UNDERDELIVERY",
                "severity": case.severity,
                "campaign_archetype": case.archetype,
                "detected": delay is not None,
                "delay": delay,
                "onset_absolute_error_intervals": delay,
                "pre_false_alarms": int(np.sum(alarms < case.onset)),
                "pre_days": case.onset / 96,
                "latency_ms": latency_ms,
            }
        )
    metrics = historical._candidate_metrics(records)
    metrics["case_records"] = records
    metrics["onset_absolute_error_intervals"] = metrics["mean_detection_delay_intervals"]
    return _with_uncertainty(metrics)


def candidate_eligible(metrics: Mapping[str, object], payload: Mapping[str, object]) -> bool:
    gates = _mapping(payload["eligibility_gates"], "eligibility gates")
    uncertainty = _mapping(metrics["uncertainty"], "candidate uncertainty")
    delay = metrics.get("median_detection_delay_intervals")
    return bool(
        _number(metrics["event_recall"], "recall")
        >= _number(gates["event_recall_min"], "recall gate")
        and _number(metrics["false_alarms_per_campaign_day"], "false alarms")
        <= _number(gates["false_alarms_per_campaign_day_max"], "false-alarm gate")
        and delay is not None
        and _number(delay, "median delay")
        <= _number(gates["median_delay_intervals_max"], "delay gate")
        and _number(uncertainty["recall_wilson_lower_95"], "recall lower")
        >= _number(gates["recall_wilson_lower_95_min"], "recall lower gate")
        and _number(uncertainty["false_alarm_rate_upper_95"], "false-alarm upper")
        <= _number(gates["false_alarm_rate_upper_95_max"], "false-alarm upper gate")
        and _number(uncertainty["minimum_severity_slice_recall"], "slice recall")
        >= _number(gates["minimum_severity_slice_recall"], "slice gate")
    )


def selection_key(row: Mapping[str, object]) -> tuple[object, ...]:
    metrics = _mapping(row["metrics"], "candidate metrics")
    delay = metrics.get("median_detection_delay_intervals")
    mean_delay = metrics.get("mean_detection_delay_intervals")
    return (
        float("inf") if delay is None else _number(delay, "median delay"),
        float("inf") if mean_delay is None else _number(mean_delay, "mean delay"),
        _number(metrics["false_alarms_per_campaign_day"], "false alarms"),
        _number(metrics["p95_detector_latency_ms"], "latency"),
        str(row["identity"]),
    )


def fallback_key(row: Mapping[str, object]) -> tuple[object, ...]:
    metrics = _mapping(row["metrics"], "candidate metrics")
    return (
        -_number(metrics["event_recall"], "recall"),
        _number(metrics["false_alarms_per_campaign_day"], "false alarms"),
        *selection_key(row),
    )


def select_representatives(
    rows: Sequence[Mapping[str, object]], payload: Mapping[str, object]
) -> tuple[dict[str, dict[str, object]], dict[str, object]]:
    families = sorted(
        _mapping(_mapping(payload["candidate_program"], "program")["families"], "families")
    )
    representatives: dict[str, dict[str, object]] = {}
    selected_rows: list[Mapping[str, object]] = []
    for family in families:
        measured = [row for row in rows if row["family"] == family and row["status"] == "COMPLETE"]
        if not measured:
            representatives[family] = {"family": family, "status": "FAILED", "eligible": False}
            continue
        eligible = [
            row
            for row in measured
            if candidate_eligible(_mapping(row["metrics"], "metrics"), payload)
        ]
        selected = min(eligible, key=selection_key) if eligible else min(measured, key=fallback_key)
        selected_rows.append(selected)
        representatives[family] = {
            "family": family,
            "status": "COMPLETE",
            "eligible": bool(eligible),
            "candidate_identity": selected["identity"],
            "parameters": selected["parameters"],
            "model_configuration_id": selected["model_configuration_id"],
            "metrics_sha256": canonical_hash(selected["metrics"]),
            "selection": "eligible_lexicographic" if eligible else "ineligible_safest_fallback",
        }
    eligible_rows = [
        row
        for row in selected_rows
        if candidate_eligible(_mapping(row["metrics"], "metrics"), payload)
    ]
    pool = eligible_rows or selected_rows
    if not pool:
        raise RuntimeError("E1-v3 produced no completed candidate")
    selected_primary = min(pool, key=selection_key if eligible_rows else fallback_key)
    primary = dict(representatives[str(selected_primary["family"])])
    return representatives, primary


def _checkpoint(spec: CandidateSpec, payload: Mapping[str, object]) -> dict[str, object]:
    core = {
        "kind": "e1_v3_candidate_record",
        "identity": spec.identity,
        "family": spec.family,
        "parameters": dict(spec.parameters),
        "model_configuration_id": spec.model_configuration_id,
        **dict(payload),
    }
    base = {**core, "record_sha256": canonical_hash(core)}
    path = CHECKPOINT_ROOT / f"{spec.identity}.json"
    existing = load_json(path)
    if existing is not None:
        existing = dict(_mapping(existing, "candidate checkpoint"))
        digest = existing.pop("record_sha256", None)
        if digest != canonical_hash(existing) or existing != core:
            raise RuntimeError("E1-v3 candidate checkpoint identity mismatch")
        existing["record_sha256"] = digest
        return existing
    atomic_json(path, base)
    return base


def _atomic_model(booster: object, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    booster.save_model(str(temporary))  # type: ignore[attr-defined]
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha(path)


def _load_or_train_models(
    configuration: Mapping[str, object], train: object, protocol_sha256: str, freeze_commit: str
) -> tuple[dict[str, object], dict[str, str]]:
    import lightgbm as lgb

    configuration_id = str(configuration["identity"])
    root = MODEL_ROOT / configuration_id
    manifest_path = root / "manifest.json"
    bundle_identity = canonical_hash(
        {
            "configuration": configuration,
            "protocol_sha256": protocol_sha256,
            "freeze_commit": freeze_commit,
            "runner_sha256": sha(Path(__file__)),
        }
    )
    existing = load_json(manifest_path)
    if existing is not None and existing.get("status") == "COMPLETE":
        if existing.get("identity") != bundle_identity:
            raise RuntimeError("E1-v3 completed model bundle identity mismatch")
        models = _mapping(existing["models"], "model hashes")
        boosters: dict[str, object] = {}
        hashes: dict[str, str] = {}
        for quantile in ("0.1", "0.5", "0.9"):
            path = root / f"q{quantile.replace('.', '_')}.txt"
            if sha(path) != models[quantile]:
                raise RuntimeError("E1-v3 cached model hash mismatch")
            booster = lgb.Booster(model_file=str(path))
            from ad_diag.digital_twin import _booster_has_cuda_device_zero

            _booster_has_cuda_device_zero(booster)
            boosters[quantile] = booster
            hashes[str(path.relative_to(ROOT)).replace("\\", "/")] = str(models[quantile])
        return boosters, hashes

    atomic_json(
        manifest_path,
        {
            "kind": "e1_v3_model_bundle",
            "status": "RUNNING",
            "partial": True,
            "identity": bundle_identity,
        },
    )
    matrix, targets = historical.training_matrix(
        "train", train, _integer(configuration["seed"], "seed")
    )
    dataset = lgb.Dataset(matrix, label=targets, params={"max_bin": 63})
    parameters: dict[str, object] = {
        "objective": "quantile",
        "device_type": "cuda",
        "gpu_device_id": 0,
        "num_gpu": 1,
        "num_threads": 4,
        "max_bin": 63,
        "num_leaves": _integer(configuration["num_leaves"], "leaves"),
        "learning_rate": _number(configuration["learning_rate"], "learning rate"),
        "seed": _integer(configuration["seed"], "seed"),
        "feature_fraction_seed": _integer(configuration["seed"], "seed"),
        "bagging_seed": _integer(configuration["seed"], "seed"),
        "verbosity": -1,
    }
    boosters = {}
    model_names: dict[str, str] = {}
    hashes = {}
    for quantile_value in (0.1, 0.5, 0.9):
        name = str(quantile_value)
        path = root / f"q{name.replace('.', '_')}.txt"
        booster = lgb.train(
            {**parameters, "alpha": quantile_value},
            dataset,
            num_boost_round=_integer(configuration["boosting_rounds"], "boosting rounds"),
        )
        from ad_diag.digital_twin import _booster_has_cuda_device_zero

        _booster_has_cuda_device_zero(booster)
        digest = _atomic_model(booster, path)
        boosters[name] = booster
        model_names[name] = digest
        hashes[str(path.relative_to(ROOT)).replace("\\", "/")] = digest
    atomic_json(
        manifest_path,
        {
            "kind": "e1_v3_model_bundle",
            "status": "COMPLETE",
            "partial": False,
            "identity": bundle_identity,
            "models": model_names,
        },
    )
    return boosters, hashes


def execute(freeze_commit: str, protocol_sha256: str) -> Mapping[str, object]:
    payload = authorize(freeze_commit, protocol_sha256)
    if LOCK_PATH.exists():
        return verify_lock(freeze_commit, protocol_sha256)
    dry = dry_run(freeze_commit, protocol_sha256)
    backend = inspect_backend()
    run_identity = canonical_hash(
        {
            "freeze_commit": freeze_commit,
            "protocol_sha256": protocol_sha256,
            "runner_sha256": sha(Path(__file__)),
            "train_input": dry["train_input"],
            "calibration_input": dry["calibration_input"],
        }
    )
    atomic_json(
        RUN_PATH,
        {
            "kind": "e1_v3_candidate_run",
            "status": "RUNNING",
            "partial": True,
            "run_identity": run_identity,
            "started_at": now(),
        },
    )
    train = load_partition("train")
    calibration = load_partition("calibration")
    base_cases = reference._base_cases(calibration)
    configurations = model_configurations(payload)
    model_cases: dict[str, Sequence[reference.CalibrationCase]] = {}
    model_hashes: dict[str, str] = {}
    for configuration in configurations:
        boosters, hashes = _load_or_train_models(
            configuration, train, protocol_sha256, freeze_commit
        )
        model_cases[str(configuration["identity"])] = reference._predicted_cases(
            base_cases, boosters
        )
        model_hashes.update(hashes)
    rows: list[dict[str, object]] = []
    for spec in enumerate_candidate_specs(payload):
        cases = (
            base_cases
            if spec.model_configuration_id is None
            else model_cases[spec.model_configuration_id]
        )
        try:
            metrics = (
                _evaluate_reference(spec, cases)
                if spec.family in {"D0", "D1", "D2", "D3", "D4", "D5"}
                else _evaluate_variant(spec, cases)
            )
            row = _checkpoint(spec, {"status": "COMPLETE", "metrics": metrics})
        except Exception as error:
            row = _checkpoint(
                spec,
                {"status": "FAILED", "error_type": type(error).__name__, "error": str(error)},
            )
        rows.append(row)
    rows.sort(key=lambda item: str(item["identity"]))
    representatives, primary = select_representatives(rows, payload)
    metrics = {
        "kind": "e1_v3_candidate_metrics",
        "status": "COMPLETE",
        "partial": False,
        "run_identity": run_identity,
        "candidates": rows,
        "candidate_count": len(rows),
    }
    atomic_json(METRICS_PATH, metrics)
    lock = {
        "kind": "e1_v3_candidate_lock",
        "schema_version": "e1-v3-candidate-lock-v1",
        "status": "COMPLETE",
        "partial": False,
        "successful_completion": True,
        "created_at": now(),
        "preregistration_commit": freeze_commit,
        "protocol_identifier": PROTOCOL_IDENTIFIER,
        "protocol_sha256": protocol_sha256,
        "runner_sha256": sha(Path(__file__)),
        "lock_schema_sha256": sha(LOCK_SCHEMA_PATH),
        "run_identity": run_identity,
        "inputs": {"train": dry["train_input"], "calibration": dry["calibration_input"]},
        "campaign_overlap": 0,
        "candidate_count": len(rows),
        "candidate_metrics_sha256": sha(METRICS_PATH),
        "candidate_metrics_canonical_sha256": canonical_hash(rows),
        "family_representatives": representatives,
        "primary": primary,
        "model_artifacts": model_hashes,
        "backend": backend,
        "selection_rule": payload["selection_rule"],
        "eligibility_gates": payload["eligibility_gates"],
        "access_attestations": {
            "validation_accessed": False,
            "E10_accessed": False,
            "E11_accessed": False,
        },
    }
    Draft202012Validator(_mapping(load_json(LOCK_SCHEMA_PATH), "lock schema")).validate(lock)
    atomic_json(LOCK_PATH, lock)
    verified = verify_lock(freeze_commit, protocol_sha256)
    atomic_json(
        RUN_PATH,
        {
            "kind": "e1_v3_candidate_run",
            "status": "COMPLETE",
            "partial": False,
            "run_identity": run_identity,
            "candidate_lock_sha256": sha(LOCK_PATH),
            "completed_at": now(),
        },
    )
    return verified


def verify_lock(freeze_commit: str, protocol_sha256: str) -> Mapping[str, object]:
    payload = protocol()
    lock = _mapping(load_json(LOCK_PATH), "E1-v3 candidate lock")
    Draft202012Validator(_mapping(load_json(LOCK_SCHEMA_PATH), "lock schema")).validate(dict(lock))
    if (
        lock["preregistration_commit"] != freeze_commit
        or lock["protocol_sha256"] != protocol_sha256
    ):
        raise ValueError("E1-v3 lock authorization identity mismatch")
    if lock["runner_sha256"] != sha(Path(__file__)) or lock["lock_schema_sha256"] != sha(
        LOCK_SCHEMA_PATH
    ):
        raise ValueError("E1-v3 lock implementation identity mismatch")
    metrics = _mapping(load_json(METRICS_PATH), "E1-v3 candidate metrics")
    rows = _sequence(metrics["candidates"], "candidate rows")
    if (
        sha(METRICS_PATH) != lock["candidate_metrics_sha256"]
        or canonical_hash(rows) != lock["candidate_metrics_canonical_sha256"]
    ):
        raise ValueError("E1-v3 complete candidate metrics identity mismatch")
    if len(rows) != len(enumerate_candidate_specs(payload)):
        raise ValueError("E1-v3 candidate lock is incomplete")
    for relative, digest in _mapping(lock["model_artifacts"], "model artifacts").items():
        if sha(ROOT / str(relative)) != digest:
            raise ValueError("E1-v3 locked model artifact mismatch")
    return {
        "status": "VERIFIED",
        "candidate_lock_sha256": sha(LOCK_PATH),
        "candidate_count": len(rows),
        "primary_family": _mapping(lock["primary"], "primary")["family"],
        "validation_accessed": False,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prospective E1-v3 candidate program")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify-protocol")
    for name in ("dry-run", "execute", "verify-lock"):
        command = commands.add_parser(name)
        command.add_argument("--freeze-commit", required=True)
        command.add_argument("--protocol-sha256", required=True)
    return parser


def main() -> None:
    options = _parser().parse_args()
    if options.command == "verify-protocol":
        output: object = {"status": "FROZEN", "protocol_sha256": sha(PROTOCOL_PATH)}
        protocol()
    elif options.command == "dry-run":
        output = dry_run(options.freeze_commit, options.protocol_sha256)
    elif options.command == "execute":
        output = execute(options.freeze_commit, options.protocol_sha256)
    else:
        output = verify_lock(options.freeze_commit, options.protocol_sha256)
    print(json.dumps(output, sort_keys=True))


if __name__ == "__main__":
    main()
