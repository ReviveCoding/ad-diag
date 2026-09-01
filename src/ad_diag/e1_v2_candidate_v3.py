from __future__ import annotations

import argparse
import itertools
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ad_diag import e1_v2_candidate as historical
from ad_diag.e1_v2 import canonical_hash
from ad_diag.util import ROOT, atomic_json, load_json, now, sha

PROTOCOL_PATH = ROOT / "artifacts/manifests/e1_v2_preregistration_v3.json"
SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_candidate_lock_schema_v3.json"
HISTORICAL_PROTOCOL_PATH = ROOT / "artifacts/manifests/e1_v2_preregistration_v2.json"
CACHE_ROOT = ROOT / "artifacts/cache/e1_v2_v3"
LOCK_PATH = CACHE_ROOT / "candidate_lock.json"
METRICS_PATH = CACHE_ROOT / "candidate_metrics.json"
MODEL_ROOT = CACHE_ROOT / "models"
PROTOCOL_VERSION = "e1-v2-preregistration-v3"
HISTORICAL_PROTOCOL_SHA256 = "6902d498befb2d8f24c6c1663f5ab6454a877b58564c6812a710abd5c5e9dd90"


@dataclass(frozen=True)
class CandidateSpec:
    identity: str
    detector: str
    parameters: Mapping[str, object]
    model_config_id: str | None


class Predictor(Protocol):
    def predict(self, data: object) -> object: ...


@dataclass(frozen=True)
class CalibrationCase:
    campaign_id: str
    actual: object
    seasonal: object
    onset: int
    severity: float
    archetype: str
    lower: object | None = None
    median: object | None = None
    upper: object | None = None
    features: object | None = None


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be an object")
    return value


def _sequence(value: object, label: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"{label} must be an array")
    return value


def _number(value: object, label: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{label} must be numeric")
    return float(value)


def _integer(value: object, label: str) -> int:
    value = _number(value, label)
    if not value.is_integer():
        raise ValueError(f"{label} must be integral")
    return int(value)


def load_protocol(path: Path = PROTOCOL_PATH) -> Mapping[str, object]:
    protocol = _mapping(load_json(path), "v3 protocol")
    if protocol.get("protocol_version") != PROTOCOL_VERSION or protocol.get("status") != "FROZEN":
        raise ValueError("v3 protocol identity or state is invalid")
    if sha(HISTORICAL_PROTOCOL_PATH) != HISTORICAL_PROTOCOL_SHA256:
        raise ValueError("historical v2 protocol changed")
    runner = _mapping(protocol["candidate_runner"], "candidate runner")
    if runner.get("source_sha256") != sha(Path(__file__)):
        raise ValueError("v3 runner source identity mismatch")
    schema = _mapping(protocol["candidate_lock_schema"], "candidate lock schema")
    if schema.get("sha256") != sha(SCHEMA_PATH):
        raise ValueError("v3 lock schema identity mismatch")
    return protocol


def authorize(freeze_commit: str, protocol_sha256: str) -> Mapping[str, object]:
    state = historical._git_state()
    if state["head"] != freeze_commit or not state["clean"]:
        raise PermissionError("v3 execution requires the exact clean authorized commit")
    if sha(PROTOCOL_PATH) != protocol_sha256:
        raise PermissionError("authorized v3 protocol hash mismatch")
    return load_protocol()


def _program(protocol: Mapping[str, object]) -> Mapping[str, object]:
    return _mapping(protocol["corrected_candidate_program"], "corrected candidate program")


def _grid(grid: Mapping[str, object]) -> list[dict[str, object]]:
    names = sorted(grid)
    values = [_sequence(grid[name], name) for name in names]
    return [dict(zip(names, row, strict=True)) for row in itertools.product(*values)]


def model_configurations(protocol: Mapping[str, object]) -> list[dict[str, object]]:
    budget = _mapping(_program(protocol)["compute_budget"], "compute budget")
    seeds = _sequence(_program(protocol)["model_seeds"], "model seeds")
    values = itertools.product(
        _sequence(budget["boosting_rounds"], "rounds"),
        _sequence(budget["learning_rate"], "rates"),
        _sequence(budget["num_leaves"], "leaves"),
    )
    result: list[dict[str, object]] = []
    for index, (rounds, rate, leaves) in enumerate(values):
        row: dict[str, object] = {
            "boosting_rounds": rounds,
            "learning_rate": rate,
            "num_leaves": leaves,
            "seed": seeds[index % len(seeds)],
        }
        row["identity"] = canonical_hash(row)
        result.append(row)
    if len(result) > _integer(budget["training_jobs_max"], "training job limit"):
        raise RuntimeError("corrected model configurations exceed the frozen budget")
    return result


def enumerate_candidate_specs(protocol: Mapping[str, object]) -> list[CandidateSpec]:
    families = _mapping(_program(protocol)["families"], "families")
    configs = model_configurations(protocol)
    result: list[CandidateSpec] = []
    for detector in ("D0", "D1", "D2", "D3", "D4", "D5"):
        family = _mapping(families[detector], detector)
        linked: Sequence[Mapping[str, object] | None] = (
            configs if detector in {"D2", "D3", "D4"} else [None]
        )
        for configuration in linked:
            model_id = None if configuration is None else str(configuration["identity"])
            for parameters in _grid(_mapping(family["grid"], f"{detector} grid")):
                identity = canonical_hash(
                    {"detector": detector, "parameters": parameters, "model_config_id": model_id}
                )
                result.append(CandidateSpec(identity, detector, parameters, model_id))
    if len(result) != len({row.identity for row in result}):
        raise RuntimeError("corrected candidate identity collision")
    expected = _integer(_program(protocol)["candidate_count"], "candidate count")
    if len(result) != expected:
        raise RuntimeError("corrected candidate count differs from the protocol")
    return result


def evaluate_candidate(spec: CandidateSpec, cases: Sequence[CalibrationCase]) -> dict[str, object]:
    import numpy as np
    import pandas as pd

    from ad_diag.detectors import (
        alarm_onsets,
        cusum_flags,
        ewma_flags,
        pelt_change_flags,
        persistent_flags,
        seasonal_residual_flags,
        two_sided_interval_violation,
    )

    records: list[dict[str, object]] = []
    for case in cases:
        actual = np.asarray(case.actual, float)
        seasonal = np.asarray(case.seasonal, float)
        started = time.perf_counter_ns()
        if spec.detector == "D0":
            flags = seasonal_residual_flags(
                actual,
                seasonal,
                _number(spec.parameters["ratio"], "ratio"),
                _integer(spec.parameters["window"], "window"),
            )
            flags = persistent_flags(flags, _integer(spec.parameters["consecutive"], "consecutive"))
        elif spec.detector == "D1":
            window = _integer(spec.parameters["window"], "window")
            series = pd.Series(actual)
            median = series.rolling(window, min_periods=window // 4).median().shift(1)
            mad = (
                series.rolling(window, min_periods=window // 4)
                .apply(lambda x: float(np.median(np.abs(x - np.median(x)))), raw=True)
                .shift(1)
            )
            flags = persistent_flags(
                actual
                < median.to_numpy()
                - _number(spec.parameters["multiplier"], "multiplier")
                * np.maximum(mad.to_numpy(), 1.0),
                _integer(spec.parameters["consecutive"], "consecutive"),
            )
        elif spec.detector == "D5":
            residual = (seasonal - actual) / np.maximum(seasonal, 1.0)
            flags = pelt_change_flags(
                residual,
                _number(spec.parameters["penalty"], "penalty"),
                _integer(spec.parameters["min_size"], "min_size"),
            )
        else:
            if case.lower is None or case.median is None or case.upper is None:
                raise ValueError("D2-D4 require q10/q50/q90 predictions")
            lower = np.asarray(case.lower, float)
            median = np.asarray(case.median, float)
            upper = np.asarray(case.upper, float)
            if spec.detector == "D2":
                flags = persistent_flags(
                    two_sided_interval_violation(actual, lower, upper),
                    _integer(spec.parameters["consecutive"], "consecutive"),
                )
            else:
                residual = (median - actual) / np.maximum(median - lower, 1.0)
                if spec.detector == "D3":
                    flags = cusum_flags(
                        residual,
                        _number(spec.parameters["drift"], "drift"),
                        _number(spec.parameters["threshold"], "threshold"),
                    )
                else:
                    flags = ewma_flags(
                        residual,
                        _number(spec.parameters["alpha"], "alpha"),
                        _number(spec.parameters["threshold"], "threshold"),
                    )
        latency_ms = (time.perf_counter_ns() - started) / 1e6
        alarms = alarm_onsets(flags)
        post = alarms[(alarms >= case.onset) & (alarms < case.onset + 96)]
        delay = int(post[0] - case.onset) if len(post) else None
        records.append(
            {
                "campaign_id": case.campaign_id,
                "fault_family": "UNDERDELIVERY_CALIBRATION",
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
    return metrics


def _base_cases(calibration: object) -> list[CalibrationCase]:
    import numpy as np
    import pandas as pd

    from ad_diag.digital_twin import trajectory_features

    if not isinstance(calibration, pd.DataFrame):
        raise TypeError("calibration partition must be a DataFrame")
    result: list[CalibrationCase] = []
    for index, (campaign_id, group) in enumerate(calibration.groupby("campaign_id", sort=True)):
        normal = group["impressions"].to_numpy(float)
        onset = 1344 + index % 24
        severity = float(0.30 + 0.012 * (index % 40))
        actual = normal.copy()
        actual[onset:] = np.floor(actual[onset:] * (1.0 - severity))
        features, valid = trajectory_features(group, actual)
        result.append(
            CalibrationCase(
                str(campaign_id),
                actual[valid],
                features[:, 2],
                onset - int(valid[0]),
                severity,
                str(group["campaign_archetype"].iloc[0]),
                features=features,
            )
        )
    return result


def _predicted_cases(
    cases: Sequence[CalibrationCase], boosters: Mapping[str, Predictor]
) -> list[CalibrationCase]:
    import numpy as np

    result: list[CalibrationCase] = []
    for case in cases:
        if case.features is None:
            raise RuntimeError("missing calibration feature cache")
        result.append(
            CalibrationCase(
                case.campaign_id,
                case.actual,
                case.seasonal,
                case.onset,
                case.severity,
                case.archetype,
                np.asarray(boosters["0.1"].predict(case.features), float),
                np.asarray(boosters["0.5"].predict(case.features), float),
                np.asarray(boosters["0.9"].predict(case.features), float),
                case.features,
            )
        )
    return result


def dry_run(freeze_commit: str, protocol_sha256: str) -> Mapping[str, object]:
    import pandas as pd

    protocol = authorize(freeze_commit, protocol_sha256)
    train = historical.load_partition("train")
    calibration = historical.load_partition("calibration")
    if not isinstance(train, pd.DataFrame) or not isinstance(calibration, pd.DataFrame):
        raise TypeError("candidate partitions must be DataFrames")
    train_identity = historical.partition_identity("train", train, protocol)
    calibration_identity = historical.partition_identity("calibration", calibration, protocol)
    if set(train["campaign_id"]) & set(calibration["campaign_id"]):
        raise ValueError("train/calibration campaign overlap")
    return {
        "status": "DRY_RUN_ONLY",
        "candidate_count": len(enumerate_candidate_specs(protocol)),
        "model_job_count": len(model_configurations(protocol)),
        "train_input": train_identity,
        "calibration_input": calibration_identity,
        "dev_accessed": False,
        "validation_accessed": False,
        "E10_accessed": False,
        "E11_accessed": False,
    }


def resume_bundle_decision(
    manifest: object, expected_identity: str, artifact_names: Sequence[str]
) -> str:
    if manifest is None:
        if artifact_names:
            raise RuntimeError("unmanifested v3 model artifacts")
        return "NEW"
    value = _mapping(manifest, "v3 model manifest")
    if value.get("identity") != expected_identity:
        raise RuntimeError("stale v3 model-bundle identity")
    if value.get("status") == "COMPLETE" and value.get("partial") is False:
        return "REUSE"
    if value.get("status") == "RUNNING":
        return "RESUME"
    raise RuntimeError("invalid v3 model-bundle completion state")


def execute_candidate_program(freeze_commit: str, protocol_sha256: str) -> Mapping[str, object]:
    """Execute only after a separate turn authorizes this exact v3 freeze."""
    import lightgbm as lgb

    protocol = authorize(freeze_commit, protocol_sha256)
    if LOCK_PATH.exists():
        raise RuntimeError("v3 candidate lock already exists and is immutable")
    dry = dry_run(freeze_commit, protocol_sha256)
    cuda, lightgbm_identity = historical._cuda_identity()
    train = historical.load_partition("train")
    calibration = historical.load_partition("calibration")
    seeds = [_integer(x, "seed") for x in _sequence(_program(protocol)["model_seeds"], "seeds")]
    x_train, y_train = historical.training_matrix("train", train, seeds[0])
    cases = _base_cases(calibration)
    specs = enumerate_candidate_specs(protocol)
    rows: list[dict[str, object]] = []
    for spec in specs:
        if spec.model_config_id is None:
            rows.append(
                {
                    "identity": spec.identity,
                    "detector": spec.detector,
                    "parameters": dict(spec.parameters),
                    "model_config_id": None,
                    "metrics": evaluate_candidate(spec, cases),
                }
            )
    dataset = lgb.Dataset(x_train, label=y_train, params={"max_bin": 63})
    model_hashes: dict[str, str] = {}
    for config in model_configurations(protocol):
        config_id = str(config["identity"])
        root = MODEL_ROOT / config_id
        boosters: dict[str, Predictor] = {}
        bundle_hashes: dict[str, str] = {}
        manifest_path = root / "manifest.json"
        bundle_identity = canonical_hash(
            {
                "freeze_commit": freeze_commit,
                "protocol_sha256": protocol_sha256,
                "runner_source_sha256": sha(Path(__file__)),
                "configuration": config,
                "quantiles": [0.1, 0.5, 0.9],
            }
        )
        existing = load_json(manifest_path)
        artifact_names = (
            [path.name for path in root.iterdir() if path.name != manifest_path.name]
            if root.exists()
            else []
        )
        decision = resume_bundle_decision(existing, bundle_identity, artifact_names)
        params = {
            "objective": "quantile",
            "device_type": "cuda",
            "gpu_device_id": 0,
            "num_gpu": 1,
            "num_threads": 4,
            "max_bin": 63,
            "num_leaves": _integer(config["num_leaves"], "leaves"),
            "learning_rate": _number(config["learning_rate"], "rate"),
            "seed": _integer(config["seed"], "seed"),
            "verbosity": -1,
        }
        if decision == "REUSE":
            existing_models = _mapping(
                _mapping(existing, "completed v3 bundle")["models"], "v3 model hashes"
            )
            expected_names = {"0.1", "0.5", "0.9"}
            if set(existing_models) != expected_names:
                raise RuntimeError("completed v3 bundle does not contain q10/q50/q90")
            from ad_diag.digital_twin import _booster_has_cuda_device_zero

            for quantile, digest in existing_models.items():
                path = root / f"q{quantile.replace('.', '_')}.txt"
                if not path.is_file() or sha(path) != digest:
                    raise RuntimeError("completed v3 model artifact is corrupt")
                booster = lgb.Booster(model_file=str(path))
                _booster_has_cuda_device_zero(booster)
                boosters[quantile] = booster
                relative = str(path.relative_to(ROOT)).replace("\\", "/")
                bundle_hashes[relative] = str(digest)
                model_hashes[relative] = str(digest)
        else:
            atomic_json(
                manifest_path,
                {
                    "kind": "e1_v2_v3_model_bundle",
                    "status": "RUNNING",
                    "partial": True,
                    "identity": bundle_identity,
                },
            )
            completed: dict[str, str] = {}
            for quantile_value in (0.1, 0.5, 0.9):
                booster = lgb.train(
                    {**params, "alpha": quantile_value},
                    dataset,
                    num_boost_round=_integer(config["boosting_rounds"], "rounds"),
                )
                from ad_diag.digital_twin import _booster_has_cuda_device_zero

                _booster_has_cuda_device_zero(booster)
                name = str(quantile_value)
                path = root / f"q{name.replace('.', '_')}.txt"
                value = historical._atomic_model(booster, path)
                boosters[name] = booster
                completed[name] = value
                relative = str(path.relative_to(ROOT)).replace("\\", "/")
                bundle_hashes[relative] = value
                model_hashes[relative] = value
            atomic_json(
                manifest_path,
                {
                    "kind": "e1_v2_v3_model_bundle",
                    "status": "COMPLETE",
                    "partial": False,
                    "identity": bundle_identity,
                    "models": completed,
                },
            )
        predicted = _predicted_cases(cases, boosters)
        for spec in specs:
            if spec.model_config_id == config_id:
                rows.append(
                    {
                        "identity": spec.identity,
                        "detector": spec.detector,
                        "parameters": dict(spec.parameters),
                        "model_config_id": config_id,
                        "model_configuration": dict(config),
                        "metrics": evaluate_candidate(spec, predicted),
                    }
                )
    rows.sort(key=lambda row: str(row["identity"]))
    if len(rows) != len(specs):
        raise RuntimeError("incomplete corrected candidate set")
    metrics = {
        "kind": "e1_v2_v3_candidate_metrics",
        "status": "COMPLETE",
        "partial": False,
        "freeze_commit": freeze_commit,
        "protocol_sha256": protocol_sha256,
        "runner_source_sha256": sha(Path(__file__)),
        "candidates": rows,
    }
    atomic_json(METRICS_PATH, metrics)
    selected = historical.select_candidate(rows, protocol)
    lock = {
        "kind": "e1_v2_v3_candidate_lock",
        "status": "COMPLETE",
        "partial": False,
        "successful_completion": True,
        "created_at": now(),
        "freeze_commit": freeze_commit,
        "protocol_identifier": protocol["protocol_identifier"],
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": protocol_sha256,
        "runner_source_sha256": sha(Path(__file__)),
        "candidate_lock_schema_sha256": sha(SCHEMA_PATH),
        "selected_candidate": selected,
        "candidate_metrics_sha256": sha(METRICS_PATH),
        "candidate_count": len(rows),
        "fitted_model_artifact_hashes": model_hashes,
        "train_input": dry["train_input"],
        "calibration_input": dry["calibration_input"],
        "cuda": cuda,
        "lightgbm": lightgbm_identity,
        "access_attestations": {
            "dev_accessed": False,
            "validation_accessed": False,
            "E10_accessed": False,
            "E11_accessed": False,
        },
    }
    validate_lock(lock, protocol)
    atomic_json(LOCK_PATH, lock)
    validate_lock(_mapping(load_json(LOCK_PATH), "published lock"), protocol)
    return lock


def validate_lock(lock: Mapping[str, object], protocol: Mapping[str, object]) -> None:
    schema = _mapping(load_json(SCHEMA_PATH), "schema")
    required = {str(x) for x in _sequence(schema["required"], "required")}
    if set(lock) != required:
        raise ValueError("v3 candidate lock fields differ from schema")
    if lock.get("status") != "COMPLETE" or lock.get("partial") is not False:
        raise ValueError("v3 candidate lock is not COMPLETE")
    if lock.get("protocol_sha256") != sha(PROTOCOL_PATH):
        raise ValueError("v3 lock protocol mismatch")
    if lock.get("runner_source_sha256") != sha(Path(__file__)):
        raise ValueError("v3 lock runner mismatch")
    if lock.get("candidate_lock_schema_sha256") != sha(SCHEMA_PATH):
        raise ValueError("v3 lock schema mismatch")
    access = _mapping(lock["access_attestations"], "access")
    if any(
        access.get(name) is not False
        for name in ("dev_accessed", "validation_accessed", "E10_accessed", "E11_accessed")
    ):
        raise PermissionError("v3 lock records prohibited access")
    if lock.get("candidate_count") != len(enumerate_candidate_specs(protocol)):
        raise ValueError("v3 lock candidate count mismatch")
    models = _mapping(lock["fitted_model_artifact_hashes"], "models")
    if len(models) != len(model_configurations(protocol)) * 3:
        raise ValueError("v3 lock model set must contain q10/q50/q90 only")
    for path, digest in models.items():
        target = ROOT / str(path)
        if not target.is_file() or sha(target) != digest:
            raise ValueError("v3 lock model artifact mismatch")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Corrected E1-v2 v3 candidate program")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify-amended-protocol")
    for name in ("dry-run", "execute", "verify-lock"):
        command = commands.add_parser(name)
        command.add_argument("--frozen-commit", required=True)
        command.add_argument("--protocol-sha256", required=True)
    return parser


def main(arguments: Sequence[str] | None = None) -> int:
    options = _parser().parse_args(arguments)
    if options.command == "verify-amended-protocol":
        result: object = {
            "status": "FROZEN",
            "protocol": load_protocol()["protocol_identifier"],
            "sha256": sha(PROTOCOL_PATH),
        }
    elif options.command == "dry-run":
        result = dry_run(options.frozen_commit, options.protocol_sha256)
    elif options.command == "execute":
        result = execute_candidate_program(options.frozen_commit, options.protocol_sha256)
    else:
        protocol = authorize(options.frozen_commit, options.protocol_sha256)
        result = _mapping(load_json(LOCK_PATH), "v3 candidate lock")
        validate_lock(result, protocol)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
