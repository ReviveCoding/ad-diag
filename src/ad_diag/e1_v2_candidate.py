from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypedDict

from ad_diag.e1_v2 import canonical_hash
from ad_diag.util import ROOT, atomic_json, load_json, now, sha

PROTOCOL_PATH = ROOT / "artifacts/manifests/e1_v2_preregistration_v2.json"
V1_PROTOCOL_PATH = ROOT / "artifacts/manifests/e1_v2_preregistration.json"
LOCK_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_candidate_lock_schema_v2.json"
CACHE_ROOT = ROOT / "artifacts/cache/e1_v2"
LOCK_PATH = CACHE_ROOT / "candidate_lock.json"
RUN_MANIFEST_PATH = CACHE_ROOT / "candidate_run.json"
METRICS_PATH = CACHE_ROOT / "candidate_metrics.json"
MODEL_ROOT = CACHE_ROOT / "models"
TWIN_PATH = ROOT / "artifacts/telemetry/normal_twin.parquet"
TWIN_MANIFEST_PATH = ROOT / "artifacts/manifests/normal_twin.json"
PROTOCOL_VERSION = "e1-v2-preregistration-v2"
REQUIRED_GPU = "NVIDIA GeForce RTX 4090 Laptop GPU"
EXPECTED_LIGHTGBM_VERSION = "4.7.0"
EXPECTED_LIGHTGBM_LIBRARY_SHA256 = (
    "301c2199de0bc2d5e40dfd45bcdeb0241ff3a7c32a26dccc8835d368b4e42cb9"
)
ALLOWED_ROLES = frozenset({"train", "calibration"})
FORBIDDEN_ROLES = frozenset(
    {
        "dev",
        "development",
        "validation",
        "validation_v2",
        "final",
        "e10",
        "e11",
        "unscoped",
        "combined",
        "combined_cache",
    }
)


class GitState(TypedDict):
    head: str
    clean: bool


class Predictor(Protocol):
    def predict(self, data: object) -> object: ...


class SavablePredictor(Predictor, Protocol):
    def save_model(self, path: str) -> None: ...


@dataclass(frozen=True)
class CandidateSpec:
    identity: str
    detector: str
    parameters: Mapping[str, object]
    model_config_id: str | None


@dataclass(frozen=True)
class CalibrationCase:
    campaign_id: str
    actual: object
    seasonal: object
    onset: int
    severity: float
    lower: Mapping[str, object]
    median: object | None
    features: object | None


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
    number = _number(value, label)
    if not number.is_integer():
        raise ValueError(f"{label} must be an integer")
    return int(number)


def _git_state() -> GitState:
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.STDOUT
    ).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=no"],
        cwd=ROOT,
        text=True,
        stderr=subprocess.STDOUT,
    )
    return {"head": head, "clean": not status.strip()}


def guard_role(role: str) -> str:
    normalized = role.strip().lower()
    if normalized in FORBIDDEN_ROLES or normalized not in ALLOWED_ROLES:
        raise PermissionError(f"E1-v2 candidate runner rejects role before path resolution: {role}")
    return normalized


def partition_source(role: str, source_kind: str = "e0_twin_partition") -> tuple[Path, str]:
    normalized = guard_role(role)
    if source_kind != "e0_twin_partition":
        raise PermissionError("combined, cached, or unscoped candidate input is prohibited")
    return TWIN_PATH, normalized


def _scientific_block_hashes(protocol: Mapping[str, object]) -> Mapping[str, str]:
    names = (
        "acceptance_gates",
        "candidate_program",
        "candidate_lock_contract",
        "validation",
        "one_shot",
        "replacement_final",
        "previous_e1_v5",
    )
    return {name: canonical_hash(protocol[name]) for name in names}


def load_amended_protocol(path: Path = PROTOCOL_PATH) -> Mapping[str, object]:
    protocol = _mapping(load_json(path), "amended protocol")
    if (
        protocol.get("kind") != "e1_v2_preregistration_amendment"
        or protocol.get("protocol_version") != PROTOCOL_VERSION
        or protocol.get("status") != "FROZEN"
    ):
        raise ValueError("amended protocol identity or state is invalid")
    superseded = _mapping(protocol.get("superseded"), "superseded protocol")
    if superseded.get("freeze_commit") != "264735d9e2da7eaf98bf94afee1c3f1f4df2e0a8":
        raise ValueError("superseded freeze commit mismatch")
    if superseded.get("protocol_sha256") != (
        "a311bee4f10c45685dde9989a4386fee0d49ce5726b914b581226a77b748ab23"
    ):
        raise ValueError("superseded protocol hash mismatch")
    if sha(V1_PROTOCOL_PATH) != superseded["protocol_sha256"]:
        raise ValueError("historical v1 protocol changed")
    historical = _mapping(load_json(V1_PROTOCOL_PATH), "historical protocol")
    unchanged = _mapping(protocol.get("unchanged_scientific_fields"), "scientific hashes")
    actual_hashes = _scientific_block_hashes(historical)
    if dict(unchanged) != actual_hashes:
        raise ValueError("amendment changed or misidentified a frozen scientific field")
    runner = _mapping(protocol.get("candidate_runner"), "candidate runner")
    if runner.get("source_sha256") != sha(Path(__file__)):
        raise ValueError("candidate runner source identity mismatch")
    schema = _mapping(protocol.get("candidate_lock_schema"), "candidate lock schema")
    if schema.get("sha256") != sha(LOCK_SCHEMA_PATH):
        raise ValueError("candidate lock schema identity mismatch")
    return protocol


def _historical_protocol() -> Mapping[str, object]:
    return _mapping(load_json(V1_PROTOCOL_PATH), "historical protocol")


def _candidate_program() -> Mapping[str, object]:
    return _mapping(_historical_protocol()["candidate_program"], "candidate program")


def _acceptance_gates() -> Mapping[str, object]:
    return _mapping(_historical_protocol()["acceptance_gates"], "acceptance gates")


def authorize_freeze(
    freeze_commit: str,
    protocol_sha256: str,
    protocol_path: Path = PROTOCOL_PATH,
) -> Mapping[str, object]:
    state = _git_state()
    if state["head"] != freeze_commit or not state["clean"]:
        raise PermissionError("candidate execution requires the exact clean authorized commit")
    if sha(protocol_path) != protocol_sha256:
        raise PermissionError("authorized amended protocol hash mismatch")
    return load_amended_protocol(protocol_path)


def _grid_values(grid: Mapping[str, object]) -> list[dict[str, object]]:
    names = sorted(grid)
    values = [_sequence(grid[name], f"grid {name}") for name in names]
    return [
        dict(zip(names, combination, strict=True)) for combination in itertools.product(*values)
    ]


def model_configurations(protocol: Mapping[str, object]) -> list[dict[str, object]]:
    _ = protocol
    program = _candidate_program()
    budget = _mapping(program["compute_budget"], "compute budget")
    seeds = _sequence(program["lightgbm_model_seeds"], "model seeds")
    configurations: list[dict[str, object]] = []
    combinations = itertools.product(
        _sequence(budget["lightgbm_boosting_rounds"], "boosting rounds"),
        _sequence(budget["lightgbm_learning_rate"], "learning rate"),
        _sequence(budget["lightgbm_num_leaves"], "num leaves"),
    )
    for index, (rounds, rate, leaves) in enumerate(combinations):
        payload: dict[str, object] = {
            "boosting_rounds": rounds,
            "learning_rate": rate,
            "num_leaves": leaves,
            "seed": seeds[index % len(seeds)],
        }
        payload["identity"] = canonical_hash(payload)
        configurations.append(payload)
    maximum = _integer(budget["lightgbm_training_jobs_max"], "training job limit")
    if len(configurations) > maximum:
        raise RuntimeError("frozen LightGBM configuration count exceeds compute budget")
    return configurations


def enumerate_candidate_specs(protocol: Mapping[str, object]) -> list[CandidateSpec]:
    program = _candidate_program()
    families = _mapping(program["allowed_families"], "allowed families")
    configurations = model_configurations(protocol)
    specs: list[CandidateSpec] = []
    for detector in ("D0", "D1", "D2", "D3", "D4", "D5"):
        family = _mapping(families[detector], detector)
        parameters = _grid_values(_mapping(family["grid"], f"{detector} grid"))
        model_configs: Sequence[Mapping[str, object] | None] = (
            [None] if detector in {"D0", "D1"} else configurations
        )
        for model_config in model_configs:
            model_id = None if model_config is None else str(model_config["identity"])
            for parameter in parameters:
                identity = canonical_hash(
                    {"detector": detector, "parameters": parameter, "model_config_id": model_id}
                )
                specs.append(CandidateSpec(identity, detector, parameter, model_id))
    if len({spec.identity for spec in specs}) != len(specs):
        raise RuntimeError("candidate identity collision")
    return specs


def _candidate_metrics(records: Sequence[Mapping[str, object]]) -> dict[str, object]:
    import numpy as np

    delays: list[int] = []
    for record in records:
        if record["delay"] is not None:
            delays.append(_integer(record["delay"], "detection delay"))
    pre_days = sum(_number(record["pre_days"], "pre-days") for record in records)
    return {
        "event_recall": float(np.mean([bool(record["detected"]) for record in records])),
        "false_alarms_per_campaign_day": float(
            sum(_integer(record["pre_false_alarms"], "false alarms") for record in records)
            / pre_days
        ),
        "mean_detection_delay_intervals": float(np.mean(delays)) if delays else None,
        "median_detection_delay_intervals": float(np.median(delays)) if delays else None,
        "p95_detector_latency_ms": float(
            np.quantile([_number(record["latency_ms"], "latency") for record in records], 0.95)
        ),
        "events": len(records),
    }


def evaluate_candidate(spec: CandidateSpec, cases: Sequence[CalibrationCase]) -> dict[str, object]:
    import numpy as np
    import pandas as pd

    from ad_diag.detectors import (
        alarm_onsets,
        cusum_flags,
        ewma_flags,
        pelt_flags,
        persistent_flags,
        seasonal_residual_flags,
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
                ratio=_number(spec.parameters["ratio"], "D0 ratio"),
                window=_integer(spec.parameters["window"], "D0 window"),
            )
            flags = persistent_flags(
                flags, _integer(spec.parameters["consecutive"], "D0 consecutive")
            )
        elif spec.detector == "D1":
            window = _integer(spec.parameters["window"], "D1 window")
            median = pd.Series(actual).rolling(window, min_periods=window // 4).median().shift(1)
            mad = (
                pd.Series(actual)
                .rolling(window, min_periods=window // 4)
                .apply(
                    lambda values: float(np.median(np.abs(values - np.median(values)))), raw=True
                )
                .shift(1)
            )
            flags = persistent_flags(
                actual
                < median.to_numpy()
                - _number(spec.parameters["multiplier"], "D1 multiplier")
                * np.maximum(mad.to_numpy(), 1.0),
                _integer(spec.parameters["consecutive"], "D1 consecutive"),
            )
        else:
            quantile = str(spec.parameters.get("lower_quantile", 0.1))
            lower = np.asarray(case.lower[quantile], float)
            if case.median is None:
                raise ValueError("quantile-residual candidate is missing median predictions")
            median = np.asarray(case.median, float)
            residual = (median - actual) / np.maximum(median - lower, 1.0)
            residual_values = [float(value) for value in residual]
            if spec.detector == "D2":
                flags = persistent_flags(
                    actual < lower,
                    _integer(spec.parameters["consecutive"], "D2 consecutive"),
                )
            elif spec.detector == "D3":
                flags = cusum_flags(
                    residual_values,
                    drift=_number(spec.parameters["drift"], "D3 drift"),
                    threshold=_number(spec.parameters["threshold"], "D3 threshold"),
                )
            elif spec.detector == "D4":
                flags = ewma_flags(
                    residual_values,
                    alpha=_number(spec.parameters["alpha"], "D4 alpha"),
                    threshold=_number(spec.parameters["threshold"], "D4 threshold"),
                )
            else:
                flags = pelt_flags(
                    residual_values,
                    penalty=_number(spec.parameters["penalty"], "D5 penalty"),
                    min_size=_integer(spec.parameters["min_size"], "D5 min size"),
                )
        latency_ms = (time.perf_counter_ns() - started) / 1e6
        alarms = alarm_onsets(flags)
        post = alarms[(alarms >= case.onset) & (alarms < case.onset + 96)]
        delay = int(post[0] - case.onset) if len(post) else None
        records.append(
            {
                "detected": delay is not None,
                "delay": delay,
                "pre_false_alarms": int(np.sum(alarms < case.onset)),
                "pre_days": case.onset / 96,
                "latency_ms": latency_ms,
            }
        )
    return _candidate_metrics(records)


def select_candidate(
    candidate_rows: Sequence[Mapping[str, object]], protocol: Mapping[str, object]
) -> Mapping[str, object]:
    if not candidate_rows:
        raise ValueError("candidate selection requires measured calibration rows")
    acceptance = _acceptance_gates()

    def metric(row: Mapping[str, object], name: str) -> float | None:
        value = _mapping(row["metrics"], "candidate metrics").get(name)
        return None if value is None else _number(value, name)

    def eligible(row: Mapping[str, object]) -> bool:
        recall = metric(row, "event_recall")
        false_alarms = metric(row, "false_alarms_per_campaign_day")
        delay = metric(row, "median_detection_delay_intervals")
        return bool(
            recall is not None
            and recall >= _number(acceptance["event_recall_min"], "recall gate")
            and false_alarms is not None
            and false_alarms
            <= _number(acceptance["false_alarms_per_campaign_day_max"], "false alarm gate")
            and delay is not None
            and delay <= _number(acceptance["median_detection_delay_intervals_max"], "delay gate")
        )

    eligible_rows = [row for row in candidate_rows if eligible(row)]

    def eligible_key(row: Mapping[str, object]) -> tuple[float, float, float, float, str]:
        median_delay = metric(row, "median_detection_delay_intervals")
        mean_delay = metric(row, "mean_detection_delay_intervals")
        false_alarms = metric(row, "false_alarms_per_campaign_day")
        latency = metric(row, "p95_detector_latency_ms")
        return (
            median_delay if median_delay is not None else float("inf"),
            mean_delay if mean_delay is not None else float("inf"),
            false_alarms if false_alarms is not None else float("inf"),
            latency if latency is not None else float("inf"),
            str(row["identity"]),
        )

    if eligible_rows:
        return min(eligible_rows, key=eligible_key)
    false_alarm_max = _number(acceptance["false_alarms_per_campaign_day_max"], "false alarm gate")
    safe: list[Mapping[str, object]] = []
    for row in candidate_rows:
        recall = metric(row, "event_recall")
        false_alarms = metric(row, "false_alarms_per_campaign_day")
        if (
            recall is not None
            and recall > 0
            and false_alarms is not None
            and false_alarms <= false_alarm_max
        ):
            safe.append(row)
    nonzero = [row for row in candidate_rows if (metric(row, "event_recall") or 0.0) > 0]
    pool = safe or nonzero or list(candidate_rows)
    return min(
        pool,
        key=lambda row: (
            -(metric(row, "event_recall") or 0.0),
            *eligible_key(row),
        ),
    )


def _frame_hash(frame: object, columns: Sequence[str]) -> str:
    import pandas as pd

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("partition must be a DataFrame")
    digest = hashlib.sha256()
    digest.update(json.dumps(list(columns), separators=(",", ":")).encode())
    digest.update(pd.util.hash_pandas_object(frame[list(columns)], index=False).values.tobytes())
    return digest.hexdigest()


def load_partition(role: str, path: Path = TWIN_PATH) -> object:
    import pandas as pd

    normalized = guard_role(role)
    columns = [
        "timestamp",
        "campaign_id",
        "split",
        "campaign_archetype",
        "impressions",
        "ctr",
        "cvr",
        "remaining_budget",
    ]
    frame = pd.read_parquet(path, columns=columns, filters=[("split", "==", normalized)])
    if set(frame["split"].unique()) != {normalized}:
        raise PermissionError("partition reader returned a non-authorized role")
    return frame.sort_values(["campaign_id", "timestamp"]).reset_index(drop=True)


def partition_identity(
    role: str, frame: object, protocol: Mapping[str, object]
) -> dict[str, object]:
    import pandas as pd

    normalized = guard_role(role)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("partition must be a DataFrame")
    campaigns = sorted(frame["campaign_id"].astype(str).unique().tolist())
    inputs = _mapping(protocol["candidate_runner"], "candidate runner")
    expected = _mapping(inputs["inputs"], "runner inputs")
    expected_role = _mapping(expected[normalized], f"{normalized} input")
    campaign_hash = canonical_hash(campaigns)
    if campaign_hash != expected_role["campaign_ids_sha256"]:
        raise ValueError(f"{normalized} campaign hash mismatch")
    if len(campaigns) != _integer(expected_role["campaigns"], f"{normalized} campaigns"):
        raise ValueError(f"{normalized} campaign count mismatch")
    columns = [str(value) for value in frame.columns]
    return {
        "role": normalized,
        "source": str(TWIN_PATH.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": sha(TWIN_PATH),
        "rows": len(frame),
        "campaigns": len(campaigns),
        "campaign_ids_sha256": campaign_hash,
        "partition_sha256": _frame_hash(frame, columns),
        "columns": columns,
    }


def dry_run(
    freeze_commit: str,
    protocol_sha256: str,
    *,
    partition_loader: Callable[[str], object] = load_partition,
) -> Mapping[str, object]:
    protocol = authorize_freeze(freeze_commit, protocol_sha256)
    twin = _mapping(load_json(TWIN_MANIFEST_PATH), "normal twin manifest")
    runner = _mapping(protocol["candidate_runner"], "candidate runner")
    inputs = _mapping(runner["inputs"], "runner inputs")
    if twin.get("status") != "COMPLETE" or sha(TWIN_PATH) != inputs["twin_sha256"]:
        raise ValueError("normal twin input identity mismatch")
    train = partition_loader("train")
    calibration = partition_loader("calibration")
    train_identity = partition_identity("train", train, protocol)
    calibration_identity = partition_identity("calibration", calibration, protocol)
    import pandas as pd

    if not isinstance(train, pd.DataFrame) or not isinstance(calibration, pd.DataFrame):
        raise TypeError("partition loader returned a non-DataFrame")
    overlap = set(train["campaign_id"].astype(str)) & set(calibration["campaign_id"].astype(str))
    if overlap:
        raise ValueError("train and calibration campaigns overlap")
    specs = enumerate_candidate_specs(protocol)
    return {
        "status": "VALIDATED",
        "freeze_commit": freeze_commit,
        "protocol_sha256": protocol_sha256,
        "runner_source_sha256": sha(Path(__file__)),
        "train_input": train_identity,
        "calibration_input": calibration_identity,
        "campaign_overlap": 0,
        "candidate_count": len(specs),
        "model_job_count": len(model_configurations(protocol)),
        "validation_accessed": False,
        "dev_accessed": False,
        "E10_accessed": False,
        "E11_accessed": False,
    }


def _cuda_identity() -> tuple[dict[str, object], dict[str, object]]:
    import lightgbm as lgb
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("E1-v2 candidate runner requires CUDA")
    gpu = torch.cuda.get_device_name(0)
    if gpu != REQUIRED_GPU or "Intel" in gpu:
        raise RuntimeError(f"E1-v2 CUDA device mismatch: {gpu}")
    library = Path(lgb.__file__).resolve().parent / "lib/lib_lightgbm.so"
    if (
        lgb.__version__ != EXPECTED_LIGHTGBM_VERSION
        or sha(library) != EXPECTED_LIGHTGBM_LIBRARY_SHA256
    ):
        raise RuntimeError("LightGBM version or native CUDA library identity mismatch")
    return (
        {
            "available": True,
            "device": "cuda:0",
            "name": gpu,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        {
            "version": lgb.__version__,
            "device_type": "cuda",
            "gpu_device_id": 0,
            "num_gpu": 1,
            "num_threads": 4,
            "library_path": str(library),
            "library_sha256": sha(library),
        },
    )


def _atomic_model(booster: SavablePredictor, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    booster.save_model(str(temporary))
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha(path)


def _base_cases(calibration: object) -> list[CalibrationCase]:
    import numpy as np
    import pandas as pd

    from ad_diag.digital_twin import trajectory_features

    if not isinstance(calibration, pd.DataFrame):
        raise TypeError("calibration partition must be a DataFrame")
    cases: list[CalibrationCase] = []
    for event_index, (campaign_id, group) in enumerate(
        calibration.groupby("campaign_id", sort=True)
    ):
        normal = group["impressions"].to_numpy(float)
        onset = 1344 + event_index % 24
        severity = float(0.30 + 0.012 * (event_index % 40))
        observed = normal.copy()
        observed[onset:] = np.floor(observed[onset:] * (1.0 - severity))
        features, valid_index = trajectory_features(group, observed)
        cases.append(
            CalibrationCase(
                str(campaign_id),
                observed[valid_index],
                features[:, 2],
                onset - int(valid_index[0]),
                severity,
                {},
                None,
                features,
            )
        )
    return cases


def _train_matrix(train: object, seed: int) -> tuple[object, object]:
    import numpy as np
    import pandas as pd

    from ad_diag.digital_twin import trajectory_features

    if not isinstance(train, pd.DataFrame):
        raise TypeError("train partition must be a DataFrame")
    features: list[object] = []
    targets: list[object] = []
    for _, group in train.groupby("campaign_id", sort=True):
        matrix, valid_index = trajectory_features(group)
        features.append(matrix)
        targets.append(group["impressions"].to_numpy(np.float32)[valid_index])
    x_train = np.concatenate(features)
    y_train = np.concatenate(targets)
    if len(x_train) > 240_000:
        rng = np.random.Generator(np.random.PCG64(seed))
        chosen = rng.choice(len(x_train), 240_000, replace=False)
        x_train, y_train = x_train[chosen], y_train[chosen]
    return x_train, y_train


def training_matrix(role: str, frame: object, seed: int) -> tuple[object, object]:
    if guard_role(role) != "train":
        raise PermissionError("model fitting is restricted to train")
    return _train_matrix(frame, seed)


def calibration_cases(role: str, frame: object) -> list[CalibrationCase]:
    if guard_role(role) != "calibration":
        raise PermissionError("candidate measurement and selection are restricted to calibration")
    return _base_cases(frame)


def validate_lock_payload(lock: Mapping[str, object], protocol: Mapping[str, object]) -> None:
    schema = _mapping(load_json(LOCK_SCHEMA_PATH), "candidate lock schema")
    required = {str(value) for value in _sequence(schema["required"], "schema required")}
    missing = required - set(lock)
    if missing:
        raise ValueError(f"candidate lock is missing fields: {sorted(missing)}")
    if set(lock) != required:
        raise ValueError("candidate lock contains fields outside the versioned schema")
    if lock.get("kind") != "e1_v2_candidate_lock" or lock.get("status") != "COMPLETE":
        raise ValueError("candidate lock is not COMPLETE")
    if lock.get("partial") is not False or lock.get("successful_completion") is not True:
        raise ValueError("candidate lock completion markers are invalid")
    if not isinstance(lock.get("created_at"), str) or not lock["created_at"]:
        raise ValueError("candidate lock creation timestamp is missing")
    freeze_commit = lock.get("freeze_commit")
    if (
        not isinstance(freeze_commit, str)
        or len(freeze_commit) != 40
        or any(value not in "0123456789abcdef" for value in freeze_commit)
    ):
        raise ValueError("candidate lock freeze commit is invalid")
    if lock.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("candidate lock protocol version mismatch")
    if lock.get("protocol_identifier") != protocol.get("protocol_identifier"):
        raise ValueError("candidate lock protocol identifier mismatch")
    if lock.get("protocol_sha256") != sha(PROTOCOL_PATH):
        raise ValueError("candidate lock protocol hash mismatch")
    if lock.get("runner_source_sha256") != sha(Path(__file__)):
        raise ValueError("candidate lock runner identity mismatch")
    if lock.get("candidate_lock_schema_sha256") != sha(LOCK_SCHEMA_PATH):
        raise ValueError("candidate lock schema hash mismatch")
    access = _mapping(lock["access_attestations"], "access attestations")
    for name in ("validation_accessed", "dev_accessed", "E10_accessed", "E11_accessed"):
        if access.get(name) is not False:
            raise PermissionError(f"candidate lock reports prohibited access: {name}")
    isolation = _mapping(lock["campaign_isolation"], "campaign isolation")
    if isolation.get("overlap") != 0 or isolation.get("campaign_disjoint") is not True:
        raise ValueError("candidate lock reports campaign overlap")
    runner = _mapping(protocol["candidate_runner"], "candidate runner")
    frozen_inputs = _mapping(runner["inputs"], "frozen inputs")
    for role in ("train", "calibration"):
        actual = _mapping(lock[f"{role}_input"], f"{role} input")
        expected = _mapping(frozen_inputs[role], f"frozen {role} input")
        required_input = {
            "role": role,
            "source_sha256": frozen_inputs["twin_sha256"],
            "campaigns": expected["campaigns"],
            "campaign_ids_sha256": expected["campaign_ids_sha256"],
        }
        if any(actual.get(name) != value for name, value in required_input.items()):
            raise ValueError(f"candidate lock {role} input identity mismatch")
        partition_hash = actual.get("partition_sha256")
        if not isinstance(partition_hash, str) or len(partition_hash) != 64:
            raise ValueError(f"candidate lock {role} partition hash is invalid")
    detector = lock.get("selected_detector")
    program = _candidate_program()
    families = _mapping(program["allowed_families"], "allowed families")
    if not isinstance(detector, str) or detector not in families:
        raise ValueError("candidate lock detector is outside the frozen program")
    family = _mapping(families[detector], str(detector))
    grid = _mapping(family["grid"], "selected detector grid")
    parameters = _mapping(lock["parameters"], "selected parameters")
    if set(parameters) != set(grid):
        raise ValueError("candidate lock parameter names differ from the frozen grid")
    for name, value in parameters.items():
        if value not in _sequence(grid[name], f"grid {name}"):
            raise ValueError(f"candidate lock parameter is outside the grid: {name}")
    model_configuration_value = lock["selected_model_configuration"]
    model_configuration = (
        None
        if model_configuration_value is None
        else _mapping(model_configuration_value, "selected model configuration")
    )
    model_config_id = None if model_configuration is None else model_configuration.get("identity")
    expected_candidate_identity = canonical_hash(
        {
            "detector": detector,
            "parameters": dict(parameters),
            "model_config_id": model_config_id,
        }
    )
    if lock.get("selected_candidate_identity") != expected_candidate_identity:
        raise ValueError("selected candidate identity mismatch")
    if detector in {"D0", "D1"} and model_configuration is not None:
        raise ValueError("non-LightGBM candidate unexpectedly records a model configuration")
    if detector in {"D2", "D3", "D4", "D5"} and (
        model_configuration is None or model_configuration not in model_configurations(protocol)
    ):
        raise ValueError("selected model configuration is outside the frozen program")
    if lock.get("search_space_sha256") != canonical_hash(families):
        raise ValueError("candidate lock search-space hash mismatch")
    if lock.get("feature_schema_sha256") != canonical_hash(program["features"]):
        raise ValueError("candidate lock feature schema hash mismatch")
    if lock.get("selection_rule_identity") != canonical_hash(program["model_selection"]):
        raise ValueError("candidate lock selection-rule identity mismatch")
    expected_seeds = list(_sequence(program["lightgbm_model_seeds"], "model seeds"))
    if list(_sequence(lock["model_seeds"], "lock model seeds")) != expected_seeds:
        raise ValueError("candidate lock model seeds differ from the frozen program")
    models = _mapping(lock["fitted_model_artifact_hashes"], "fitted models")
    expected_model_paths = {
        f"artifacts/cache/e1_v2/models/{configuration['identity']}/q{str(quantile).replace('.', '_')}.txt"
        for configuration in model_configurations(protocol)
        for quantile in (0.05, 0.1, 0.15, 0.5)
    }
    if set(models) != expected_model_paths:
        raise ValueError("candidate lock fitted-model set differs from the frozen program")
    for path_text, expected_hash in models.items():
        path = ROOT / path_text
        if not isinstance(expected_hash, str) or not path.is_file() or sha(path) != expected_hash:
            raise ValueError(f"candidate model hash mismatch: {path_text}")
    complete_metrics = _mapping(lock["complete_candidate_metrics"], "complete metrics")
    if complete_metrics.get("candidate_count") != len(enumerate_candidate_specs(protocol)):
        raise ValueError("complete candidate metric count mismatch")
    metrics_path_value = complete_metrics.get("path")
    metrics_hash = complete_metrics.get("sha256")
    if not isinstance(metrics_path_value, str) or not isinstance(metrics_hash, str):
        raise TypeError("complete candidate metrics identity is missing")
    metrics_path = ROOT / metrics_path_value
    if not metrics_path.is_file() or sha(metrics_path) != metrics_hash:
        raise ValueError("complete candidate metrics hash mismatch")
    cuda = _mapping(lock["cuda"], "CUDA identity")
    if (
        cuda.get("available") is not True
        or cuda.get("device") != "cuda:0"
        or cuda.get("name") != REQUIRED_GPU
    ):
        raise ValueError("candidate lock CUDA identity mismatch")
    lightgbm = _mapping(lock["lightgbm"], "LightGBM identity")
    expected_backend = {
        "version": EXPECTED_LIGHTGBM_VERSION,
        "device_type": "cuda",
        "gpu_device_id": 0,
        "num_gpu": 1,
        "num_threads": 4,
        "library_sha256": EXPECTED_LIGHTGBM_LIBRARY_SHA256,
    }
    if any(lightgbm.get(name) != value for name, value in expected_backend.items()):
        raise ValueError("candidate lock LightGBM identity mismatch")
    budget = _mapping(lock["compute_budget"], "compute budget evidence")
    maximum = _integer(
        _mapping(program["compute_budget"], "frozen compute budget")["lightgbm_training_jobs_max"],
        "model job limit",
    )
    if _integer(budget.get("model_job_count"), "model job count") != len(
        model_configurations(protocol)
    ):
        raise ValueError("candidate lock model-job count mismatch")
    if _integer(budget.get("model_job_count"), "model job count") > maximum:
        raise ValueError("candidate lock exceeds the frozen compute budget")
    if budget.get("gpu_heavy_processes") != 1:
        raise ValueError("candidate lock GPU concurrency differs from the frozen budget")


def write_candidate_lock(
    path: Path, payload: Mapping[str, object], protocol: Mapping[str, object]
) -> None:
    validate_lock_payload(payload, protocol)
    if path.exists():
        raise RuntimeError("candidate lock already exists and is immutable")
    atomic_json(path, dict(payload))
    published = _mapping(load_json(path), "published candidate lock")
    validate_lock_payload(published, protocol)


def resume_decision(
    existing_manifest: object, expected_identity: str, artifact_names: Sequence[str]
) -> str:
    if existing_manifest is None:
        if artifact_names:
            raise RuntimeError("unmanifested stale artifacts")
        return "NEW"
    manifest = _mapping(existing_manifest, "resume manifest")
    if manifest.get("identity") != expected_identity:
        raise RuntimeError("stale or incompatible artifact identity")
    if manifest.get("status") == "COMPLETE":
        return "REUSE"
    if manifest.get("status") == "RUNNING":
        return "RESUME"
    raise RuntimeError("unknown partial artifact state")


def execute_candidate_program(freeze_commit: str, protocol_sha256: str) -> Mapping[str, object]:
    # This function is intentionally not invoked during the amendment turn.
    protocol = authorize_freeze(freeze_commit, protocol_sha256)
    dry = dry_run(freeze_commit, protocol_sha256)
    run_identity = canonical_hash(
        {
            "freeze_commit": freeze_commit,
            "protocol_sha256": protocol_sha256,
            "runner_source_sha256": sha(Path(__file__)),
            "train_input": dry["train_input"],
            "calibration_input": dry["calibration_input"],
        }
    )
    existing_run = load_json(RUN_MANIFEST_PATH)
    if isinstance(existing_run, Mapping):
        if existing_run.get("identity") != run_identity:
            raise RuntimeError("stale or incompatible candidate run manifest")
        if existing_run.get("status") == "COMPLETE":
            return verify_candidate_lock(freeze_commit, protocol_sha256)
    atomic_json(
        RUN_MANIFEST_PATH,
        {
            "kind": "e1_v2_candidate_run",
            "status": "RUNNING",
            "partial": True,
            "identity": run_identity,
            "started_at": now(),
        },
    )
    train = load_partition("train")
    calibration = load_partition("calibration")
    cuda, lightgbm_identity = _cuda_identity()
    program = _candidate_program()
    model_seeds = [
        _integer(value, "model seed")
        for value in _sequence(program["lightgbm_model_seeds"], "model seeds")
    ]
    x_train, y_train = training_matrix("train", train, model_seeds[0])
    base_cases = calibration_cases("calibration", calibration)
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
                    "metrics": evaluate_candidate(spec, base_cases),
                }
            )
    # LightGBM model-bundle execution is implemented as an isolated helper so each
    # configuration can checkpoint atomically and resume by identity.
    model_hashes, model_rows = _execute_model_configurations(
        protocol, specs, x_train, y_train, base_cases, freeze_commit, protocol_sha256
    )
    rows.extend(model_rows)
    rows.sort(key=lambda row: str(row["identity"]))
    metrics_payload = {
        "kind": "e1_v2_candidate_metrics",
        "status": "COMPLETE",
        "partial": False,
        "freeze_commit": freeze_commit,
        "protocol_sha256": protocol_sha256,
        "runner_source_sha256": sha(Path(__file__)),
        "candidates": rows,
    }
    atomic_json(METRICS_PATH, metrics_payload)
    selected = select_candidate(rows, protocol)
    selected_metrics = _mapping(selected["metrics"], "selected metrics")
    selected_parameters = _mapping(selected["parameters"], "selected parameters")
    schema_hash = sha(LOCK_SCHEMA_PATH)
    lock = {
        "kind": "e1_v2_candidate_lock",
        "status": "COMPLETE",
        "partial": False,
        "successful_completion": True,
        "created_at": now(),
        "freeze_commit": freeze_commit,
        "protocol_identifier": protocol["protocol_identifier"],
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": protocol_sha256,
        "runner_source_sha256": sha(Path(__file__)),
        "candidate_lock_schema_sha256": schema_hash,
        "search_space_sha256": canonical_hash(program["allowed_families"]),
        "train_input": dry["train_input"],
        "calibration_input": dry["calibration_input"],
        "campaign_isolation": {"overlap": 0, "campaign_disjoint": True},
        "selected_candidate_identity": selected["identity"],
        "selected_detector": selected["detector"],
        "selected_model_configuration": selected.get("model_configuration"),
        "parameters": dict(selected_parameters),
        "model_seeds": model_seeds,
        "feature_schema_sha256": canonical_hash(program["features"]),
        "fitted_model_artifact_hashes": model_hashes,
        "calibration_metrics": dict(selected_metrics),
        "complete_candidate_metrics": {
            "path": str(METRICS_PATH.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha(METRICS_PATH),
            "candidate_count": len(rows),
        },
        "selection_rule_identity": canonical_hash(program["model_selection"]),
        "cuda": cuda,
        "lightgbm": lightgbm_identity,
        "compute_budget": {
            "candidate_count": len(rows),
            "model_job_count": len(model_configurations(protocol)),
            "model_job_limit": _mapping(program["compute_budget"], "budget")[
                "lightgbm_training_jobs_max"
            ],
            "gpu_heavy_processes": 1,
        },
        "access_attestations": {
            "validation_accessed": False,
            "dev_accessed": False,
            "E10_accessed": False,
            "E11_accessed": False,
        },
    }
    write_candidate_lock(LOCK_PATH, lock, protocol)
    atomic_json(
        RUN_MANIFEST_PATH,
        {
            "kind": "e1_v2_candidate_run",
            "status": "COMPLETE",
            "partial": False,
            "identity": run_identity,
            "candidate_lock_sha256": sha(LOCK_PATH),
            "completed_at": now(),
        },
    )
    return lock


def _execute_model_configurations(
    protocol: Mapping[str, object],
    specs: Sequence[CandidateSpec],
    x_train: object,
    y_train: object,
    base_cases: Sequence[CalibrationCase],
    freeze_commit: str,
    protocol_sha256: str,
) -> tuple[dict[str, str], list[dict[str, object]]]:
    import lightgbm as lgb
    import numpy as np

    from ad_diag.digital_twin import _booster_has_cuda_device_zero

    configurations = model_configurations(protocol)
    all_hashes: dict[str, str] = {}
    rows: list[dict[str, object]] = []
    dataset = lgb.Dataset(x_train, label=y_train, params={"max_bin": 63})
    for configuration in configurations:
        config_id = str(configuration["identity"])
        config_root = MODEL_ROOT / config_id
        manifest_path = config_root / "manifest.json"
        identity = canonical_hash(
            {
                "freeze_commit": freeze_commit,
                "protocol_sha256": protocol_sha256,
                "runner_source_sha256": sha(Path(__file__)),
                "configuration": configuration,
            }
        )
        existing = load_json(manifest_path)
        artifact_names = (
            [path.name for path in config_root.iterdir() if path.name != manifest_path.name]
            if config_root.exists()
            else []
        )
        decision = resume_decision(existing, identity, artifact_names)
        boosters: dict[str, Predictor] = {}
        hashes: dict[str, str] = {}
        if decision == "REUSE":
            existing_mapping = _mapping(existing, "completed model manifest")
            existing_models = _mapping(existing_mapping["models"], "model hashes")
            for quantile, hash_value in existing_models.items():
                path = config_root / f"q{quantile.replace('.', '_')}.txt"
                if not path.is_file() or sha(path) != hash_value:
                    raise RuntimeError("completed model artifact is corrupt")
                booster = lgb.Booster(model_file=str(path))
                _booster_has_cuda_device_zero(booster)
                boosters[quantile] = booster
                hashes[str(path.relative_to(ROOT)).replace("\\", "/")] = str(hash_value)
        else:
            atomic_json(
                manifest_path,
                {"kind": "e1_v2_model_bundle", "status": "RUNNING", "identity": identity},
            )
            params = {
                "objective": "quantile",
                "device_type": "cuda",
                "gpu_device_id": 0,
                "num_gpu": 1,
                "num_threads": 4,
                "max_bin": 63,
                "num_leaves": _integer(configuration["num_leaves"], "num leaves"),
                "learning_rate": _number(configuration["learning_rate"], "learning rate"),
                "seed": _integer(configuration["seed"], "seed"),
                "feature_fraction_seed": _integer(configuration["seed"], "seed"),
                "bagging_seed": _integer(configuration["seed"], "seed"),
                "verbosity": -1,
            }
            model_manifest: dict[str, str] = {}
            for quantile_value in (0.05, 0.1, 0.15, 0.5):
                booster = lgb.train(
                    {**params, "alpha": quantile_value},
                    dataset,
                    num_boost_round=_integer(configuration["boosting_rounds"], "rounds"),
                )
                _booster_has_cuda_device_zero(booster)
                quantile_name = str(quantile_value)
                path = config_root / f"q{quantile_name.replace('.', '_')}.txt"
                model_hash = _atomic_model(booster, path)
                boosters[quantile_name] = booster
                model_manifest[quantile_name] = model_hash
                hashes[str(path.relative_to(ROOT)).replace("\\", "/")] = model_hash
            atomic_json(
                manifest_path,
                {
                    "kind": "e1_v2_model_bundle",
                    "status": "COMPLETE",
                    "partial": False,
                    "identity": identity,
                    "models": model_manifest,
                },
            )
        all_hashes.update(hashes)
        model_cases = _prediction_cases(base_cases, boosters=boosters)
        for spec in specs:
            if spec.model_config_id == config_id:
                rows.append(
                    {
                        "identity": spec.identity,
                        "detector": spec.detector,
                        "parameters": dict(spec.parameters),
                        "model_config_id": config_id,
                        "model_configuration": dict(configuration),
                        "metrics": evaluate_candidate(spec, model_cases),
                    }
                )
        del boosters
        _ = np.asarray([0], dtype=np.int8)
    return all_hashes, rows


def _prediction_cases(
    base_cases: Sequence[CalibrationCase],
    boosters: Mapping[str, Predictor],
) -> list[CalibrationCase]:
    import numpy as np

    cases: list[CalibrationCase] = []
    for case in base_cases:
        features = case.features
        if features is None:
            raise RuntimeError("calibration feature cache is missing")
        lower = {
            quantile: np.asarray(boosters[quantile].predict(features), float)
            for quantile in ("0.05", "0.1", "0.15")
        }
        cases.append(
            CalibrationCase(
                case.campaign_id,
                case.actual,
                case.seasonal,
                case.onset,
                case.severity,
                lower,
                np.asarray(boosters["0.5"].predict(features), float),
                features,
            )
        )
    return cases


def verify_candidate_lock(
    freeze_commit: str, protocol_sha256: str, path: Path = LOCK_PATH
) -> Mapping[str, object]:
    protocol = authorize_freeze(freeze_commit, protocol_sha256)
    lock = _mapping(load_json(path), "candidate lock")
    if lock.get("freeze_commit") != freeze_commit or lock.get("protocol_sha256") != protocol_sha256:
        raise ValueError("candidate lock authorization identity mismatch")
    validate_lock_payload(lock, protocol)
    current = dry_run(freeze_commit, protocol_sha256)
    if lock.get("train_input") != current["train_input"]:
        raise ValueError("candidate lock train input changed")
    if lock.get("calibration_input") != current["calibration_input"]:
        raise ValueError("candidate lock calibration input changed")
    metrics = _mapping(lock["complete_candidate_metrics"], "candidate metrics identity")
    metrics_path = ROOT / str(metrics["path"])
    if sha(metrics_path) != metrics["sha256"]:
        raise ValueError("complete candidate metrics hash mismatch")
    return lock


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Amended E1-v2 candidate program")
    subparsers = parser.add_subparsers(dest="command", required=True)
    verify = subparsers.add_parser("verify-amended-protocol")
    verify.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    for name in ("dry-run", "execute", "verify-lock"):
        command = subparsers.add_parser(name)
        command.add_argument("--frozen-commit", required=True)
        command.add_argument("--protocol-sha256", required=True)
    return parser


def main(arguments: Sequence[str] | None = None) -> int:
    options = _parser().parse_args(arguments)
    if options.command == "verify-amended-protocol":
        protocol = load_amended_protocol(options.protocol)
        print(
            json.dumps(
                {
                    "status": "FROZEN",
                    "protocol": protocol["protocol_version"],
                    "sha256": sha(options.protocol),
                },
                sort_keys=True,
            )
        )
    elif options.command == "dry-run":
        print(json.dumps(dry_run(options.frozen_commit, options.protocol_sha256), sort_keys=True))
    elif options.command == "execute":
        print(
            json.dumps(
                execute_candidate_program(options.frozen_commit, options.protocol_sha256),
                sort_keys=True,
            )
        )
    else:
        print(
            json.dumps(
                verify_candidate_lock(options.frozen_commit, options.protocol_sha256),
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
