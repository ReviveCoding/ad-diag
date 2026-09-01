from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from numbers import Real
from pathlib import Path
from typing import Protocol, TypedDict

from ad_diag.util import ROOT, atomic_json, load_json, now, sha

HISTORICAL_PROTOCOL_PATH = ROOT / "artifacts/manifests/e1_v2_preregistration.json"
PROTOCOL_PATH = ROOT / "artifacts/manifests/e1_v2_preregistration_v2.json"
DEFAULT_CANDIDATE_LOCK = ROOT / "artifacts/cache/e1_v2/candidate_lock.json"
DEFAULT_VALIDATION_ROOT = ROOT / "data/prepared/e1_v2_validation"
DEFAULT_RESULT = ROOT / "artifacts/experiments/E1_v2/result.json"
DEFAULT_LEDGER = ROOT / "artifacts/cache/e1_v2/one_shot_ledger.json"
PROTOCOL_VERSION = "e1-v2-preregistration-v2"
HISTORICAL_PROTOCOL_VERSION = "e1-v2-preregistration-v1"
REQUIRED_GPU = "NVIDIA GeForce RTX 4090 Laptop GPU"
ALLOWED_ACCESS_PURPOSES = frozenset({"authorized_construction", "one_shot_evaluation"})
FORBIDDEN_ACCESS_PURPOSES = frozenset(
    {"training", "calibration", "tuning", "model_selection", "development_reporting"}
)


class GitState(TypedDict):
    head: str
    clean: bool


class Predictor(Protocol):
    def predict(self, data: object) -> object: ...


class DetectionRecord(TypedDict):
    campaign_id: str
    detected: bool
    delay: int | None
    pre_false_alarms: int
    pre_days: float
    severity: float
    max_score: float
    latency_ms: float


def canonical_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def derive_seed(master_seed: int, purpose: str) -> int:
    """Derive a stable unsigned 32-bit seed using the preregistered domain."""
    if not 0 <= master_seed < 2**32:
        raise ValueError("master seed must be an unsigned 32-bit integer")
    if not purpose or not purpose.isascii():
        raise ValueError("seed purpose must be nonempty ASCII")
    message = f"ad-diag:e1-v2:v1\0{master_seed}\0{purpose}".encode()
    return int.from_bytes(hashlib.sha256(message).digest()[:4], "big")


def campaign_identifier(master_seed: int, index: int) -> str:
    if index < 0:
        raise ValueError("campaign index must be nonnegative")
    message = f"ad-diag:e1-v2:campaign:v1\0{master_seed}\0{index}".encode()
    return "e1v2-validation-" + hashlib.sha256(message).hexdigest()[:20]


def fault_assignment(
    master_seed: int, index: int, severities: Sequence[float]
) -> tuple[int, int, float]:
    if index < 0 or not severities:
        raise ValueError("fault assignment requires a campaign and severity grid")
    fault_seed = derive_seed(master_seed, "fault-assignment")
    message = f"ad-diag:e1-v2:fault:v1\0{fault_seed}\0{index}".encode()
    digest = hashlib.sha256(message).digest()
    onset = 1344 + int.from_bytes(digest[0:2], "big") % 672
    family = int.from_bytes(digest[2:4], "big") % 9
    severity = float(severities[int.from_bytes(digest[4:6], "big") % len(severities)])
    return onset, family, severity


def guard_validation_access(purpose: str) -> None:
    """Reject development-phase access before resolving any validation path."""
    if purpose in FORBIDDEN_ACCESS_PURPOSES:
        raise PermissionError(f"E1-v2 validation is sealed from {purpose}")
    if purpose not in ALLOWED_ACCESS_PURPOSES:
        raise PermissionError(f"unrecognized E1-v2 validation access purpose: {purpose}")


def validation_bundle_path(purpose: str, root: Path = DEFAULT_VALIDATION_ROOT) -> Path:
    guard_validation_access(purpose)
    return root / "validation_trajectories.parquet"


def _git_state() -> GitState:
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.STDOUT
    ).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain=v1"], cwd=ROOT, text=True, stderr=subprocess.STDOUT
    )
    return {"head": head, "clean": not status.strip()}


def _require_mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be an object")
    return value


def _require_sequence(value: object, label: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"{label} must be an array")
    return value


def _number(value: object, label: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(f"{label} must be numeric")
    return float(value)


def _integer(value: object, label: str) -> int:
    number = _number(value, label)
    if not number.is_integer():
        raise ValueError(f"{label} must be an integer")
    return int(number)


def _validate_scientific_protocol(payload: Mapping[str, object]) -> None:
    if payload.get("kind") != "e1_v2_preregistration":
        raise ValueError("wrong E1-v2 preregistration kind")
    if (
        payload.get("status") != "FROZEN"
        or payload.get("protocol_version") != HISTORICAL_PROTOCOL_VERSION
    ):
        raise ValueError("historical E1-v2 scientific protocol is not frozen")
    validation = _require_mapping(payload.get("validation"), "validation contract")
    if validation.get("generated") is not False or validation.get("evaluated") is not False:
        raise ValueError(
            "preregistration must attest that validation is not generated or evaluated"
        )
    acceptance = _require_mapping(payload.get("acceptance_gates"), "acceptance gates")
    expected = {
        "event_recall_min": 0.90,
        "false_alarms_per_campaign_day_max": 0.25,
        "median_detection_delay_intervals_max": 96,
    }
    if dict(acceptance) != expected:
        raise ValueError("E1-v2 acceptance gates differ from the original fixed gates")


def load_frozen_protocol(path: Path = PROTOCOL_PATH) -> Mapping[str, object]:
    """Load v2 authorization metadata with the hash-pinned v1 scientific blocks."""
    payload = _require_mapping(load_json(path), "preregistration")
    if payload.get("kind") == "e1_v2_preregistration":
        _validate_scientific_protocol(payload)
        return payload
    if payload.get("kind") != "e1_v2_preregistration_amendment":
        raise ValueError("wrong E1-v2 preregistration kind")
    if payload.get("status") != "FROZEN" or payload.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("E1-v2 amendment is not frozen at the supported version")
    superseded = _require_mapping(payload.get("superseded"), "superseded protocol")
    historical_path = str(HISTORICAL_PROTOCOL_PATH.relative_to(ROOT)).replace("\\", "/")
    if superseded.get("protocol_path") != historical_path:
        raise ValueError("amendment historical protocol path mismatch")
    if superseded.get("protocol_sha256") != sha(HISTORICAL_PROTOCOL_PATH):
        raise ValueError("amendment historical protocol hash mismatch")
    historical = _require_mapping(load_json(HISTORICAL_PROTOCOL_PATH), "historical protocol")
    _validate_scientific_protocol(historical)
    merged = dict(historical)
    merged["protocol_identifier"] = payload.get("protocol_identifier")
    merged["protocol_version"] = payload.get("protocol_version")
    merged["amendment"] = payload
    return merged


def validate_candidate_lock(
    candidate: Mapping[str, object], protocol: Mapping[str, object]
) -> None:
    program = _require_mapping(protocol.get("candidate_program"), "candidate program")
    families = _require_mapping(program.get("allowed_families"), "allowed detector families")
    detector = candidate.get("selected_detector")
    if not isinstance(detector, str) or detector not in families:
        raise ValueError("candidate detector is outside the preregistered families")
    family = _require_mapping(families[detector], f"{detector} family")
    grid = _require_mapping(family.get("grid"), f"{detector} grid")
    parameters = _require_mapping(candidate.get("parameters"), "candidate parameters")
    if set(parameters) != set(grid):
        raise ValueError("candidate parameters differ from the preregistered grid")
    for name, value in parameters.items():
        allowed = _require_sequence(grid[name], f"{detector} {name} grid")
        if value not in allowed:
            raise ValueError(f"candidate parameter is outside the preregistered grid: {name}")
    if candidate.get("search_space_sha256") != canonical_hash(families):
        raise ValueError("candidate lock search-space identity mismatch")
    if candidate.get("fit_split") != "train" or candidate.get("selection_split") != "calibration":
        raise ValueError("candidate fitting or selection split is not preregistered")
    if candidate.get("selection_rule") != "preregistered_calibration_only":
        raise ValueError("candidate selection rule is not preregistered")
    if candidate.get("campaign_overlap") != 0:
        raise ValueError("candidate development partitions overlap")
    for name in ("train_campaign_ids_sha256", "calibration_campaign_ids_sha256"):
        if not isinstance(candidate.get(name), str) or len(str(candidate[name])) != 64:
            raise ValueError(f"candidate lock is missing {name}")
    if detector in {"D2", "D3", "D4", "D5"}:
        budget = _require_mapping(program.get("compute_budget"), "compute budget")
        cuda = _require_mapping(program.get("cuda"), "CUDA contract")
        lightgbm = _require_mapping(candidate.get("lightgbm"), "candidate LightGBM contract")
        fixed = {
            "device_type": cuda["device_type"],
            "gpu_device_id": cuda["gpu_device_id"],
            "num_gpu": cuda["num_gpu"],
            "num_threads": cuda["num_threads"],
            "max_bin": budget["lightgbm_max_bin"],
        }
        if any(lightgbm.get(name) != value for name, value in fixed.items()):
            raise ValueError("candidate LightGBM backend differs from the CUDA lock")
        variable = {
            "learning_rate": "lightgbm_learning_rate",
            "num_leaves": "lightgbm_num_leaves",
            "boosting_rounds": "lightgbm_boosting_rounds",
        }
        for name, grid_name in variable.items():
            allowed = _require_sequence(budget[grid_name], f"LightGBM {name} grid")
            if lightgbm.get(name) not in allowed:
                raise ValueError(f"candidate LightGBM setting is outside the grid: {name}")
        seeds = _require_sequence(program.get("lightgbm_model_seeds"), "LightGBM seeds")
        if lightgbm.get("seed") not in seeds:
            raise ValueError("candidate LightGBM seed is outside the preregistration")


def _authorization(
    purpose: str,
    receipt_path: Path,
    candidate_lock_path: Path,
    frozen_commit: str,
    protocol_path: Path = PROTOCOL_PATH,
) -> tuple[Mapping[str, object], Mapping[str, object], str, str]:
    guard_validation_access(purpose)
    protocol = load_frozen_protocol(protocol_path)
    protocol_sha256 = sha(protocol_path)
    candidate = _require_mapping(load_json(candidate_lock_path), "candidate lock")
    candidate_sha256 = sha(candidate_lock_path)
    receipt = _require_mapping(load_json(receipt_path), "authorization receipt")
    state = _git_state()
    if not state["clean"] or state["head"] != frozen_commit:
        raise PermissionError("evaluation requires the exact clean preregistration commit")
    required_receipt = {
        "kind": "e1_v2_validation_authorization",
        "status": "APPROVED",
        "protocol_sha256": protocol_sha256,
        "candidate_lock_sha256": candidate_sha256,
        "frozen_commit": frozen_commit,
    }
    for key, expected in required_receipt.items():
        if receipt.get(key) != expected:
            raise PermissionError(f"authorization receipt mismatch: {key}")
    purposes = receipt.get("purposes")
    if not isinstance(purposes, list) or purpose not in purposes:
        raise PermissionError(f"authorization receipt does not permit {purpose}")
    if not isinstance(receipt.get("approved_by"), str) or not receipt["approved_by"]:
        raise PermissionError("authorization receipt has no human approver")
    if candidate.get("kind") != "e1_v2_candidate_lock":
        raise ValueError("candidate lock has the wrong kind")
    if candidate.get("protocol_sha256") != protocol_sha256:
        raise ValueError("candidate lock is not bound to this protocol")
    if candidate.get("status") == "COMPLETE":
        from ad_diag.e1_v2_candidate import validate_lock_payload

        if candidate.get("freeze_commit") != frozen_commit:
            raise ValueError("candidate lock is not bound to the authorized commit")
        validate_lock_payload(candidate, _require_mapping(protocol["amendment"], "amendment"))
    else:
        if candidate.get("status") != "FROZEN":
            raise ValueError("candidate lock is not frozen")
        if candidate.get("preregistration_commit") != frozen_commit:
            raise ValueError("candidate lock is not bound to the authorized commit")
        if (
            candidate.get("selection_split") != "calibration"
            or candidate.get("validation_accessed") is not False
        ):
            raise ValueError("candidate selection provenance is not validation-isolated")
        if candidate.get("dev_metrics_used_for_selection") is not False:
            raise ValueError("candidate lock used development metrics for selection")
        validate_candidate_lock(candidate, protocol)
    return protocol, candidate, protocol_sha256, candidate_sha256


def _metric_gate(metrics: Mapping[str, object]) -> dict[str, bool]:
    recall = metrics.get("event_recall")
    false_alarms = metrics.get("false_alarms_per_campaign_day")
    delay = metrics.get("median_detection_delay_intervals")
    if not isinstance(recall, (int, float)) or not isinstance(false_alarms, (int, float)):
        raise TypeError("one-shot metrics are incomplete")
    return {
        "event_recall": float(recall) >= 0.90,
        "false_alarms": float(false_alarms) <= 0.25,
        "median_detection_delay": isinstance(delay, (int, float)) and float(delay) <= 96,
    }


def publish_atomic_result(
    result_path: Path,
    *,
    metrics: Mapping[str, object],
    identity: Mapping[str, object],
) -> Mapping[str, object]:
    """Publish the one-shot result only after every fixed metric is present."""
    gates = _metric_gate(metrics)
    payload: dict[str, object] = {
        "kind": "e1_v2_one_shot_validation",
        "status": "COMPLETE",
        "partial": False,
        "successful_completion": True,
        "created_at": now(),
        "metrics": dict(metrics),
        "acceptance": gates,
        "overall": "PASS" if all(gates.values()) else "ITERATE",
        "identity": dict(identity),
    }
    atomic_json(result_path, payload)
    return payload


def _verify_bundle_contract(frame: object, protocol: Mapping[str, object]) -> None:
    import pandas as pd

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("validation bundle must be a pandas DataFrame")
    required = {
        "campaign_id",
        "timestamp",
        "split",
        "campaign_archetype",
        "impressions",
        "ctr",
        "cvr",
        "remaining_budget",
        "fault_onset",
        "severity",
        "fault_family",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"validation bundle is missing columns: {sorted(missing)}")
    validation = _require_mapping(protocol["validation"], "validation contract")
    expected_campaigns = _integer(validation["campaigns"], "validation campaigns")
    expected_intervals = _integer(
        validation["intervals_per_campaign"], "validation intervals per campaign"
    )
    seed_contract = _require_mapping(validation["seed_derivation"], "seed derivation")
    master_seed = _integer(seed_contract["master_seed"], "validation master seed")
    if set(frame["split"].unique()) != {"validation_v2"}:
        raise ValueError("validation bundle has an unexpected split")
    groups = frame.groupby("campaign_id", sort=True)
    if groups.ngroups != expected_campaigns:
        raise ValueError("validation campaign count differs from preregistration")
    expected_ids = {campaign_identifier(master_seed, index) for index in range(expected_campaigns)}
    if {str(value) for value in frame["campaign_id"].unique()} != expected_ids:
        raise ValueError("validation campaign identifiers differ from the frozen algorithm")
    if any(len(group) != expected_intervals for _, group in groups):
        raise ValueError("validation trajectory length differs from preregistration")
    if any(not str(name).startswith("e1v2-validation-") for name, _ in groups):
        raise ValueError("validation campaign namespace is not isolated")
    if any(not group["timestamp"].is_monotonic_increasing for _, group in groups):
        raise ValueError("validation trajectories are not chronological")
    for _, group in groups:
        onsets = group["fault_onset"].unique()
        if len(onsets) != 1 or not 1344 <= _integer(onsets[0], "fault onset") < 2016:
            raise ValueError("validation fault onset differs from the frozen contract")


def _load_boosters(candidate: Mapping[str, object]) -> dict[str, Predictor]:
    selected = str(candidate.get("selected_detector"))
    if selected not in {"D2", "D3", "D4", "D5"}:
        return {}
    import lightgbm as lgb

    from ad_diag.digital_twin import _booster_has_cuda_device_zero, _cuda_identity

    gpu = _cuda_identity()
    if gpu["name"] != REQUIRED_GPU:
        raise RuntimeError("E1-v2 requires the pinned NVIDIA device")
    if candidate.get("status") == "COMPLETE":
        all_models = _require_mapping(
            candidate.get("fitted_model_artifact_hashes"), "candidate model hashes"
        )
        configuration = _require_mapping(
            candidate.get("selected_model_configuration"), "selected model configuration"
        )
        configuration_id = str(configuration.get("identity"))
        prefix = f"artifacts/cache/e1_v2/models/{configuration_id}/"
        models: Mapping[str, object] = {
            "lower": {"path": prefix + "q0_1.txt", "sha256": all_models.get(prefix + "q0_1.txt")},
            "median": {
                "path": prefix + "q0_5.txt",
                "sha256": all_models.get(prefix + "q0_5.txt"),
            },
        }
    else:
        models = _require_mapping(candidate.get("models"), "candidate models")
    boosters: dict[str, Predictor] = {}
    for role in ("lower", "median"):
        model = _require_mapping(models.get(role), f"{role} model")
        path = ROOT / str(model.get("path"))
        if sha(path) != model.get("sha256"):
            raise ValueError(f"{role} model hash mismatch")
        booster = lgb.Booster(model_file=str(path))
        _booster_has_cuda_device_zero(booster)
        boosters[role] = booster
    return boosters


def construct_validation(
    *,
    receipt_path: Path,
    candidate_lock_path: Path,
    frozen_commit: str,
    protocol_path: Path = PROTOCOL_PATH,
    validation_root: Path = DEFAULT_VALIDATION_ROOT,
) -> Mapping[str, object]:
    """Construct the sealed validation bundle after explicit authorization only."""
    protocol, _candidate, protocol_sha256, candidate_sha256 = _authorization(
        "authorized_construction",
        receipt_path,
        candidate_lock_path,
        frozen_commit,
        protocol_path,
    )
    bundle = validation_bundle_path("authorized_construction", validation_root)
    manifest_path = validation_root / "manifest.json"
    existing = load_json(manifest_path)
    if isinstance(existing, Mapping):
        if (
            existing.get("status") == "COMPLETE"
            and existing.get("protocol_sha256") == protocol_sha256
            and bundle.is_file()
            and existing.get("output_sha256") == sha(bundle)
        ):
            return existing
        raise RuntimeError("a non-reusable E1-v2 validation artifact already exists")

    import numpy as np
    import pandas as pd

    from ad_diag.digital_twin import TWIN_PATH

    validation = _require_mapping(protocol["validation"], "validation contract")
    seed_contract = _require_mapping(validation["seed_derivation"], "seed derivation")
    derived = _require_mapping(seed_contract["derived"], "derived seeds")
    master_seed = _integer(seed_contract["master_seed"], "validation master seed")
    construction_seed = _integer(derived["validation-construction"], "construction seed")
    severities_value = _require_sequence(
        _require_mapping(validation["fault_contract"], "fault contract")["severity_grid"],
        "severity grid",
    )
    severities = [_number(value, "fault severity") for value in severities_value]
    campaign_count = _integer(validation["campaigns"], "validation campaigns")
    intervals = _integer(validation["intervals_per_campaign"], "validation intervals")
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
    source = pd.read_parquet(TWIN_PATH, columns=columns, filters=[("split", "==", "train")])
    if set(source["split"].unique()) != {"train"}:
        raise RuntimeError("validation constructor read outside the train partition")
    groups = {
        str(campaign_id): group.sort_values("timestamp").reset_index(drop=True)
        for campaign_id, group in source.groupby("campaign_id", sort=True)
    }
    if not groups or any(len(group) != intervals for group in groups.values()):
        raise RuntimeError("train trajectories do not satisfy the frozen construction contract")
    rng = np.random.Generator(np.random.PCG64(construction_seed))
    source_ids = sorted(groups)
    if not all(source_id.startswith("twin-campaign-") for source_id in source_ids):
        raise RuntimeError("development campaign namespace differs from the frozen contract")
    frames: list[pd.DataFrame] = []
    generated_ids: list[str] = []
    for index in range(campaign_count):
        source_id = source_ids[int(rng.integers(0, len(source_ids)))]
        base = groups[source_id]
        campaign_id = campaign_identifier(master_seed, index)
        generated_ids.append(campaign_id)
        scale = float(rng.lognormal(mean=0.0, sigma=0.15))
        clean = np.asarray(
            rng.poisson(np.maximum(base["impressions"].to_numpy(float) * scale, 0.0)),
            dtype=np.int64,
        )
        onset, fault_family, severity = fault_assignment(master_seed, index, severities)
        observed = clean.copy()
        observed[onset:] = np.floor(observed[onset:] * (1.0 - severity))
        source_ctr = np.clip(base["ctr"].to_numpy(float), 0.0, 1.0)
        source_cvr = np.clip(base["cvr"].to_numpy(float), 0.0, 1.0)
        clicks = rng.binomial(observed.astype(np.int64), source_ctr)
        conversions = rng.binomial(clicks, source_cvr)
        ctr = clicks / np.maximum(observed, 1)
        cvr = conversions / np.maximum(clicks, 1)
        budget_scale = float(rng.lognormal(mean=0.0, sigma=0.05))
        frames.append(
            pd.DataFrame(
                {
                    "campaign_id": campaign_id,
                    "timestamp": np.arange(intervals, dtype=np.int64) * 900,
                    "split": "validation_v2",
                    "campaign_archetype": base["campaign_archetype"].to_numpy(),
                    "impressions": observed,
                    "ctr": ctr,
                    "cvr": cvr,
                    "remaining_budget": base["remaining_budget"].to_numpy(float) * budget_scale,
                    "fault_onset": onset,
                    "severity": severity,
                    "fault_family": fault_family,
                }
            )
        )
    generated = pd.concat(frames, ignore_index=True)
    if set(generated_ids) & set(source_ids):
        raise RuntimeError("validation campaigns overlap development campaigns")
    _verify_bundle_contract(generated, protocol)
    validation_root.mkdir(parents=True, exist_ok=True)
    atomic_json(
        manifest_path,
        {
            "kind": "e1_v2_validation_bundle",
            "status": "RUNNING",
            "partial": True,
            "protocol_sha256": protocol_sha256,
            "candidate_lock_sha256": candidate_sha256,
            "started_at": now(),
        },
    )
    descriptor, temporary_name = tempfile.mkstemp(
        dir=validation_root, prefix=".validation-", suffix=".parquet.tmp"
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        generated.to_parquet(temporary, index=False, compression="zstd")
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, bundle)
    finally:
        if temporary.exists():
            temporary.unlink()
    output = {
        "kind": "e1_v2_validation_bundle",
        "status": "COMPLETE",
        "partial": False,
        "successful_completion": True,
        "created_at": now(),
        "protocol_sha256": protocol_sha256,
        "candidate_lock_sha256": candidate_sha256,
        "preregistration_commit": frozen_commit,
        "source": str(TWIN_PATH.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": sha(TWIN_PATH),
        "source_split": "train",
        "development_splits_read": ["train"],
        "campaigns": campaign_count,
        "rows": len(generated),
        "campaign_ids_sha256": canonical_hash(sorted(generated_ids)),
        "development_campaign_overlap": 0,
        "output": str(bundle.relative_to(ROOT)).replace("\\", "/"),
        "output_sha256": sha(bundle),
        "seed": construction_seed,
    }
    atomic_json(manifest_path, output)
    return output


def _evaluate_bundle(frame: object, candidate: Mapping[str, object]) -> Mapping[str, object]:
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr

    from ad_diag.detectors import (
        alarm_onsets,
        cusum_flags,
        ewma_flags,
        pelt_flags,
        persistent_flags,
        seasonal_residual_flags,
    )
    from ad_diag.digital_twin import trajectory_features

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("validation bundle must be a DataFrame")
    detector = str(candidate.get("selected_detector"))
    if detector not in {"D0", "D1", "D2", "D3", "D4", "D5"}:
        raise ValueError("candidate lock has an unsupported detector")
    parameters = _require_mapping(candidate.get("parameters"), "detector parameters")
    boosters = _load_boosters(candidate)
    records: list[DetectionRecord] = []
    for campaign_id, group in frame.groupby("campaign_id", sort=True):
        group = group.sort_values("timestamp").reset_index(drop=True)
        observed = group["impressions"].to_numpy(float)
        x_eval, valid_index = trajectory_features(group, observed)
        actual = observed[valid_index]
        onset = _integer(group["fault_onset"].iloc[0], "fault onset") - int(valid_index[0])
        started = time.perf_counter_ns()
        score: np.ndarray
        if detector == "D0":
            flags = seasonal_residual_flags(
                actual,
                x_eval[:, 2],
                ratio=_number(parameters["ratio"], "D0 ratio"),
                window=_integer(parameters["window"], "D0 window"),
            )
            flags = persistent_flags(flags, _integer(parameters["consecutive"], "D0 consecutive"))
            score = (x_eval[:, 2] - actual) / np.maximum(x_eval[:, 2], 1.0)
        elif detector == "D1":
            window = _integer(parameters["window"], "D1 window")
            median = pd.Series(actual).rolling(window, min_periods=window // 4).median().shift(1)
            mad = (
                pd.Series(actual)
                .rolling(window, min_periods=window // 4)
                .apply(
                    lambda values: float(np.median(np.abs(values - np.median(values)))), raw=True
                )
                .shift(1)
            )
            score = (median.to_numpy() - actual) / np.maximum(mad.to_numpy(), 1.0)
            flags = persistent_flags(
                np.asarray(score) > _number(parameters["multiplier"], "D1 multiplier"),
                _integer(parameters["consecutive"], "D1 consecutive"),
            )
        else:
            lower = np.asarray(boosters["lower"].predict(x_eval), float)
            median = np.asarray(boosters["median"].predict(x_eval), float)
            score = (median - actual) / np.maximum(median - lower, 1.0)
            score_values = [float(value) for value in score]
            if detector == "D2":
                flags = persistent_flags(
                    actual < lower, _integer(parameters.get("consecutive", 1), "D2 consecutive")
                )
            elif detector == "D3":
                flags = cusum_flags(
                    score_values,
                    drift=_number(parameters["drift"], "D3 drift"),
                    threshold=_number(parameters["threshold"], "D3 threshold"),
                )
            elif detector == "D4":
                flags = ewma_flags(
                    score_values,
                    alpha=_number(parameters["alpha"], "D4 alpha"),
                    threshold=_number(parameters["threshold"], "D4 threshold"),
                )
            else:
                flags = pelt_flags(
                    score_values,
                    penalty=_number(parameters["penalty"], "D5 penalty"),
                    min_size=_integer(parameters["min_size"], "D5 min_size"),
                )
        latency_ms = (time.perf_counter_ns() - started) / 1e6
        alarms = alarm_onsets(np.asarray(flags, bool))
        post = alarms[(alarms >= onset) & (alarms < onset + 96)]
        delay = int(post[0] - onset) if len(post) else None
        records.append(
            {
                "campaign_id": str(campaign_id),
                "detected": delay is not None,
                "delay": delay,
                "pre_false_alarms": int(np.sum(alarms < onset)),
                "pre_days": onset / 96,
                "severity": _number(group["severity"].iloc[0], "fault severity"),
                "max_score": float(np.nanmax(np.asarray(score)[onset : onset + 96])),
                "latency_ms": latency_ms,
            }
        )
    delays = [record["delay"] for record in records if record["delay"] is not None]
    rank = spearmanr(
        [record["severity"] for record in records],
        [record["max_score"] for record in records],
    ).statistic
    return {
        "event_recall": float(np.mean([bool(record["detected"]) for record in records])),
        "false_alarms_per_campaign_day": float(
            sum(record["pre_false_alarms"] for record in records)
            / sum(record["pre_days"] for record in records)
        ),
        "mean_detection_delay_intervals": float(np.mean(delays)) if delays else None,
        "median_detection_delay_intervals": float(np.median(delays)) if delays else None,
        "onset_absolute_error_intervals": float(np.mean(delays)) if delays else None,
        "severity_rank_correlation": float(rank),
        "p95_detector_latency_ms": float(
            np.quantile([record["latency_ms"] for record in records], 0.95)
        ),
        "events": len(records),
    }


def evaluate_once(
    *,
    receipt_path: Path,
    candidate_lock_path: Path,
    frozen_commit: str,
    protocol_path: Path = PROTOCOL_PATH,
    validation_root: Path = DEFAULT_VALIDATION_ROOT,
    result_path: Path = DEFAULT_RESULT,
    ledger_path: Path = DEFAULT_LEDGER,
) -> Mapping[str, object]:
    protocol, candidate, protocol_sha256, candidate_sha256 = _authorization(
        "one_shot_evaluation",
        receipt_path,
        candidate_lock_path,
        frozen_commit,
        protocol_path,
    )
    bundle = validation_bundle_path("one_shot_evaluation", validation_root)
    bundle_manifest_path = validation_root / "manifest.json"
    bundle_manifest = _require_mapping(load_json(bundle_manifest_path), "validation manifest")
    if bundle_manifest.get("status") != "COMPLETE":
        raise ValueError("validation construction is not complete")
    if bundle_manifest.get("protocol_sha256") != protocol_sha256:
        raise ValueError("validation bundle is not bound to this protocol")
    if bundle_manifest.get("output_sha256") != sha(bundle):
        raise ValueError("validation bundle hash mismatch")
    identity = {
        "protocol_sha256": protocol_sha256,
        "candidate_lock_sha256": candidate_sha256,
        "validation_bundle_sha256": sha(bundle),
        "preregistration_commit": frozen_commit,
    }
    identity_sha256 = canonical_hash(identity)
    existing_result = load_json(result_path)
    if isinstance(existing_result, Mapping):
        if (
            existing_result.get("identity") == identity
            and existing_result.get("status") == "COMPLETE"
        ):
            return existing_result
        raise RuntimeError("a different E1-v2 result already exists")
    existing_ledger = load_json(ledger_path)
    if isinstance(existing_ledger, Mapping):
        if existing_ledger.get("identity_sha256") != identity_sha256:
            raise RuntimeError("one-shot ledger identity mismatch")
        if existing_ledger.get("status") == "COMPLETE":
            raise RuntimeError("one-shot evaluation is already complete")
    atomic_json(
        ledger_path,
        {
            "kind": "e1_v2_one_shot_ledger",
            "status": "RUNNING",
            "identity_sha256": identity_sha256,
            "started_at": now(),
            "resumable_only_with_identical_identity": True,
        },
    )
    import pandas as pd

    frame = pd.read_parquet(bundle)
    _verify_bundle_contract(frame, protocol)
    metrics = _evaluate_bundle(frame, candidate)
    result = publish_atomic_result(result_path, metrics=metrics, identity=identity)
    atomic_json(
        ledger_path,
        {
            "kind": "e1_v2_one_shot_ledger",
            "status": "COMPLETE",
            "identity_sha256": identity_sha256,
            "result_sha256": sha(result_path),
            "completed_at": now(),
        },
    )
    return result


def publish_checkpoint(
    *,
    checkpoint_path: Path,
    result_path: Path,
    ledger_path: Path,
    expected_identity_sha256: str,
) -> Mapping[str, object]:
    """Atomically publish an evaluator-produced COMPLETE checkpoint after interruption."""
    ledger = _require_mapping(load_json(ledger_path), "one-shot ledger")
    if (
        ledger.get("kind") != "e1_v2_one_shot_ledger"
        or ledger.get("status") != "RUNNING"
        or ledger.get("identity_sha256") != expected_identity_sha256
    ):
        raise PermissionError("no matching authorized one-shot evaluation is running")
    if result_path.exists():
        raise RuntimeError("an E1-v2 result already exists")
    checkpoint = _require_mapping(load_json(checkpoint_path), "evaluation checkpoint")
    identity = _require_mapping(checkpoint.get("identity"), "checkpoint identity")
    metrics = _require_mapping(checkpoint.get("metrics"), "checkpoint metrics")
    if checkpoint.get("status") != "COMPLETE":
        raise ValueError("only a COMPLETE checkpoint may be published")
    if canonical_hash(identity) != expected_identity_sha256:
        raise ValueError("checkpoint identity mismatch")
    result = publish_atomic_result(result_path, metrics=metrics, identity=identity)
    atomic_json(
        ledger_path,
        {
            "kind": "e1_v2_one_shot_ledger",
            "status": "COMPLETE",
            "identity_sha256": expected_identity_sha256,
            "result_sha256": sha(result_path),
            "completed_at": now(),
        },
    )
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Frozen E1-v2 one-shot validation tooling")
    subparsers = parser.add_subparsers(dest="command", required=True)
    verify = subparsers.add_parser("verify-preregistration")
    verify.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    construct = subparsers.add_parser("construct-validation")
    construct.add_argument("--authorization-receipt", type=Path, required=True)
    construct.add_argument("--candidate-lock", type=Path, default=DEFAULT_CANDIDATE_LOCK)
    construct.add_argument("--frozen-commit", required=True)
    evaluate = subparsers.add_parser("evaluate-once")
    evaluate.add_argument("--authorization-receipt", type=Path, required=True)
    evaluate.add_argument("--candidate-lock", type=Path, default=DEFAULT_CANDIDATE_LOCK)
    evaluate.add_argument("--frozen-commit", required=True)
    publish = subparsers.add_parser("publish-result")
    publish.add_argument("--checkpoint", type=Path, required=True)
    publish.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    publish.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    publish.add_argument("--identity-sha256", required=True)
    return parser


def main(arguments: Sequence[str] | None = None) -> int:
    options = _parser().parse_args(arguments)
    if options.command == "verify-preregistration":
        protocol = load_frozen_protocol(options.protocol)
        print(
            json.dumps(
                {
                    "status": "FROZEN",
                    "sha256": sha(options.protocol),
                    "protocol": protocol["protocol_version"],
                },
                sort_keys=True,
            )
        )
    elif options.command == "construct-validation":
        result = construct_validation(
            receipt_path=options.authorization_receipt,
            candidate_lock_path=options.candidate_lock,
            frozen_commit=options.frozen_commit,
        )
        print(json.dumps(result, sort_keys=True))
    elif options.command == "evaluate-once":
        result = evaluate_once(
            receipt_path=options.authorization_receipt,
            candidate_lock_path=options.candidate_lock,
            frozen_commit=options.frozen_commit,
        )
        print(json.dumps(result, sort_keys=True))
    else:
        result = publish_checkpoint(
            checkpoint_path=options.checkpoint,
            result_path=options.result,
            ledger_path=options.ledger,
            expected_identity_sha256=options.identity_sha256,
        )
        print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
