from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

from ad_diag import e1_v2_candidate_v3 as v3
from ad_diag import e1_v2_candidate_v4 as v4
from ad_diag import e1_v2_candidate_v5 as v5
from ad_diag.e1_v2 import canonical_hash
from ad_diag.util import ROOT, atomic_json, load_json, sha

PROTOCOL_PATH = ROOT / "artifacts/manifests/e1_v2_preregistration_v6.json"
SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_candidate_lock_schema_v6.json"
PARENT_PROTOCOL_PATH = ROOT / "artifacts/manifests/e1_v2_preregistration_v5.json"
PARENT_RUNNER_PATH = ROOT / "src/ad_diag/e1_v2_candidate_v5.py"
PARENT_RUNTIME_PATH = ROOT / "src/ad_diag/e1_v2_candidate_v5_runtime.py"
PARENT_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_candidate_lock_schema_v5.json"
PARENT_COMMIT = "53098d3745fe272a5f0e2d31b0c662d2be955787"
PARENT_PROTOCOL_SHA256 = "e324673f1d5f9f648cad09000704f3ed1452cb203de725a7527bcebe098c2fd1"
PARENT_RUNNER_SHA256 = "848633bc047101aa3b660b0063e76a6e7d7118f63dd49afbff312598cdf44456"
PARENT_RUNTIME_SHA256 = "19bb3fe8dbce3bfcd85e6988c6efdf4a3aa04fed7357609b0e21719af3b74516"
PARENT_SCHEMA_SHA256 = "b117e660005b7309a3770d07f700254d9b4a7f3114e94ad90f529e37808806e1"
FAILED_V5_RUN_IDENTITY = "f4c1d268c9ce98c3f1de76c3afe4ed33a03015ceae16faf12c8407666625a99e"
FAILED_V5_RUN_SHA256 = "88bc8490104af1795e753ce0be9ea8bc2e1517cee4a722b13b55dcd51848ac84"
FAILED_V5_LOG_SHA256 = "23f6f0f8ed15c7cf52f1a9ba284555f9adb4197de4ce3c884b60fa8153db774f"
FAILED_V5_INVENTORY_SHA256 = "aef4e8c6f8b2037b3cd6d1715e2edf3ffcd3e071c23f29ab3bcb8e275e3949a5"
PROTOCOL_VERSION = "e1-v2-preregistration-v6"
PROTOCOL_IDENTIFIER = "ad-diag-e1-v2-quantile-trajectory-contract-amendment"
CACHE_ROOT = ROOT / "artifacts/cache/e1_v2_v6"
LOCK_PATH = CACHE_ROOT / "candidate_lock.json"
RUN_PATH = CACHE_ROOT / "candidate_run.json"
METRICS_PATH = CACHE_ROOT / "candidate_metrics.json"
CASE_EVIDENCE_PATH = CACHE_ROOT / "candidate_case_evidence.json"
PREDICTION_EVIDENCE_PATH = CACHE_ROOT / "quantile_prediction_evidence.json"
CROSSING_DIAGNOSTICS_PATH = CACHE_ROOT / "quantile_crossing_diagnostics.json"
MODEL_ROOT = CACHE_ROOT / "models"
FAILED_V5_CACHE_ROOT = ROOT / "artifacts/cache/e1_v2_v5"
FAMILIES = v5.FAMILIES
GPU_FAMILIES = v5.GPU_FAMILIES
EXPECTED_COUNTS = v5.EXPECTED_COUNTS
QUANTILES = v5.QUANTILES
EXPECTED_FROZEN_INPUTS = v5.EXPECTED_FROZEN_INPUTS
QUANTILE_CROSSING_POLICY = v5.QUANTILE_CROSSING_POLICY

QUANTILE_TRAJECTORY_CONTRACT = {
    "identifier": "campaign-quantile-trajectory-v1",
    "representation": "immutable one-dimensional tuple[float, ...] per quantile",
    "axes": ["campaign_time"],
    "required_quantiles": ["q10", "q50", "q90"],
    "length_rule": "q10, q50, q90, and observed trajectory lengths are identical and positive",
    "finite_values_required": True,
    "monotonicity": "adjusted_q10 <= adjusted_q50 <= adjusted_q90 pointwise",
    "identity_binding": [
        "model_configuration_id",
        "campaign_id",
        "trajectory_length",
        "raw_prediction_sha256",
        "adjusted_prediction_sha256",
    ],
    "candidate_binding": "candidate model_configuration_id and campaign identity must match",
    "scalar_policy": "scalar and singleton substitution are rejected",
    "nested_policy": "nested or multidimensional trajectories are rejected",
}

PREDICTION_EVIDENCE_SCHEMA = {
    "version": "e1-v2-v6-quantile-prediction-evidence-v1",
    "required": [
        *v5.PREDICTION_EVIDENCE_SCHEMA["required"],
        "trajectory_length",
        "quantile_case_identity_sha256",
    ],
}


@dataclass(frozen=True)
class CanonicalQuantileTrajectory:
    model_configuration_id: str
    campaign_id: str
    trajectory_length: int
    raw_q10: tuple[float, ...]
    raw_q50: tuple[float, ...]
    raw_q90: tuple[float, ...]
    adjusted_q10: tuple[float, ...]
    adjusted_q50: tuple[float, ...]
    adjusted_q90: tuple[float, ...]
    q10_gt_q50: tuple[bool, ...]
    q50_gt_q90: tuple[bool, ...]
    q10_gt_q90: tuple[bool, ...]
    raw_prediction_sha256: str
    adjusted_prediction_sha256: str
    identity_sha256: str


@dataclass(frozen=True)
class AdjustedCalibrationCase:
    base: v3.CalibrationCase
    quantiles: CanonicalQuantileTrajectory


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be an object")
    return value


def _sequence(value: object, label: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"{label} must be an array")
    return value


def _canonical_trajectory(value: object, label: str) -> tuple[float, ...]:
    """Convert one explicit one-dimensional numeric trajectory to immutable form."""
    import numpy as np

    array = np.asarray(value)
    if array.ndim == 0:
        raise TypeError(f"{label} must be a one-dimensional trajectory, not a scalar")
    if array.ndim != 1:
        raise ValueError(f"{label} must be exactly one-dimensional")
    if len(array) == 0:
        raise ValueError(f"{label} must not be empty")
    result: list[float] = []
    for item in array:
        if not isinstance(item, Real) or isinstance(item, (bool, np.bool_)):
            raise TypeError(f"{label} values must be numeric")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError(f"{label} values must be finite")
        result.append(number)
    return tuple(result)


def _valid_hash(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def build_adjusted_case(
    base: v3.CalibrationCase,
    model_configuration_id: str,
    raw_q10: object,
    raw_q50: object,
    raw_q90: object,
) -> AdjustedCalibrationCase:
    if not _valid_hash(model_configuration_id):
        raise ValueError("model configuration identity must be a SHA-256")
    if not isinstance(base.campaign_id, str) or not base.campaign_id:
        raise ValueError("calibration case requires a campaign identity")
    actual = _canonical_trajectory(base.actual, "observed trajectory")
    q10 = _canonical_trajectory(raw_q10, "raw q10")
    q50 = _canonical_trajectory(raw_q50, "raw q50")
    q90 = _canonical_trajectory(raw_q90, "raw q90")
    if not (len(q10) == len(q50) == len(q90) == len(actual)):
        raise ValueError("quantile and observed trajectories must have identical lengths")
    values = v5.rearrange_quantiles(q10, q50, q90)
    adjusted_q10 = tuple(values.adjusted_q10)
    adjusted_q50 = tuple(values.adjusted_q50)
    adjusted_q90 = tuple(values.adjusted_q90)
    if any(
        low > median or median > high
        for low, median, high in zip(adjusted_q10, adjusted_q50, adjusted_q90, strict=True)
    ):
        raise RuntimeError("adjusted quantile monotonicity postcondition failed")
    identity = canonical_hash(
        {
            "model_configuration_id": model_configuration_id,
            "campaign_id": base.campaign_id,
            "trajectory_length": len(actual),
            "raw_prediction_sha256": values.raw_sha256,
            "adjusted_prediction_sha256": values.adjusted_sha256,
        }
    )
    quantiles = CanonicalQuantileTrajectory(
        model_configuration_id=model_configuration_id,
        campaign_id=base.campaign_id,
        trajectory_length=len(actual),
        raw_q10=tuple(values.raw_q10),
        raw_q50=tuple(values.raw_q50),
        raw_q90=tuple(values.raw_q90),
        adjusted_q10=adjusted_q10,
        adjusted_q50=adjusted_q50,
        adjusted_q90=adjusted_q90,
        q10_gt_q50=tuple(values.q10_gt_q50),
        q50_gt_q90=tuple(values.q50_gt_q90),
        q10_gt_q90=tuple(values.q10_gt_q90),
        raw_prediction_sha256=values.raw_sha256,
        adjusted_prediction_sha256=values.adjusted_sha256,
        identity_sha256=identity,
    )
    return AdjustedCalibrationCase(base=base, quantiles=quantiles)


def _rearranged_values(case: AdjustedCalibrationCase) -> v5.RearrangedQuantiles:
    q = case.quantiles
    return v5.RearrangedQuantiles(
        list(q.raw_q10),
        list(q.raw_q50),
        list(q.raw_q90),
        list(q.adjusted_q10),
        list(q.adjusted_q50),
        list(q.adjusted_q90),
        list(q.q10_gt_q50),
        list(q.q50_gt_q90),
        list(q.q10_gt_q90),
        q.raw_prediction_sha256,
        q.adjusted_prediction_sha256,
    )


def prediction_evidence_record(case: AdjustedCalibrationCase) -> dict[str, object]:
    q = case.quantiles
    record = v5.prediction_evidence_record(
        q.model_configuration_id, q.campaign_id, _rearranged_values(case)
    )
    record.update(
        {
            "trajectory_length": q.trajectory_length,
            "quantile_case_identity_sha256": q.identity_sha256,
        }
    )
    return record


def crossing_diagnostics(case: AdjustedCalibrationCase) -> dict[str, object]:
    return v5.crossing_diagnostics(_rearranged_values(case))


def _as_v3_case(case: AdjustedCalibrationCase) -> v3.CalibrationCase:
    q = case.quantiles
    base = case.base
    if q.campaign_id != base.campaign_id:
        raise ValueError("quantile and calibration campaign identities differ")
    if q.trajectory_length != len(_canonical_trajectory(base.actual, "observed trajectory")):
        raise ValueError("quantile trajectory length changed after construction")
    expected_identity = canonical_hash(
        {
            "model_configuration_id": q.model_configuration_id,
            "campaign_id": q.campaign_id,
            "trajectory_length": q.trajectory_length,
            "raw_prediction_sha256": q.raw_prediction_sha256,
            "adjusted_prediction_sha256": q.adjusted_prediction_sha256,
        }
    )
    if q.identity_sha256 != expected_identity:
        raise ValueError("quantile case identity mismatch")
    return v3.CalibrationCase(
        base.campaign_id,
        base.actual,
        base.seasonal,
        base.onset,
        base.severity,
        base.archetype,
        q.adjusted_q10,
        q.adjusted_q50,
        q.adjusted_q90,
        base.features,
    )


def evaluate_adjusted_candidate(
    spec: v3.CandidateSpec,
    cases: Sequence[v3.CalibrationCase | AdjustedCalibrationCase],
) -> dict[str, object]:
    if spec.detector not in GPU_FAMILIES:
        if any(isinstance(case, AdjustedCalibrationCase) for case in cases):
            raise TypeError("D0, D1, and D5 require unmodified calibration cases")
        return v3.evaluate_candidate(
            spec, [case for case in cases if isinstance(case, v3.CalibrationCase)]
        )
    if not _valid_hash(spec.model_config_id):
        raise ValueError("D2-D4 candidate requires a model configuration identity")
    canonical_cases: list[AdjustedCalibrationCase] = []
    for case in cases:
        if not isinstance(case, AdjustedCalibrationCase):
            raise TypeError("D2-D4 require canonical adjusted calibration cases")
        if case.quantiles.model_configuration_id != spec.model_config_id:
            raise ValueError("candidate and quantile model configuration identities differ")
        canonical_cases.append(case)
    measured = dict(v3.evaluate_candidate(spec, [_as_v3_case(case) for case in canonical_cases]))
    records = measured.get("case_records")
    if not isinstance(records, list) or len(records) != len(canonical_cases):
        raise RuntimeError("candidate case evidence cardinality mismatch")
    bound: list[dict[str, object]] = []
    for record, case in zip(records, canonical_cases, strict=True):
        row = dict(_mapping(record, "candidate case record"))
        if row.get("campaign_id") != case.quantiles.campaign_id:
            raise ValueError("metric and quantile campaign identities differ")
        row["quantile_case_identity_sha256"] = case.quantiles.identity_sha256
        row["candidate_case_binding_sha256"] = canonical_hash(
            {
                "candidate_identity": spec.identity,
                "model_configuration_id": spec.model_config_id,
                "quantile_case_identity_sha256": case.quantiles.identity_sha256,
            }
        )
        bound.append(row)
    measured["case_records"] = bound
    return measured


def model_training_program(program: Mapping[str, object]) -> dict[str, object]:
    return v5.model_training_program(program)


def detector_evaluation_program(program: Mapping[str, object]) -> dict[str, object]:
    return {
        **v5.detector_evaluation_program(program),
        "quantile_trajectory_contract_sha256": canonical_hash(QUANTILE_TRAJECTORY_CONTRACT),
        "D2_D3_D4_input": "canonical full campaign trajectories, never scalars",
    }


def complete_candidate_program(program: Mapping[str, object]) -> dict[str, object]:
    return {
        "model_training": model_training_program(program),
        "detector_evaluation": detector_evaluation_program(program),
        "feature_schema": v4.feature_schema(program),
    }


def failed_v5_partial_cache_inventory_sha256() -> str:
    rows = [
        {
            "path": str(path.relative_to(FAILED_V5_CACHE_ROOT)).replace("\\", "/"),
            "sha256": sha(path),
            "size": path.stat().st_size,
        }
        for path in sorted(FAILED_V5_CACHE_ROOT.rglob("*"))
        if path.is_file()
    ]
    return canonical_hash(rows)


def validate_failed_v5_provenance() -> None:
    run_path = FAILED_V5_CACHE_ROOT / "candidate_run.json"
    log_path = FAILED_V5_CACHE_ROOT / "executor.log"
    run = _mapping(load_json(run_path), "failed v5 run")
    if (
        run.get("identity") != FAILED_V5_RUN_IDENTITY
        or run.get("status") != "RUNNING"
        or run.get("partial") is not True
        or sha(run_path) != FAILED_V5_RUN_SHA256
        or sha(log_path) != FAILED_V5_LOG_SHA256
        or failed_v5_partial_cache_inventory_sha256() != FAILED_V5_INVENTORY_SHA256
    ):
        raise ValueError("failed v5 provenance identity mismatch")
    forbidden = (
        "candidate_lock.json",
        "candidate_metrics.json",
        "candidate_case_evidence.json",
        "quantile_prediction_evidence.json",
        "quantile_crossing_diagnostics.json",
    )
    if any((FAILED_V5_CACHE_ROOT / name).exists() for name in forbidden):
        raise ValueError("failed v5 cache contains forbidden completed evidence")


def frozen_program(protocol: Mapping[str, object]) -> Mapping[str, object]:
    parent_protocol = _mapping(load_json(PARENT_PROTOCOL_PATH), "v5 protocol")
    program = v5.frozen_program(parent_protocol)
    amended = _mapping(protocol["candidate_program"], "candidate program")
    if amended.get("unchanged_v5_training_program_sha256") != canonical_hash(
        model_training_program(program)
    ):
        raise ValueError("v6 changed the v5 model-training program")
    return program


def load_protocol(path: Path = PROTOCOL_PATH) -> Mapping[str, object]:
    protocol = _mapping(load_json(path), "v6 protocol")
    if (
        protocol.get("protocol_version") != PROTOCOL_VERSION
        or protocol.get("protocol_identifier") != PROTOCOL_IDENTIFIER
        or protocol.get("status") != "FROZEN"
    ):
        raise ValueError("v6 protocol identity or state is invalid")
    parent = _mapping(protocol["parent_v5"], "parent v5")
    expected_parent = {
        "freeze_commit": PARENT_COMMIT,
        "protocol_sha256": PARENT_PROTOCOL_SHA256,
        "runner_sha256": PARENT_RUNNER_SHA256,
        "runtime_sha256": PARENT_RUNTIME_SHA256,
        "lock_schema_sha256": PARENT_SCHEMA_SHA256,
        "failed_run_identity": FAILED_V5_RUN_IDENTITY,
        "failed_run_inventory_sha256": FAILED_V5_INVENTORY_SHA256,
    }
    if any(parent.get(name) != value for name, value in expected_parent.items()):
        raise ValueError("v6 parent identity mismatch")
    if (
        sha(PARENT_PROTOCOL_PATH) != PARENT_PROTOCOL_SHA256
        or sha(PARENT_RUNNER_PATH) != PARENT_RUNNER_SHA256
        or sha(PARENT_RUNTIME_PATH) != PARENT_RUNTIME_SHA256
        or sha(PARENT_SCHEMA_PATH) != PARENT_SCHEMA_SHA256
    ):
        raise ValueError("v5 parent evidence changed")
    validate_failed_v5_provenance()
    runner = _mapping(protocol["candidate_runner"], "candidate runner")
    if runner.get("source_sha256") != sha(Path(__file__)):
        raise ValueError("v6 runner source identity mismatch")
    runtime_path = ROOT / "src/ad_diag/e1_v2_candidate_v6_runtime.py"
    if runner.get("runtime_source_sha256") != sha(runtime_path):
        raise ValueError("v6 runtime source identity mismatch")
    schema = _mapping(protocol["candidate_lock_schema"], "candidate lock schema")
    if schema.get("sha256") != sha(SCHEMA_PATH):
        raise ValueError("v6 lock schema identity mismatch")
    program = frozen_program(protocol)
    identities = _mapping(
        _mapping(protocol["candidate_program"], "program")["identities"], "identities"
    )
    expected_identities = {
        "model_training_search_space_sha256": canonical_hash(model_training_program(program)),
        "feature_schema_sha256": canonical_hash(v4.feature_schema(program)),
        "quantile_crossing_policy_sha256": canonical_hash(QUANTILE_CROSSING_POLICY),
        "quantile_trajectory_contract_sha256": canonical_hash(QUANTILE_TRAJECTORY_CONTRACT),
        "detector_evaluation_program_sha256": canonical_hash(detector_evaluation_program(program)),
        "complete_candidate_program_sha256": canonical_hash(complete_candidate_program(program)),
    }
    if dict(identities) != expected_identities:
        raise ValueError("v6 program identity mismatch")
    if (
        _mapping(protocol["quantile_trajectory_contract"], "trajectory contract")
        != QUANTILE_TRAJECTORY_CONTRACT
    ):
        raise ValueError("v6 quantile trajectory contract mismatch")
    if (
        _mapping(protocol["quantile_crossing_policy"], "crossing policy")
        != QUANTILE_CROSSING_POLICY
    ):
        raise ValueError("v6 crossing policy mismatch")
    if _mapping(protocol["frozen_inputs"], "frozen inputs") != EXPECTED_FROZEN_INPUTS:
        raise ValueError("v6 frozen train/calibration identity mismatch")
    specs = v3.enumerate_candidate_specs({"corrected_candidate_program": program})
    counts = {family: sum(spec.detector == family for spec in specs) for family in FAMILIES}
    if len(specs) != 704 or counts != EXPECTED_COUNTS:
        raise ValueError("v6 candidate counts changed")
    return protocol


def authorize(freeze_commit: str, protocol_sha256: str) -> Mapping[str, object]:
    state = v3.historical._git_state()
    if state["head"] != freeze_commit or not state["clean"]:
        raise PermissionError("v6 execution requires the exact clean authorized commit")
    if sha(PROTOCOL_PATH) != protocol_sha256:
        raise PermissionError("authorized v6 protocol hash mismatch")
    return load_protocol()


def import_v4_bundle(
    configuration: Mapping[str, object], *, deserialize: Callable[[Path], object]
) -> list[dict[str, object]]:
    provenance = v5.validate_v4_bundle(configuration, deserialize=deserialize)
    config_id = str(configuration["identity"])
    target = MODEL_ROOT / config_id
    if target.exists():
        raise RuntimeError("v6 model bundle already exists; exact validation is required")
    target.mkdir(parents=True)
    imported: list[dict[str, object]] = []
    for item in provenance:
        source = ROOT / str(item["source_v4_path"])
        destination = target / source.name
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        shutil.copyfile(source, temporary)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        if sha(temporary) != item["source_v4_sha256"]:
            raise RuntimeError("v4-to-v6 copied model hash mismatch")
        os.replace(temporary, destination)
        imported.append(
            {
                **item,
                "v6_path": str(destination.relative_to(ROOT)).replace("\\", "/"),
                "v6_sha256": sha(destination),
                "reuse_status": "validated_v4_byte_copy",
            }
        )
    atomic_json(
        target / "manifest.json",
        {
            "kind": "e1_v2_v6_model_bundle",
            "status": "COMPLETE",
            "partial": False,
            "configuration": dict(configuration),
            "models": imported,
        },
    )
    return imported


def diagnostics_are_selection_inert(
    rows: Sequence[Mapping[str, object]], protocol: Mapping[str, object]
) -> tuple[dict[str, dict[str, object]], dict[str, object]]:
    return v5.diagnostics_are_selection_inert(rows, protocol)


def validate_lock_payload(lock: Mapping[str, object]) -> None:
    schema = _mapping(load_json(SCHEMA_PATH), "v6 lock schema")
    required = {str(value) for value in _sequence(schema["required"], "schema required")}
    if set(lock) != required:
        raise ValueError("v6 lock has unknown or missing top-level fields")
    if (
        lock.get("kind") != "e1_v2_v6_candidate_lock"
        or lock.get("schema_version") != "e1-v2-candidate-lock-v6"
        or lock.get("status") != "COMPLETE"
        or lock.get("partial") is not False
        or lock.get("successful_completion") is not True
    ):
        raise ValueError("v6 lock completion state is invalid")
    protocol = load_protocol()
    identities = _mapping(
        _mapping(protocol["candidate_program"], "program")["identities"], "identities"
    )
    expected = {
        "protocol_sha256": sha(PROTOCOL_PATH),
        "runner_source_sha256": sha(Path(__file__)),
        "runtime_source_sha256": sha(ROOT / "src/ad_diag/e1_v2_candidate_v6_runtime.py"),
        "candidate_lock_schema_sha256": sha(SCHEMA_PATH),
        "model_training_search_space_sha256": identities["model_training_search_space_sha256"],
        "detector_evaluation_program_sha256": identities["detector_evaluation_program_sha256"],
        "candidate_program_sha256": identities["complete_candidate_program_sha256"],
        "feature_schema_sha256": identities["feature_schema_sha256"],
        "quantile_trajectory_contract_sha256": identities["quantile_trajectory_contract_sha256"],
    }
    if any(lock.get(name) != value for name, value in expected.items()):
        raise ValueError("v6 lock frozen identity mismatch")
    if _mapping(lock["candidate_counts"], "candidate counts") != {
        "total": 704,
        "per_family": EXPECTED_COUNTS,
    }:
        raise ValueError("v6 lock candidate counts mismatch")
    if set(_mapping(lock["family_selections"], "family selections")) != set(FAMILIES):
        raise ValueError("v6 lock requires exactly D0-D5 selections")
    trajectory = _mapping(lock["quantile_trajectory_contract"], "trajectory contract")
    if (
        trajectory.get("identity_sha256") != canonical_hash(QUANTILE_TRAJECTORY_CONTRACT)
        or trajectory.get("contract") != QUANTILE_TRAJECTORY_CONTRACT
        or trajectory.get("all_case_bindings_validated") is not True
    ):
        raise ValueError("v6 quantile trajectory evidence mismatch")
    provenance = _sequence(lock["model_provenance"], "model provenance")
    if len(provenance) != 36:
        raise ValueError("v6 lock must bind 36 model provenance rows")
    for item in provenance:
        row = _mapping(item, "model provenance row")
        target = ROOT / str(row["v6_path"])
        if not target.is_file() or sha(target) != row.get("v6_sha256"):
            raise ValueError("v6 model provenance hash mismatch")
        if row.get("reuse_status") == "validated_v4_byte_copy":
            source = ROOT / str(row["source_v4_path"])
            if (
                not source.is_file()
                or sha(source) != row.get("source_v4_sha256")
                or row.get("source_v4_sha256") != row.get("v6_sha256")
                or row.get("source_v4_run_identity") != v5.FAILED_V4_RUN_IDENTITY
            ):
                raise ValueError("v6 reused model provenance mismatch")
    for name in (
        "candidate_metrics_artifact",
        "per_case_evidence_artifact",
        "quantile_prediction_evidence_artifact",
        "crossing_diagnostics_artifact",
    ):
        artifact = _mapping(lock[name], name)
        path = ROOT / str(artifact["path"])
        if not path.is_file() or sha(path) != artifact.get("sha256"):
            raise ValueError(f"{name} hash mismatch")
    access = _mapping(lock["access_attestations"], "access attestations")
    if any(
        access.get(name) is not False
        for name in ("dev_accessed", "validation_accessed", "E10_accessed", "E11_accessed")
    ):
        raise PermissionError("v6 lock reports prohibited access")


def write_candidate_lock(path: Path, payload: Mapping[str, object]) -> None:
    if path.exists():
        raise RuntimeError("completed v6 candidate lock is immutable")
    validate_lock_payload(payload)
    atomic_json(path, dict(payload))
    validate_lock_payload(_mapping(load_json(path), "published v6 lock"))


def dry_run(freeze_commit: str, protocol_sha256: str) -> Mapping[str, object]:
    protocol = authorize(freeze_commit, protocol_sha256)
    parent_result = v4.dry_run(freeze_commit, v5.PARENT_PROTOCOL_SHA256)
    identities = _mapping(
        _mapping(protocol["candidate_program"], "program")["identities"], "identities"
    )
    return {
        **parent_result,
        **identities,
        "candidate_execution_occurred": False,
        "failed_v5_provenance_valid": True,
    }


def execute_candidate_program(freeze_commit: str, protocol_sha256: str) -> Mapping[str, object]:
    authorize(freeze_commit, protocol_sha256)
    from ad_diag.e1_v2_candidate_v6_runtime import execute_frozen_v6

    return execute_frozen_v6(freeze_commit, protocol_sha256)


def verify_lock(freeze_commit: str, protocol_sha256: str) -> Mapping[str, object]:
    authorize(freeze_commit, protocol_sha256)
    lock = _mapping(load_json(LOCK_PATH), "v6 candidate lock")
    validate_lock_payload(lock)
    if lock.get("freeze_commit") != freeze_commit or lock.get("protocol_sha256") != protocol_sha256:
        raise ValueError("v6 candidate lock authorization mismatch")
    return lock


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E1-v2 v6 quantile-trajectory contract amendment")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("verify-amended-protocol")
    for name in ("dry-run", "execute", "verify-lock"):
        command = subparsers.add_parser(name)
        command.add_argument("--frozen-commit", required=True)
        command.add_argument("--protocol-sha256", required=True)
    options = parser.parse_args(argv)
    if options.command == "verify-amended-protocol":
        protocol = load_protocol()
        result: Mapping[str, object] = {
            "protocol": protocol["protocol_identifier"],
            "sha256": sha(PROTOCOL_PATH),
            "status": protocol["status"],
        }
    elif options.command == "dry-run":
        result = dry_run(options.frozen_commit, options.protocol_sha256)
    elif options.command == "execute":
        result = execute_candidate_program(options.frozen_commit, options.protocol_sha256)
    else:
        result = verify_lock(options.frozen_commit, options.protocol_sha256)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
