from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ad_diag import e1_v2_candidate_v3 as v3
from ad_diag import e1_v2_candidate_v4 as v4
from ad_diag.e1_v2 import canonical_hash
from ad_diag.util import ROOT, atomic_json, load_json, sha

PROTOCOL_PATH = ROOT / "artifacts/manifests/e1_v2_preregistration_v5.json"
SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_candidate_lock_schema_v5.json"
PARENT_PROTOCOL_PATH = ROOT / "artifacts/manifests/e1_v2_preregistration_v4.json"
PARENT_RUNNER_PATH = ROOT / "src/ad_diag/e1_v2_candidate_v4.py"
PARENT_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_candidate_lock_schema_v4.json"
PARENT_COMMIT = "dd98bd1e0941517b98257132bc49daaa2ee620b5"
PARENT_PROTOCOL_SHA256 = "4ed6af86b4f27f2435530d0ea7511e067bf3dfe8ca2bd51b9acd2b34c038f7e1"
PARENT_RUNNER_SHA256 = "53749bb51df975a13d32c62aa32680c095168329e02d7c0c8b8ccb6b519aee08"
PARENT_SCHEMA_SHA256 = "dc827f10f35884acba2b5f6d2b8f93064f6cc4f2e1673c62d8e0911bd3c924b1"
FAILED_V4_RUN_IDENTITY = "8a02d1cdb00a4bb8b9bdca86adbb831d575a1236aed70fec8fa0b3bdc185c99f"
PROTOCOL_VERSION = "e1-v2-preregistration-v5"
PROTOCOL_IDENTIFIER = "ad-diag-e1-v2-quantile-rearrangement-amendment"
CACHE_ROOT = ROOT / "artifacts/cache/e1_v2_v5"
LOCK_PATH = CACHE_ROOT / "candidate_lock.json"
RUN_PATH = CACHE_ROOT / "candidate_run.json"
METRICS_PATH = CACHE_ROOT / "candidate_metrics.json"
CASE_EVIDENCE_PATH = CACHE_ROOT / "candidate_case_evidence.json"
PREDICTION_EVIDENCE_PATH = CACHE_ROOT / "quantile_prediction_evidence.json"
CROSSING_DIAGNOSTICS_PATH = CACHE_ROOT / "quantile_crossing_diagnostics.json"
MODEL_ROOT = CACHE_ROOT / "models"
V4_MODEL_ROOT = ROOT / "artifacts/cache/e1_v2_v4/models"
V4_CACHE_ROOT = ROOT / "artifacts/cache/e1_v2_v4"
FAMILIES = v4.FAMILIES
GPU_FAMILIES = v4.GPU_FAMILIES
EXPECTED_COUNTS = v4.EXPECTED_COUNTS
QUANTILES = ("0.1", "0.5", "0.9")
EXPECTED_FROZEN_INPUTS = {
    "source_sha256": "6caf05354f62df4f203f8e2d92f7f03f981af73cc8485720b2cc7eb94147b1be",
    "train_partition_sha256": "8756d7731a0cbb1e5c623f2daa3fcba0f2875657d2862e6b7cb4698e1a97e41f",
    "train_campaign_ids_sha256": "2cba9600ec78405095811b09910b7613342b0ca04d11f1ff58d0c028e10b2f47",
    "calibration_partition_sha256": "2f2376c371e203ef1978e591273910660adf620f6b9bfa71f9360aaeed8ab8a3",
    "calibration_campaign_ids_sha256": "f9d9ff21f5a5912315cdd797a548a77b1fb97d9d10f7777aba136582bf3dad3f",
    "campaign_overlap": 0,
}

QUANTILE_CROSSING_POLICY = {
    "identifier": "pointwise-monotone-rearrangement-v1",
    "finite_values_required": True,
    "input_order": ["raw_q10", "raw_q50", "raw_q90"],
    "operation": "stable ascending numeric sort at every prediction point",
    "output_assignment": ["adjusted_q10", "adjusted_q50", "adjusted_q90"],
    "postcondition": "adjusted_q10 <= adjusted_q50 <= adjusted_q90",
    "multiset_preserved": True,
    "applies_before": ["D2", "D3", "D4"],
    "selection_use": "diagnostics excluded from eligibility, ranking, and tie-breaking",
}

PREDICTION_EVIDENCE_SCHEMA = {
    "version": "e1-v2-v5-quantile-prediction-evidence-v1",
    "required": [
        "model_configuration_id",
        "campaign_id",
        "raw_q10",
        "raw_q50",
        "raw_q90",
        "adjusted_q10",
        "adjusted_q50",
        "adjusted_q90",
        "q10_gt_q50",
        "q50_gt_q90",
        "q10_gt_q90",
        "rearrangement_applied",
        "raw_prediction_sha256",
        "adjusted_prediction_sha256",
    ],
}


@dataclass(frozen=True)
class RearrangedQuantiles:
    raw_q10: list[float]
    raw_q50: list[float]
    raw_q90: list[float]
    adjusted_q10: list[float]
    adjusted_q50: list[float]
    adjusted_q90: list[float]
    q10_gt_q50: list[bool]
    q50_gt_q90: list[bool]
    q10_gt_q90: list[bool]
    raw_sha256: str
    adjusted_sha256: str


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be an object")
    return value


def _sequence(value: object, label: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"{label} must be an array")
    return value


def _float_list(values: Sequence[object], label: str) -> list[float]:
    result: list[float] = []
    for value in values:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise TypeError(f"{label} predictions must be numeric")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{label} predictions must be finite")
        result.append(number)
    return result


def rearrange_quantiles(
    raw_q10: Sequence[object], raw_q50: Sequence[object], raw_q90: Sequence[object]
) -> RearrangedQuantiles:
    """Apply the frozen pointwise monotone rearrangement without using labels."""
    q10 = _float_list(raw_q10, "q10")
    q50 = _float_list(raw_q50, "q50")
    q90 = _float_list(raw_q90, "q90")
    if len(q10) != len(q50) or len(q10) != len(q90):
        raise ValueError("q10, q50, and q90 must have identical lengths")
    adjusted = [sorted(values) for values in zip(q10, q50, q90, strict=True)]
    low = [values[0] for values in adjusted]
    median = [values[1] for values in adjusted]
    high = [values[2] for values in adjusted]
    if any(a > b or b > c for a, b, c in zip(low, median, high, strict=True)):
        raise RuntimeError("quantile rearrangement postcondition failed")
    raw_payload = {"q10": q10, "q50": q50, "q90": q90}
    adjusted_payload = {"q10": low, "q50": median, "q90": high}
    return RearrangedQuantiles(
        q10,
        q50,
        q90,
        low,
        median,
        high,
        [a > b for a, b in zip(q10, q50, strict=True)],
        [b > c for b, c in zip(q50, q90, strict=True)],
        [a > c for a, c in zip(q10, q90, strict=True)],
        canonical_hash(raw_payload),
        canonical_hash(adjusted_payload),
    )


def crossing_diagnostics(values: RearrangedQuantiles) -> dict[str, object]:
    total = len(values.raw_q10)
    q10_q50 = [max(a - b, 0.0) for a, b in zip(values.raw_q10, values.raw_q50, strict=True)]
    q50_q90 = [max(b - c, 0.0) for b, c in zip(values.raw_q50, values.raw_q90, strict=True)]
    q10_q90 = [max(a - c, 0.0) for a, c in zip(values.raw_q10, values.raw_q90, strict=True)]
    any_crossing = [
        a or b or c
        for a, b, c in zip(values.q10_gt_q50, values.q50_gt_q90, values.q10_gt_q90, strict=True)
    ]
    positive = [value for value in (*q10_q50, *q50_q90, *q10_q90) if value > 0]

    def count_rate(flags: Sequence[bool]) -> tuple[int, float]:
        count = sum(flags)
        return count, 0.0 if total == 0 else count / total

    any_count, any_rate = count_rate(any_crossing)
    a_count, a_rate = count_rate(values.q10_gt_q50)
    b_count, b_rate = count_rate(values.q50_gt_q90)
    c_count, c_rate = count_rate(values.q10_gt_q90)
    return {
        "total_prediction_count": total,
        "any_crossing_count": any_count,
        "any_crossing_rate": any_rate,
        "raw_q10_gt_raw_q50_count": a_count,
        "raw_q10_gt_raw_q50_rate": a_rate,
        "raw_q50_gt_raw_q90_count": b_count,
        "raw_q50_gt_raw_q90_rate": b_rate,
        "raw_q10_gt_raw_q90_count": c_count,
        "raw_q10_gt_raw_q90_rate": c_rate,
        "max_q10_q50_violation": max(q10_q50, default=0.0),
        "max_q50_q90_violation": max(q50_q90, default=0.0),
        "max_q10_q90_violation": max(q10_q90, default=0.0),
        "mean_positive_violation": 0.0 if not positive else sum(positive) / len(positive),
        "adjusted_value_postcondition_pass": all(
            a <= b <= c
            for a, b, c in zip(
                values.adjusted_q10,
                values.adjusted_q50,
                values.adjusted_q90,
                strict=True,
            )
        ),
        "raw_prediction_sha256": values.raw_sha256,
        "adjusted_prediction_sha256": values.adjusted_sha256,
    }


def prediction_evidence_record(
    model_configuration_id: str, campaign_id: str, values: RearrangedQuantiles
) -> dict[str, object]:
    return {
        "model_configuration_id": model_configuration_id,
        "campaign_id": campaign_id,
        "raw_q10": values.raw_q10,
        "raw_q50": values.raw_q50,
        "raw_q90": values.raw_q90,
        "adjusted_q10": values.adjusted_q10,
        "adjusted_q50": values.adjusted_q50,
        "adjusted_q90": values.adjusted_q90,
        "q10_gt_q50": values.q10_gt_q50,
        "q50_gt_q90": values.q50_gt_q90,
        "q10_gt_q90": values.q10_gt_q90,
        "rearrangement_applied": any(
            a or b or c
            for a, b, c in zip(values.q10_gt_q50, values.q50_gt_q90, values.q10_gt_q90, strict=True)
        ),
        "raw_prediction_sha256": values.raw_sha256,
        "adjusted_prediction_sha256": values.adjusted_sha256,
    }


def model_training_program(program: Mapping[str, object]) -> dict[str, object]:
    return {
        "families": program["families"],
        "quantiles": program["quantiles"],
        "model_seeds": program["model_seeds"],
        "compute_budget": program["compute_budget"],
        "fit_role": program["fit_role"],
        "selection_role": program["selection_role"],
    }


def detector_evaluation_program(program: Mapping[str, object]) -> dict[str, object]:
    return {
        "families": program["families"],
        "candidate_count": program["candidate_count"],
        "calibration_fault_contract": program["calibration_fault_contract"],
        "quantile_crossing_policy_sha256": canonical_hash(QUANTILE_CROSSING_POLICY),
        "D2_interval": "adjusted_q10 <= observed <= adjusted_q90",
        "D3_D4_residual": "(adjusted_q50-observed)/max(adjusted_q50-adjusted_q10,1.0)",
    }


def complete_candidate_program(program: Mapping[str, object]) -> dict[str, object]:
    return {
        "model_training_search_space_sha256": canonical_hash(model_training_program(program)),
        "detector_evaluation_program_sha256": canonical_hash(detector_evaluation_program(program)),
        "candidate_counts": {**EXPECTED_COUNTS, "total": 704},
    }


def v4_partial_cache_inventory_sha256() -> str:
    rows = [
        {
            "path": str(path.relative_to(V4_CACHE_ROOT)).replace("\\", "/"),
            "sha256": sha(path),
            "size": path.stat().st_size,
        }
        for path in sorted(V4_CACHE_ROOT.rglob("*"))
        if path.is_file()
    ]
    return canonical_hash(rows)


def frozen_program(protocol: Mapping[str, object]) -> Mapping[str, object]:
    program = _mapping(protocol["candidate_program"], "candidate program")
    parent_protocol = _mapping(load_json(PARENT_PROTOCOL_PATH), "v4 protocol")
    parent_program = v4.candidate_program(parent_protocol)
    if program.get("unchanged_v4_program_sha256") != canonical_hash(parent_program):
        raise ValueError("v5 changed the v4 program binding")
    return parent_program


def load_protocol(path: Path = PROTOCOL_PATH) -> Mapping[str, object]:
    protocol = _mapping(load_json(path), "v5 protocol")
    if (
        protocol.get("protocol_version") != PROTOCOL_VERSION
        or protocol.get("protocol_identifier") != PROTOCOL_IDENTIFIER
        or protocol.get("status") != "FROZEN"
    ):
        raise ValueError("v5 protocol identity or state is invalid")
    parent = _mapping(protocol["parent_v4"], "parent v4")
    expected_parent = {
        "freeze_commit": PARENT_COMMIT,
        "protocol_sha256": PARENT_PROTOCOL_SHA256,
        "runner_sha256": PARENT_RUNNER_SHA256,
        "lock_schema_sha256": PARENT_SCHEMA_SHA256,
        "failed_run_identity": FAILED_V4_RUN_IDENTITY,
    }
    if any(parent.get(name) != value for name, value in expected_parent.items()):
        raise ValueError("v5 parent identity mismatch")
    if (
        sha(PARENT_PROTOCOL_PATH) != PARENT_PROTOCOL_SHA256
        or sha(PARENT_RUNNER_PATH) != PARENT_RUNNER_SHA256
        or sha(PARENT_SCHEMA_PATH) != PARENT_SCHEMA_SHA256
    ):
        raise ValueError("v4 parent evidence changed")
    runner = _mapping(protocol["candidate_runner"], "candidate runner")
    if runner.get("source_sha256") != sha(Path(__file__)):
        raise ValueError("v5 runner source identity mismatch")
    schema = _mapping(protocol["candidate_lock_schema"], "candidate lock schema")
    if schema.get("sha256") != sha(SCHEMA_PATH):
        raise ValueError("v5 lock schema identity mismatch")
    program = _mapping(protocol["candidate_program"], "candidate program")
    frozen = frozen_program(protocol)
    identities = _mapping(program["identities"], "program identities")
    expected_identities = {
        "model_training_search_space_sha256": canonical_hash(model_training_program(frozen)),
        "feature_schema_sha256": canonical_hash(v4.feature_schema(frozen)),
        "quantile_crossing_policy_sha256": canonical_hash(QUANTILE_CROSSING_POLICY),
        "detector_evaluation_program_sha256": canonical_hash(detector_evaluation_program(frozen)),
        "complete_candidate_program_sha256": canonical_hash(complete_candidate_program(frozen)),
    }
    if dict(identities) != expected_identities:
        raise ValueError("v5 program identity mismatch")
    if (
        _mapping(protocol["quantile_crossing_policy"], "crossing policy")
        != QUANTILE_CROSSING_POLICY
    ):
        raise ValueError("v5 crossing policy mismatch")
    if _mapping(protocol["frozen_inputs"], "frozen inputs") != EXPECTED_FROZEN_INPUTS:
        raise ValueError("v5 frozen train/calibration identity mismatch")
    reuse = _mapping(protocol["cache_reuse"], "cache reuse")
    run_path = V4_CACHE_ROOT / "candidate_run.json"
    failed_run = _mapping(load_json(run_path), "v4 failed run")
    if (
        failed_run.get("identity") != FAILED_V4_RUN_IDENTITY
        or failed_run.get("status") != "RUNNING"
        or failed_run.get("partial") is not True
        or reuse.get("source_failed_run_manifest_sha256") != sha(run_path)
        or reuse.get("source_partial_cache_inventory_sha256") != v4_partial_cache_inventory_sha256()
    ):
        raise ValueError("v4 failed-run cache provenance mismatch")
    specs = v3.enumerate_candidate_specs({"corrected_candidate_program": frozen})
    counts = {family: sum(spec.detector == family for spec in specs) for family in FAMILIES}
    if len(specs) != 704 or counts != EXPECTED_COUNTS:
        raise ValueError("v5 candidate counts changed")
    return protocol


def authorize(freeze_commit: str, protocol_sha256: str) -> Mapping[str, object]:
    state = v3.historical._git_state()
    if state["head"] != freeze_commit or not state["clean"]:
        raise PermissionError("v5 execution requires the exact clean authorized commit")
    if sha(PROTOCOL_PATH) != protocol_sha256:
        raise PermissionError("authorized v5 protocol hash mismatch")
    return load_protocol()


def _v4_bundle_identity(configuration: Mapping[str, object]) -> str:
    return canonical_hash(
        {
            "run_identity": FAILED_V4_RUN_IDENTITY,
            "configuration": configuration,
            "quantiles": [0.1, 0.5, 0.9],
        }
    )


def validate_v4_bundle(
    configuration: Mapping[str, object],
    *,
    deserialize: Callable[[Path], object],
) -> list[dict[str, object]]:
    """Validate a v4 model bundle without reading any prediction or metric artifact."""
    protocol = load_protocol()
    source_environment = _mapping(
        _mapping(protocol["cache_reuse"], "cache reuse")["source_environment"],
        "source environment",
    )
    if source_environment != {
        "gpu": "NVIDIA GeForce RTX 4090 Laptop GPU",
        "cuda": "12.8",
        "nccl": "2.26.2",
        "lightgbm_version": v3.historical.EXPECTED_LIGHTGBM_VERSION,
        "lightgbm_library_sha256": v3.historical.EXPECTED_LIGHTGBM_LIBRARY_SHA256,
        "device_type": "cuda",
        "gpu_device_id": 0,
        "num_gpu": 1,
    }:
        raise ValueError("v4 source environment provenance mismatch")
    configs = v3.model_configurations({"corrected_candidate_program": frozen_program(protocol)})
    matches = [item for item in configs if item == configuration]
    if len(matches) != 1:
        raise ValueError("model configuration is outside the frozen v4 search space")
    config_id = str(configuration["identity"])
    root = V4_MODEL_ROOT / config_id
    manifest_path = root / "manifest.json"
    manifest = _mapping(load_json(manifest_path), "v4 model manifest")
    if (
        manifest.get("kind") != "e1_v2_v4_model_bundle"
        or manifest.get("status") != "COMPLETE"
        or manifest.get("partial") is not False
        or manifest.get("identity") != _v4_bundle_identity(configuration)
    ):
        raise ValueError("v4 model bundle identity or completion mismatch")
    expected_names = {"manifest.json", "q0_1.txt", "q0_5.txt", "q0_9.txt"}
    if not root.is_dir() or {path.name for path in root.iterdir()} != expected_names:
        raise ValueError("v4 model bundle file set mismatch")
    models = _mapping(manifest["models"], "v4 models")
    if set(models) != set(QUANTILES):
        raise ValueError("v4 model bundle quantile set mismatch")
    result: list[dict[str, object]] = []
    for quantile in QUANTILES:
        path = root / f"q{quantile.replace('.', '_')}.txt"
        digest = models[quantile]
        if not isinstance(digest, str) or sha(path) != digest:
            raise ValueError("v4 model file hash mismatch")
        deserialize(path)
        result.append(
            {
                "model_configuration_id": config_id,
                "quantile": quantile,
                "source_v4_path": str(path.relative_to(ROOT)).replace("\\", "/"),
                "source_v4_sha256": digest,
                "source_v4_bundle_identity": str(manifest["identity"]),
                "source_v4_run_identity": FAILED_V4_RUN_IDENTITY,
            }
        )
    return result


def import_v4_bundle(
    configuration: Mapping[str, object],
    *,
    deserialize: Callable[[Path], object],
) -> list[dict[str, object]]:
    provenance = validate_v4_bundle(configuration, deserialize=deserialize)
    config_id = str(configuration["identity"])
    target = MODEL_ROOT / config_id
    if target.exists():
        raise RuntimeError(
            "v5 model bundle already exists; explicit identity validation is required"
        )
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
            raise RuntimeError("v4-to-v5 copied model hash mismatch")
        os.replace(temporary, destination)
        imported.append(
            {
                **item,
                "v5_path": str(destination.relative_to(ROOT)).replace("\\", "/"),
                "v5_sha256": sha(destination),
                "reuse_status": "validated_v4_byte_copy",
            }
        )
    atomic_json(
        target / "manifest.json",
        {
            "kind": "e1_v2_v5_model_bundle",
            "status": "COMPLETE",
            "partial": False,
            "identity": canonical_hash(
                {
                    "configuration": configuration,
                    "source_v4_run_identity": FAILED_V4_RUN_IDENTITY,
                    "models": imported,
                }
            ),
            "configuration": dict(configuration),
            "models": imported,
        },
    )
    return imported


def diagnostics_are_selection_inert(
    rows: Sequence[Mapping[str, object]], protocol: Mapping[str, object]
) -> tuple[dict[str, dict[str, object]], dict[str, object]]:
    families = v4.select_family_representatives(rows, protocol)
    return families, v4.select_global_primary(families)


def evaluate_adjusted_candidate(
    spec: v3.CandidateSpec, cases: Sequence[v3.CalibrationCase]
) -> dict[str, object]:
    if spec.detector in GPU_FAMILIES:
        for case in cases:
            if case.lower is None or case.median is None or case.upper is None:
                raise ValueError("D2-D4 require adjusted q10/q50/q90 values")
            values = rearrange_quantiles(
                _sequence(case.lower, "adjusted q10"),
                _sequence(case.median, "adjusted q50"),
                _sequence(case.upper, "adjusted q90"),
            )
            if (
                values.raw_q10 != values.adjusted_q10
                or values.raw_q50 != values.adjusted_q50
                or values.raw_q90 != values.adjusted_q90
            ):
                raise ValueError("D2-D4 received quantiles before rearrangement")
    return v3.evaluate_candidate(spec, cases)


def reject_v4_evaluation_artifact(path: Path) -> None:
    prohibited = {
        "candidate_metrics.json",
        "candidate_case_evidence.json",
        "quantile_prediction_evidence.json",
        "quantile_crossing_diagnostics.json",
        "candidate_lock.json",
    }
    if path.name in prohibited:
        raise PermissionError(
            "v4 metrics, predictions, selections, and evaluation artifacts cannot be reused"
        )


def validate_lock_payload(lock: Mapping[str, object]) -> None:
    schema = _mapping(load_json(SCHEMA_PATH), "v5 lock schema")
    required = {str(value) for value in _sequence(schema["required"], "schema required")}
    if set(lock) != required:
        raise ValueError("v5 lock has unknown or missing top-level fields")
    if (
        lock.get("kind") != "e1_v2_v5_candidate_lock"
        or lock.get("schema_version") != "e1-v2-candidate-lock-v5"
        or lock.get("status") != "COMPLETE"
        or lock.get("partial") is not False
        or lock.get("successful_completion") is not True
    ):
        raise ValueError("v5 lock completion state is invalid")
    protocol = load_protocol()
    identities = _mapping(
        _mapping(protocol["candidate_program"], "program")["identities"], "identities"
    )
    expected = {
        "protocol_sha256": sha(PROTOCOL_PATH),
        "runner_source_sha256": sha(Path(__file__)),
        "runtime_source_sha256": sha(ROOT / "src/ad_diag/e1_v2_candidate_v5_runtime.py"),
        "candidate_lock_schema_sha256": sha(SCHEMA_PATH),
        "model_training_search_space_sha256": identities["model_training_search_space_sha256"],
        "detector_evaluation_program_sha256": identities["detector_evaluation_program_sha256"],
        "candidate_program_sha256": identities["complete_candidate_program_sha256"],
        "feature_schema_sha256": identities["feature_schema_sha256"],
    }
    if any(lock.get(name) != value for name, value in expected.items()):
        raise ValueError("v5 lock frozen identity mismatch")
    counts = _mapping(lock["candidate_counts"], "candidate counts")
    if counts != {"total": 704, "per_family": EXPECTED_COUNTS}:
        raise ValueError("v5 lock candidate counts mismatch")
    selections = _mapping(lock["family_selections"], "family selections")
    if set(selections) != set(FAMILIES):
        raise ValueError("v5 lock requires exactly D0-D5 selections")
    policy = _mapping(lock["quantile_crossing_policy"], "crossing policy")
    if (
        policy.get("identity_sha256") != canonical_hash(QUANTILE_CROSSING_POLICY)
        or policy.get("contract") != QUANTILE_CROSSING_POLICY
        or any(
            policy.get(name) is not True
            for name in (
                "applied_before_D2_D3_D4",
                "finite_values_validated",
                "monotonicity_postcondition_passed",
            )
        )
    ):
        raise ValueError("v5 crossing-policy evidence mismatch")
    provenance = _sequence(lock["model_provenance"], "model provenance")
    if len(provenance) != 36:
        raise ValueError("v5 lock must bind 36 model provenance rows")
    for item in provenance:
        row = _mapping(item, "model provenance row")
        target = ROOT / str(row["v5_path"])
        if not target.is_file() or sha(target) != row.get("v5_sha256"):
            raise ValueError("v5 model provenance hash mismatch")
        if row.get("reuse_status") == "validated_v4_byte_copy":
            source = ROOT / str(row["source_v4_path"])
            if (
                not source.is_file()
                or sha(source) != row.get("source_v4_sha256")
                or row.get("source_v4_sha256") != row.get("v5_sha256")
                or row.get("source_v4_run_identity") != FAILED_V4_RUN_IDENTITY
            ):
                raise ValueError("v5 reused model provenance mismatch")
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
        raise PermissionError("v5 lock reports prohibited access")


def write_candidate_lock(path: Path, payload: Mapping[str, object]) -> None:
    if path.exists():
        raise RuntimeError("completed v5 candidate lock is immutable")
    validate_lock_payload(payload)
    atomic_json(path, dict(payload))
    validate_lock_payload(_mapping(load_json(path), "published v5 lock"))


def dry_run(freeze_commit: str, protocol_sha256: str) -> Mapping[str, object]:
    protocol = authorize(freeze_commit, protocol_sha256)
    parent_result = v4.dry_run(freeze_commit, PARENT_PROTOCOL_SHA256)
    identities = _mapping(
        _mapping(protocol["candidate_program"], "program")["identities"], "identities"
    )
    return {
        **parent_result,
        **identities,
        "quantile_crossing_policy_sha256": canonical_hash(QUANTILE_CROSSING_POLICY),
        "v4_reusable_bundle_limit": 11,
        "candidate_execution_occurred": False,
    }


def execute_candidate_program(freeze_commit: str, protocol_sha256: str) -> Mapping[str, object]:
    """Execute only after a later turn authorizes the exact v5 freeze.

    The implementation is deliberately gated here. It imports the separately frozen
    execution engine only after authorization, ensuring amendment verification never
    initializes CUDA or reads predictions.
    """
    authorize(freeze_commit, protocol_sha256)
    from ad_diag.e1_v2_candidate_v5_runtime import execute_frozen_v5

    return execute_frozen_v5(freeze_commit, protocol_sha256)


def verify_lock(freeze_commit: str, protocol_sha256: str) -> Mapping[str, object]:
    authorize(freeze_commit, protocol_sha256)
    lock = _mapping(load_json(LOCK_PATH), "v5 candidate lock")
    validate_lock_payload(lock)
    if lock.get("freeze_commit") != freeze_commit or lock.get("protocol_sha256") != protocol_sha256:
        raise ValueError("v5 candidate lock authorization mismatch")
    if lock.get("runner_source_sha256") != sha(Path(__file__)):
        raise ValueError("v5 candidate lock runner mismatch")
    if lock.get("candidate_lock_schema_sha256") != sha(SCHEMA_PATH):
        raise ValueError("v5 candidate lock schema mismatch")
    access = _mapping(lock["access_attestations"], "access attestations")
    if any(
        access.get(name) is not False
        for name in ("validation_accessed", "E10_accessed", "E11_accessed")
    ):
        raise PermissionError("v5 lock reports prohibited access")
    return lock


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E1-v2 v5 quantile-rearrangement amendment")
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
