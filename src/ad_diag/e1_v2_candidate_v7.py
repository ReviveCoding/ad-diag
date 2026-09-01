from __future__ import annotations

import argparse
import json
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from ad_diag import e1_v2_candidate_v6 as v6
from ad_diag.e1_v2 import canonical_hash
from ad_diag.util import atomic_json, load_json, sha

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = ROOT / "artifacts/manifests/e1_v2_preregistration_v7.json"
SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_candidate_lock_schema_v7.json"
V6_INVENTORY_PATH = ROOT / "artifacts/manifests/e1_v2_failed_v6_inventory.json"
V6_CACHE_ROOT = ROOT / "artifacts/cache/e1_v2_v6"
CACHE_ROOT = ROOT / "artifacts/cache/e1_v2_v7"
LOCK_PATH = CACHE_ROOT / "candidate_lock.json"

PROTOCOL_IDENTIFIER = "ad-diag-e1-v2-candidate-lock-provenance-amendment"
PROTOCOL_VERSION = "e1-v2-preregistration-v7"
PARENT_V6_COMMIT = "df3fc0b1dd32fe513e6f96f582d8fa7924ef9a1a"
PARENT_V6_PROTOCOL_SHA256 = "8862932fa8309ddfd2acc55257c18ee345188b5a3aa63c0660fe179a1b6a65ed"
FAILED_V6_RUN_IDENTITY = "892742200615d6eed50fe9515cd554ced7eaadf3595afb63f29f270b0e327eab"
FAILED_V6_INVENTORY_SHA256 = "b44b492c5c40551faa063567900a2bdb100253be8133502c621840e65bfc084d"
EXPECTED_COUNTS = {"D0": 98, "D1": 54, "D2": 36, "D3": 144, "D4": 360, "D5": 12}

# This is the single authoritative top-level contract used by the runtime and checked
# against the JSON Schema. Historical provenance is explicit and never represented by
# ambiguous parent_vN aliases.
LOCK_TOP_LEVEL_FIELDS = frozenset(
    {
        "kind",
        "schema_version",
        "lock_identity",
        "status",
        "partial",
        "successful_completion",
        "created_at",
        "freeze_commit",
        "protocol_identifier",
        "protocol_sha256",
        "runner_source_sha256",
        "runtime_source_sha256",
        "candidate_lock_schema_sha256",
        "provenance_contract_sha256",
        "v6_reuse_contract_sha256",
        "provenance",
        "train_input",
        "calibration_input",
        "campaign_isolation",
        "candidate_counts",
        "compute_budget",
        "acceptance_gates",
        "family_selection_rule",
        "global_selection_rule",
        "family_selections",
        "primary_selection",
        "model_training_search_space_sha256",
        "detector_evaluation_program_sha256",
        "candidate_program_sha256",
        "feature_schema_sha256",
        "quantile_crossing_policy",
        "quantile_trajectory_contract",
        "fitted_model_artifact_hashes",
        "candidate_metrics_artifact",
        "per_case_evidence_artifact",
        "quantile_prediction_evidence_artifact",
        "crossing_diagnostics_artifact",
        "reuse_inventory",
        "cuda",
        "lightgbm",
        "access_attestations",
        "atomic_completion",
    }
)

PROVENANCE_CONTRACT = {
    "identifier": "e1-v2-v7-explicit-provenance-v1",
    "top_level_fields": sorted(LOCK_TOP_LEVEL_FIELDS),
    "nodes": ["v3", "v4", "failed_v5", "failed_v6", "v7"],
    "rule": "each node is explicit inside provenance; parent_vN aliases are forbidden",
}

V6_REUSE_CONTRACT = {
    "identifier": "e1-v2-v6-non-lock-byte-reuse-v1",
    "source_status": "FAILED_LOCK_PUBLICATION",
    "source_lock_required_absent": True,
    "copy": "atomic byte-for-byte copy with source and destination SHA-256 equality",
    "reusable": [
        "models",
        "candidate_metrics",
        "per_case_evidence",
        "quantile_prediction_evidence",
        "crossing_diagnostics",
    ],
    "not_reusable": ["candidate_lock", "run_completion_state", "executor_log"],
    "invalid_component_action": "recompute only the exact frozen component",
    "retuning_permitted": False,
}

V4_BASE_LOCK_FIELDS = frozenset(
    {
        "kind",
        "schema_version",
        "lock_identity",
        "status",
        "partial",
        "successful_completion",
        "created_at",
        "freeze_commit",
        "parent_v3",
        "protocol_identifier",
        "protocol_sha256",
        "runner_source_sha256",
        "candidate_lock_schema_sha256",
        "candidate_program_sha256",
        "search_space_sha256",
        "feature_schema_sha256",
        "train_input",
        "calibration_input",
        "campaign_isolation",
        "candidate_counts",
        "compute_budget",
        "acceptance_gates",
        "family_selection_rule",
        "global_selection_rule",
        "family_selections",
        "primary_selection",
        "fitted_model_artifact_hashes",
        "candidate_metrics_artifact",
        "per_case_evidence_artifact",
        "cuda",
        "lightgbm",
        "access_attestations",
        "atomic_completion",
    }
)
V6_EXTENSION_LOCK_FIELDS = frozenset(
    {
        "kind",
        "schema_version",
        "parent_v5",
        "protocol_identifier",
        "runner_source_sha256",
        "runtime_source_sha256",
        "candidate_lock_schema_sha256",
        "model_training_search_space_sha256",
        "detector_evaluation_program_sha256",
        "candidate_program_sha256",
        "quantile_trajectory_contract_sha256",
        "quantile_trajectory_contract",
        "quantile_crossing_policy",
        "model_provenance",
        "quantile_prediction_evidence_artifact",
        "crossing_diagnostics_artifact",
    }
)


def diagnose_v6_lock_mismatch() -> dict[str, list[str]]:
    schema = _mapping(load_json(v6.SCHEMA_PATH), "v6 schema")
    allowed = set(_mapping(schema.get("properties"), "v6 schema properties"))
    required = {str(item) for item in _sequence(schema.get("required"), "v6 required")}
    produced = set(V4_BASE_LOCK_FIELDS | V6_EXTENSION_LOCK_FIELDS)
    return {
        "allowed": sorted(allowed),
        "required": sorted(required),
        "produced": sorted(produced),
        "missing": sorted(required - produced),
        "unexpected": sorted(produced - allowed),
    }


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be an object")
    return value


def _sequence(value: object, name: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be an array")
    return value


def failed_v6_inventory() -> list[dict[str, object]]:
    return [
        {
            "path": path.relative_to(V6_CACHE_ROOT).as_posix(),
            "sha256": sha(path),
            "size": path.stat().st_size,
        }
        for path in sorted(V6_CACHE_ROOT.rglob("*"))
        if path.is_file()
    ]


def validate_failed_v6() -> Mapping[str, object]:
    inventory_manifest = _mapping(load_json(V6_INVENTORY_PATH), "v6 inventory manifest")
    rows = failed_v6_inventory()
    if canonical_hash(rows) != FAILED_V6_INVENTORY_SHA256:
        raise ValueError("failed v6 inventory hash mismatch")
    if inventory_manifest.get("inventory_sha256") != FAILED_V6_INVENTORY_SHA256:
        raise ValueError("tracked failed v6 inventory identity mismatch")
    if len(rows) != 54 or sum(str(row["path"]).endswith(".txt") for row in rows) != 36:
        raise ValueError("failed v6 file/model count mismatch")
    if any(str(row["path"]).endswith(".tmp") for row in rows):
        raise ValueError("failed v6 inventory contains a temporary file")
    if (V6_CACHE_ROOT / "candidate_lock.json").exists():
        raise ValueError("failed v6 cache unexpectedly contains a candidate lock")
    run = _mapping(load_json(V6_CACHE_ROOT / "candidate_run.json"), "v6 run marker")
    if (
        run.get("identity") != FAILED_V6_RUN_IDENTITY
        or run.get("status") != "RUNNING"
        or run.get("partial") is not True
    ):
        raise ValueError("failed v6 run identity/state mismatch")

    metrics = _mapping(load_json(V6_CACHE_ROOT / "candidate_metrics.json"), "candidate metrics")
    candidates = _sequence(metrics.get("candidates"), "candidates")
    counts = {family: 0 for family in EXPECTED_COUNTS}
    for item in candidates:
        detector = str(_mapping(item, "candidate").get("detector"))
        if detector not in counts:
            raise ValueError("unknown detector family in v6 metrics")
        counts[detector] += 1
    if len(candidates) != 704 or counts != EXPECTED_COUNTS:
        raise ValueError("failed v6 candidate cardinality mismatch")
    cases = _sequence(
        _mapping(load_json(V6_CACHE_ROOT / "candidate_case_evidence.json"), "case evidence").get(
            "records"
        ),
        "case records",
    )
    predictions = _sequence(
        _mapping(
            load_json(V6_CACHE_ROOT / "quantile_prediction_evidence.json"), "prediction evidence"
        ).get("records"),
        "prediction records",
    )
    diagnostics = _mapping(
        load_json(V6_CACHE_ROOT / "quantile_crossing_diagnostics.json"), "crossing diagnostics"
    )
    if len(cases) != 35_200 or len(predictions) != 600:
        raise ValueError("failed v6 evidence cardinality mismatch")
    if len(_sequence(diagnostics.get("configuration_records"), "configuration diagnostics")) != 12:
        raise ValueError("failed v6 configuration cardinality mismatch")
    if len(_sequence(diagnostics.get("case_records"), "case diagnostics")) != 600:
        raise ValueError("failed v6 crossing cardinality mismatch")
    return {
        "inventory_sha256": canonical_hash(rows),
        "file_count": len(rows),
        "candidate_counts": counts,
    }


def schema_top_level_fields() -> frozenset[str]:
    schema = _mapping(load_json(SCHEMA_PATH), "v7 schema")
    properties = _mapping(schema.get("properties"), "schema properties")
    required = _sequence(schema.get("required"), "schema required")
    if schema.get("additionalProperties") is not False:
        raise ValueError("v7 schema top level must be closed")
    if set(properties) != set(required):
        raise ValueError("v7 schema properties and required fields differ")
    return frozenset(str(item) for item in required)


def assert_payload_schema_key_parity(payload: Mapping[str, object]) -> None:
    schema_fields = schema_top_level_fields()
    if schema_fields != LOCK_TOP_LEVEL_FIELDS or set(payload) != LOCK_TOP_LEVEL_FIELDS:
        raise ValueError("v7 runtime/schema top-level key mismatch")


def copy_verified_component(source: Path, destination: Path, expected_sha256: str) -> str:
    if not source.is_file() or sha(source) != expected_sha256:
        raise ValueError("v6 source artifact identity mismatch")
    if destination.exists():
        if destination.is_file() and sha(destination) == expected_sha256:
            return "REUSED_EXISTING"
        raise RuntimeError("conflicting v7 artifact")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copyfile(source, temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    if sha(temporary) != expected_sha256:
        raise RuntimeError("v6-to-v7 copy hash mismatch")
    os.replace(temporary, destination)
    return "IMPORTED_V6_BYTE_COPY"


def component_plan(validity: Mapping[str, bool]) -> dict[str, str]:
    return {
        name: "REUSE_V6" if valid else "RECOMPUTE_EXACT_FROZEN_COMPONENT"
        for name, valid in sorted(validity.items())
    }


def materialize_components(
    validity: Mapping[str, bool], reuse: Callable[[str], None], recompute: Callable[[str], None]
) -> dict[str, str]:
    plan = component_plan(validity)
    for name, action in plan.items():
        (reuse if action == "REUSE_V6" else recompute)(name)
    return plan


def load_protocol() -> Mapping[str, object]:
    protocol = _mapping(load_json(PROTOCOL_PATH), "v7 protocol")
    if (
        protocol.get("protocol_identifier") != PROTOCOL_IDENTIFIER
        or protocol.get("protocol_version") != PROTOCOL_VERSION
        or protocol.get("status") != "FROZEN"
    ):
        raise ValueError("v7 protocol identity/state mismatch")
    if _mapping(protocol.get("provenance_contract"), "provenance contract") != PROVENANCE_CONTRACT:
        raise ValueError("v7 provenance contract mismatch")
    if _mapping(protocol.get("v6_reuse_contract"), "reuse contract") != V6_REUSE_CONTRACT:
        raise ValueError("v7 reuse contract mismatch")
    failed = _mapping(protocol.get("failed_v6"), "failed v6")
    expected_failed = {
        "freeze_commit": PARENT_V6_COMMIT,
        "protocol_sha256": PARENT_V6_PROTOCOL_SHA256,
        "runner_sha256": "1ca2b7f969d95bb7f571ea61812fd643e6ffcd77da3ae8b552b2540cf3aea9c2",
        "runtime_sha256": "2f6c3d8c07f7d497aaf7ae31e4fd881d633d2c2344f1b3f99adabcaf4d5b1a2a",
        "lock_schema_sha256": "4b6de479b8b06e4b6eb30a52f4b3ee2f01aec2fc5deb087cdc7bfed1011bf606",
        "run_identity": FAILED_V6_RUN_IDENTITY,
        "inventory_sha256": FAILED_V6_INVENTORY_SHA256,
    }
    if any(failed.get(name) != value for name, value in expected_failed.items()):
        raise ValueError("v7 failed-v6 provenance mismatch")
    runner = _mapping(protocol.get("candidate_runner"), "candidate runner")
    if runner.get("source_sha256") != sha(Path(__file__)):
        raise ValueError("v7 runner source hash mismatch")
    runtime_path = ROOT / "src/ad_diag/e1_v2_candidate_v7_runtime.py"
    if runner.get("runtime_source_sha256") != sha(runtime_path):
        raise ValueError("v7 runtime source hash mismatch")
    schema_contract = _mapping(protocol.get("candidate_lock_schema"), "lock schema")
    if schema_contract.get("sha256") != sha(SCHEMA_PATH):
        raise ValueError("v7 lock schema hash mismatch")
    if schema_top_level_fields() != LOCK_TOP_LEVEL_FIELDS:
        raise ValueError("v7 schema and canonical top-level contract differ")
    return protocol


def validate_lock_payload(payload: Mapping[str, object]) -> None:
    assert_payload_schema_key_parity(payload)
    if (
        payload.get("kind") != "e1_v2_v7_candidate_lock"
        or payload.get("status") != "COMPLETE"
        or payload.get("partial") is not False
        or payload.get("successful_completion") is not True
    ):
        raise ValueError("v7 completion state mismatch")
    provenance = _mapping(payload.get("provenance"), "provenance")
    if set(provenance) != {"v3", "v4", "failed_v5", "failed_v6", "v7"}:
        raise ValueError("v7 provenance graph mismatch")
    if any(name.startswith("parent_v") for name in payload):
        raise ValueError("ambiguous parent alias in v7 lock")
    access = _mapping(payload.get("access_attestations"), "access attestations")
    if any(
        access.get(name) is not False
        for name in ("dev_accessed", "validation_accessed", "E10_accessed", "E11_accessed")
    ):
        raise PermissionError("v7 lock reports protected access")


def write_candidate_lock(payload: Mapping[str, object]) -> None:
    if LOCK_PATH.exists():
        raise RuntimeError("completed v7 lock is immutable")
    validate_lock_payload(payload)
    atomic_json(LOCK_PATH, dict(payload))
    validate_lock_payload(_mapping(load_json(LOCK_PATH), "published v7 lock"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E1-v2 v7 lock provenance amendment")
    parser.add_argument(
        "command", choices=("verify-amended-protocol", "audit-failed-v6", "dry-run")
    )
    options = parser.parse_args(argv)
    protocol = load_protocol()
    if options.command == "audit-failed-v6":
        result = validate_failed_v6()
    else:
        result = {
            "protocol": protocol["protocol_identifier"],
            "status": protocol["status"],
            "candidate_execution_occurred": False,
            "validation_accessed": False,
            "E10_accessed": False,
            "E11_accessed": False,
        }
        if options.command == "dry-run":
            result = {**result, **validate_failed_v6()}
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
