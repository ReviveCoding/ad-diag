from __future__ import annotations

import copy
from pathlib import Path

import pytest

from ad_diag import e1_v2_candidate_v7 as v7
from ad_diag import e1_v2_candidate_v7_runtime as runtime
from ad_diag.e1_v2 import canonical_hash
from ad_diag.util import load_json, sha


def _node(identity: str) -> dict[str, object]:
    return {
        "identity": identity,
        "freeze_commit": None,
        "protocol_sha256": None,
        "runner_sha256": None,
        "runtime_sha256": None,
        "schema_sha256": None,
        "inventory_sha256": None,
    }


def _payload() -> dict[str, object]:
    generic = {"identity_sha256": "a" * 64}
    payload: dict[str, object] = {
        "kind": "e1_v2_v7_candidate_lock",
        "schema_version": "e1-v2-candidate-lock-v7",
        "lock_identity": "a" * 64,
        "status": "COMPLETE",
        "partial": False,
        "successful_completion": True,
        "created_at": "2026-09-01T00:00:00+00:00",
        "freeze_commit": "b" * 40,
        "protocol_identifier": v7.PROTOCOL_IDENTIFIER,
        "protocol_sha256": "a" * 64,
        "runner_source_sha256": "a" * 64,
        "runtime_source_sha256": "a" * 64,
        "candidate_lock_schema_sha256": "a" * 64,
        "provenance_contract_sha256": canonical_hash(v7.PROVENANCE_CONTRACT),
        "v6_reuse_contract_sha256": canonical_hash(v7.V6_REUSE_CONTRACT),
        "provenance": {name: _node(name) for name in ("v3", "v4", "failed_v5", "failed_v6", "v7")},
        "train_input": generic,
        "calibration_input": generic,
        "campaign_isolation": {"overlap": 0},
        "candidate_counts": {"total": 704, "per_family": v7.EXPECTED_COUNTS},
        "compute_budget": generic,
        "acceptance_gates": generic,
        "family_selection_rule": generic,
        "global_selection_rule": generic,
        "family_selections": {family: {} for family in v7.EXPECTED_COUNTS},
        "primary_selection": {"status": "selected"},
        "model_training_search_space_sha256": "a" * 64,
        "detector_evaluation_program_sha256": "a" * 64,
        "candidate_program_sha256": "a" * 64,
        "feature_schema_sha256": "a" * 64,
        "quantile_crossing_policy": generic,
        "quantile_trajectory_contract": generic,
        "fitted_model_artifact_hashes": [{} for _ in range(36)],
        "candidate_metrics_artifact": {"path": "metrics", "sha256": "a" * 64, "total_count": 704},
        "per_case_evidence_artifact": {"path": "cases", "sha256": "a" * 64, "total_count": 35_200},
        "quantile_prediction_evidence_artifact": {
            "path": "pred",
            "sha256": "a" * 64,
            "total_count": 600,
        },
        "crossing_diagnostics_artifact": {"path": "cross", "sha256": "a" * 64, "total_count": 612},
        "reuse_inventory": generic,
        "cuda": generic,
        "lightgbm": generic,
        "access_attestations": {
            "dev_accessed": False,
            "validation_accessed": False,
            "E10_accessed": False,
            "E11_accessed": False,
        },
        "atomic_completion": {"published_last": True},
    }
    assert set(payload) == v7.LOCK_TOP_LEVEL_FIELDS
    return payload


def test_exact_v6_failure_and_field_comparison() -> None:
    comparison = v7.diagnose_v6_lock_mismatch()
    assert comparison["missing"] == ["parent_v4"]
    assert comparison["unexpected"] == []
    assert "parent_v3" in comparison["produced"] and "parent_v5" in comparison["produced"]


def test_production_shaped_payload_schema_and_runtime_parity() -> None:
    payload = _payload()
    schema = load_json(v7.SCHEMA_PATH)
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    v7.validate_lock_payload(payload)
    assert set(schema["properties"]) == set(schema["required"]) == set(payload)


@pytest.mark.parametrize("missing", ["provenance", "protocol_sha256", "failed_v6"])
def test_missing_or_wrong_provenance_is_rejected(missing: str) -> None:
    payload = _payload()
    if missing == "failed_v6":
        del payload["provenance"]["failed_v6"]  # type: ignore[index]
    else:
        del payload[missing]
    with pytest.raises(ValueError):
        v7.validate_lock_payload(payload)


def test_unknown_and_ambiguous_parent_fields_are_rejected() -> None:
    payload = _payload()
    payload["parent_v4"] = {}
    with pytest.raises(ValueError, match="top-level"):
        v7.validate_lock_payload(payload)


def test_failed_v6_inventory_is_complete_and_immutable() -> None:
    result = v7.validate_failed_v6()
    assert result["inventory_sha256"] == v7.FAILED_V6_INVENTORY_SHA256
    assert result["file_count"] == 54
    assert result["candidate_counts"] == v7.EXPECTED_COUNTS


def test_atomic_byte_copy_and_corruption_rejection(tmp_path: Path) -> None:
    source = tmp_path / "source.json"
    source.write_bytes(b"frozen-evidence")
    destination = tmp_path / "target" / "evidence.json"
    digest = sha(source)
    assert v7.copy_verified_component(source, destination, digest) == "IMPORTED_V6_BYTE_COPY"
    assert destination.read_bytes() == source.read_bytes() and sha(destination) == digest
    assert v7.copy_verified_component(source, destination, digest) == "REUSED_EXISTING"
    with pytest.raises(ValueError, match="identity"):
        v7.copy_verified_component(source, tmp_path / "bad", "0" * 64)
    assert not list(tmp_path.rglob("*.tmp"))


def test_exact_component_reuse_or_recompute_without_fitting_when_valid() -> None:
    reused: list[str] = []
    recomputed: list[str] = []
    valid = {"models": True, "metrics": True, "cases": True}
    plan = runtime.reuse_or_recompute_exact_components(valid, reused.append, recomputed.append)
    assert set(reused) == set(valid) and not recomputed
    assert set(plan.values()) == {"REUSE_V6"}
    reused.clear()
    plan = runtime.reuse_or_recompute_exact_components(
        {**valid, "cases": False}, reused.append, recomputed.append
    )
    assert plan["cases"] == "RECOMPUTE_EXACT_FROZEN_COMPONENT" and recomputed == ["cases"]


def test_publish_last_and_interruption_cannot_create_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(v7, "LOCK_PATH", tmp_path / "candidate_lock.json")
    monkeypatch.setattr(
        v7,
        "validate_lock_payload",
        lambda value: (_ for _ in ()).throw(RuntimeError("interrupted")),
    )
    with pytest.raises(RuntimeError, match="interrupted"):
        v7.write_candidate_lock(_payload())
    assert not v7.LOCK_PATH.exists()


def test_family_selection_replay_and_access_barriers() -> None:
    metrics = load_json(v7.V6_CACHE_ROOT / "candidate_metrics.json")["candidates"]
    protocol = v7.v6.load_protocol()
    assert v7.v6.diagnostics_are_selection_inert(
        metrics, protocol
    ) == v7.v6.diagnostics_are_selection_inert(copy.deepcopy(metrics), protocol)
    payload = _payload()
    payload["access_attestations"]["validation_accessed"] = True  # type: ignore[index]
    with pytest.raises(PermissionError):
        v7.validate_lock_payload(payload)


def test_no_v7_execution_outputs() -> None:
    assert not v7.CACHE_ROOT.exists()
