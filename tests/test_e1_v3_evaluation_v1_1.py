from __future__ import annotations

import inspect
from contextlib import contextmanager
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from ad_diag import e1_v3_evaluation as v1
from ad_diag import e1_v3_evaluation_v1_1 as amendment
from ad_diag.util import load_json, sha


def test_amendment_contract_is_closed_and_identity_bound() -> None:
    payload = amendment.contract()
    schema = load_json(amendment.CONTRACT_SCHEMA_PATH)
    Draft202012Validator.check_schema(schema)
    assert schema["additionalProperties"] is False
    identities = payload["identities"]
    assert identities["parent_contract_sha256"] == sha(v1.CONTRACT_PATH)
    assert identities["parent_source_sha256"] == sha(Path(v1.__file__))
    assert identities["source_sha256"] == sha(Path(amendment.__file__))
    assert payload["access_attestations"]["validation_access_count"] == 0


def test_amendment_changes_only_backend_resolution_and_orchestration() -> None:
    source = inspect.getsource(amendment)
    assert "lightgbm.libpath" not in source
    assert 'module.parent / "lib/lib_lightgbm.so"' in source
    assert "v1.evaluate_stream" in source
    assert "v1.acceptance_gates" not in source
    assert ".train(" not in source
    assert "select_representatives" not in source


def test_backend_resolver_finds_the_pinned_library() -> None:
    backend = amendment.inspect_backend()
    assert backend["lightgbm_library_sha256"] == v1.REQUIRED_LIBRARY_SHA256
    assert backend["trained_device_type"] == "cuda"
    assert backend["trained_gpu_device_id"] == 0
    assert backend["trained_num_gpu"] == 1


def test_amended_claim_is_distinct_and_preserves_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(amendment, "contract", lambda: {"identities": {}})
    monkeypatch.setattr(amendment, "sha", lambda path: "9" * 64)
    manifest = {
        "population_identity": "1" * 64,
        "allocation_identity": "2" * 64,
        "aggregate_inventory_sha256": "3" * 64,
    }
    representatives = {
        family: {
            "candidate_identity": str(index) * 64,
            "parameters": {},
            "model_configuration_id": None,
        }
        for index, family in enumerate(v1.FAMILIES, start=1)
    }
    claim = amendment._claim_payload("f" * 40, manifest, representatives, {})
    assert claim["evaluator"]["protocol_identifier"] == amendment.PROTOCOL_IDENTIFIER
    assert claim["inputs"]["population_identity"] == "1" * 64
    assert claim["validation_accessed"] is False


def test_claim_and_access_ledger_still_precede_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    @contextmanager
    def singleton():
        yield

    manifest = {
        "population_identity": "1" * 64,
        "allocation_identity": "2" * 64,
        "aggregate_inventory_sha256": "3" * 64,
    }
    representatives = {
        family: {"candidate_identity": "4" * 64, "parameters": {}} for family in v1.FAMILIES
    }
    monkeypatch.setattr(v1, "evaluation_singleton", singleton)
    monkeypatch.setattr(amendment, "authorize", lambda *_args: {})
    monkeypatch.setattr(amendment, "contract", dict)
    monkeypatch.setattr(v1, "verify_population_manifest_only", lambda: manifest)
    monkeypatch.setattr(v1, "verify_candidate_lock", lambda: ({}, representatives))
    monkeypatch.setattr(amendment, "inspect_backend", dict)
    monkeypatch.setattr(v1, "load_boosters", lambda *_args: ({}, []))
    monkeypatch.setattr(amendment, "_claim_payload", lambda *_args: {"inputs": {}})
    monkeypatch.setattr(v1, "claim_one_shot", lambda _claim: events.append("claim"))

    def ledger(_claim: object, state: str, **_kwargs: object) -> str:
        events.append(state)
        return "0" * 64

    monkeypatch.setattr(v1, "publish_ledger_state", ledger)

    def stream(*_args: object, **_kwargs: object):
        assert events == ["claim", "ACCESS_CLAIMED"]
        raise RuntimeError("synthetic stop")

    monkeypatch.setattr(v1, "evaluate_stream", stream)
    with pytest.raises(RuntimeError, match="synthetic stop"):
        amendment.execute_one_shot("f" * 40, "c" * 64)
    assert events == ["claim", "ACCESS_CLAIMED", "FAILED"]
