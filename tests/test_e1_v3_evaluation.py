from __future__ import annotations

import copy
import inspect
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from ad_diag import e1_v3_evaluation as evaluation
from ad_diag.util import load_json


def _claim() -> dict[str, object]:
    return {
        "kind": "e1_v3_validation_one_shot",
        "schema_version": "e1-v3-evaluation-v1",
        "state": "IN_PROGRESS",
        "run_identity": "a" * 64,
        "claimed_at": "2026-09-07T00:00:00+00:00",
        "evaluator": {"source_sha256": "b" * 64},
        "inputs": {"population_manifest_sha256": "c" * 64},
        "locked_representatives": {family: "d" * 64 for family in evaluation.FAMILIES},
        "backend": {f"key_{index}": "value" for index in range(10)},
        "validation_accessed": False,
        "validation_access_count": 0,
        "production_model_fits": 0,
        "production_tuning_operations": 0,
        "production_recalibrations": 0,
        "production_candidate_reselections": 0,
        "E10_accessed": False,
        "E11_accessed": False,
    }


def _representatives() -> dict[str, dict[str, object]]:
    contract = evaluation.contract()
    return {
        family: dict(value)
        for family, value in evaluation._mapping(
            contract["locked_representatives"], "representatives"
        ).items()
    }


def test_evaluation_contract_and_schemas_are_closed() -> None:
    payload = evaluation.contract()
    assert payload["metric_program"]["bootstrap_unit"] == "campaign cluster"
    assert payload["access_attestations"]["validation_access_count"] == 0
    for path in (
        evaluation.CONTRACT_SCHEMA_PATH,
        evaluation.LEDGER_SCHEMA_PATH,
        evaluation.RESULT_SCHEMA_PATH,
    ):
        schema = load_json(path)
        Draft202012Validator.check_schema(schema)
        assert schema["additionalProperties"] is False


def test_contract_verifier_is_manifest_only() -> None:
    for function in (
        evaluation.contract,
        evaluation.verify_population_manifest_only,
        evaluation.verify_candidate_lock,
    ):
        source = inspect.getsource(function)
        assert "_iter_campaigns" not in source
        assert 'open("rb")' not in source


def test_locked_representatives_and_model_artifacts_are_actual() -> None:
    lock, representatives = evaluation.verify_candidate_lock()
    boosters, evidence = evaluation.load_boosters(lock, representatives)
    assert set(boosters) == {"02a1f8cf251c7efa568abd1e683fed3095f2fe41521a9c9969283c4ed98d07c9"}
    assert len(evidence) == 3
    assert all(item["trained_device_type"] == "cuda" for item in evidence)


def test_atomic_claim_precedes_access_and_first_record_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    @contextmanager
    def singleton():
        yield

    contract = evaluation.contract()
    manifest = {
        "population_identity": "1" * 64,
        "allocation_identity": "2" * 64,
        "aggregate_inventory_sha256": "3" * 64,
    }
    representatives = _representatives()
    monkeypatch.setattr(evaluation, "evaluation_singleton", singleton)
    monkeypatch.setattr(evaluation, "authorize", lambda *_args: contract)
    monkeypatch.setattr(evaluation, "verify_population_manifest_only", lambda: manifest)
    monkeypatch.setattr(
        evaluation, "verify_candidate_lock", lambda: ({"model_artifacts": {}}, representatives)
    )
    monkeypatch.setattr(evaluation, "inspect_backend", lambda: {"gpu": "frozen"})
    monkeypatch.setattr(evaluation, "load_boosters", lambda *_args: ({}, []))
    monkeypatch.setattr(evaluation, "claim_one_shot", lambda *_args: events.append("claim"))

    def ledger(_claim: object, state: str, **_kwargs: object) -> str:
        events.append(state)
        return "0" * 64

    monkeypatch.setattr(evaluation, "publish_ledger_state", ledger)

    def stream(*_args: object, **_kwargs: object):
        assert events == ["claim", "ACCESS_CLAIMED"]
        raise RuntimeError("synthetic stop after ordering proof")

    monkeypatch.setattr(evaluation, "evaluate_stream", stream)
    with pytest.raises(RuntimeError, match="ordering proof"):
        evaluation.execute_one_shot("f" * 40, "c" * 64)
    assert events == ["claim", "ACCESS_CLAIMED", "FAILED"]


def test_atomic_claim_is_exclusive_and_schema_validated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = tmp_path / "ledger.json"
    result = tmp_path / "result.json"
    monkeypatch.setattr(evaluation, "LEDGER_PATH", ledger)
    monkeypatch.setattr(evaluation, "RESULT_PATH", result)
    first = evaluation.claim_one_shot(_claim())
    assert len(first) == 64 and ledger.is_file()
    with pytest.raises(PermissionError, match="already claimed"):
        evaluation.claim_one_shot(_claim())


def test_accessed_ledger_is_immutable_and_counted_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(evaluation, "LEDGER_PATH", tmp_path / "ledger.json")
    monkeypatch.setattr(evaluation, "RESULT_PATH", tmp_path / "result.json")
    claim = _claim()
    evaluation.claim_one_shot(claim)
    evaluation.publish_ledger_state(claim, "ACCESS_CLAIMED", accessed=True)
    accessed = load_json(evaluation._terminal_path("accessed"))
    assert accessed["validation_accessed"] is True
    assert accessed["validation_access_count"] == 1
    with pytest.raises(PermissionError, match="already exists"):
        evaluation.publish_ledger_state(claim, "ACCESS_CLAIMED", accessed=True)


def test_output_barrier_refuses_any_terminal_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(evaluation, "LEDGER_PATH", tmp_path / "ledger.json")
    monkeypatch.setattr(evaluation, "RESULT_PATH", tmp_path / "result.json")
    evaluation.evaluation_outputs_absent()
    evaluation._terminal_path("failed").write_text("failed", encoding="utf8")
    with pytest.raises(PermissionError, match="already claimed"):
        evaluation.evaluation_outputs_absent()


def test_model_hash_mismatch_fails_before_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    lock, representatives = evaluation.verify_candidate_lock()
    corrupted = copy.deepcopy(dict(lock))
    artifacts = dict(evaluation._mapping(corrupted["model_artifacts"], "models"))
    key = next(iter(artifacts))
    artifacts[key] = "0" * 64
    corrupted["model_artifacts"] = artifacts
    with pytest.raises(ValueError, match="fitted-model identity"):
        evaluation.load_boosters(corrupted, representatives)


def test_metric_core_uses_fault_incidents_and_all_clean_exposure() -> None:
    rows: list[evaluation.CampaignOutcome] = []
    for cause in evaluation.CAUSES:
        rows.append(evaluation.CampaignOutcome(cause, 0.2, True, True, 3, 3, 1, 100, 0.1))
    rows.append(evaluation.CampaignOutcome("CLEAN", 0.0, False, False, None, None, 2, 200, 0.1))
    metric = evaluation.metric_core(rows)
    assert metric["incident_count"] == 9
    assert metric["micro_incident_recall"] == 1.0
    assert metric["false_alarm_count"] == 11
    assert metric["clean_exposure_intervals"] == 1100


def test_all_eight_gates_control_terminal_pass() -> None:
    contract = evaluation.contract()
    metric: dict[str, object] = {
        "micro_incident_recall": 0.95,
        "false_alarms_per_clean_campaign_day": 0.1,
        "median_detected_delay_intervals": 4.0,
        "macro_nine_cause_recall": 0.9,
        "minimum_cause_recall": 0.8,
        "minimum_severity_recall": 0.8,
        "bootstrap_95pct": {
            "micro_incident_recall": [0.85, 0.98],
            "false_alarms_per_clean_campaign_day": [0.05, 0.2],
        },
    }
    gates = evaluation.acceptance_gates(metric, contract)
    assert len(gates) == 9 and gates["all_pass"] is True
    metric["minimum_cause_recall"] = 0.69
    gates = evaluation.acceptance_gates(metric, contract)
    assert gates["minimum_cause_recall"] is False and gates["all_pass"] is False


def test_detector_uses_locked_parameters_without_fitting() -> None:
    actual = np.ones(1000)
    seasonal = np.ones(1000)
    flags = evaluation._candidate_flags(
        "D0", {"ratio": 0.6, "window": 16, "consecutive": 2}, actual, seasonal, None
    )
    assert flags.shape == actual.shape
    source = inspect.getsource(evaluation.execute_one_shot)
    assert ".train(" not in source
    assert "select_representatives" not in source
