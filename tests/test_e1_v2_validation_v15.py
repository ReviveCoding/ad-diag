from __future__ import annotations

import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from ad_diag import e1_v2_validation_science_v10 as science
from ad_diag import e1_v2_validation_v15 as command
from ad_diag import e1_v2_validation_v15_runtime as runtime
from ad_diag.util import ROOT, load_json


def _outcomes(*, detected: int = 108, false_alarms: int = 0) -> list[runtime.IncidentOutcome]:
    severities = [0.05 + 0.04 * index for index in range(20)]
    rows: list[runtime.IncidentOutcome] = []
    for index in range(120):
        is_detected = index < detected
        delay = index % 96 if is_detected else None
        rows.append(
            runtime.IncidentOutcome(
                cause=science.CANONICAL_LABELS[index % 9],
                severity=severities[index % 20],
                detected=is_detected,
                detected_delay=delay,
                censored_delay=delay if delay is not None else 96,
                false_alarms=false_alarms if index == 0 else 0,
                clean_exposure_intervals=1920,
            )
        )
    return rows


def _family_result(identity: str, *, pass_gates: bool = True) -> dict[str, object]:
    metric = runtime.aggregate_metrics(_outcomes(), bootstrap=False)
    gates = runtime.acceptance_gates(metric)
    if not pass_gates:
        gates["event_recall"] = False
        gates["all_pass"] = False
    return {
        "candidate_identity": identity,
        "parameters": {},
        "seeds": [],
        "model_configuration": None,
        "metrics": metric,
        "acceptance_gates": gates,
        "descriptive_only": identity != "0" * 64,
    }


def _ledger_payload() -> dict[str, object]:
    return {
        "kind": "e1_v2_validation_one_shot_v15",
        "schema_version": "v15",
        "state": "IN_PROGRESS",
        "run_identity": "a" * 64,
        "claimed_at": "2026-09-06T00:00:00+00:00",
        "evaluator": {"freeze_commit": "f" * 40},
        "inputs": {"population_sha256": "b" * 64},
        "locked_representatives": {
            family: str(index) * 64 for index, family in enumerate(runtime.FAMILIES)
        },
        "backend": {
            "gpu_available": True,
            "gpu_name": runtime.REQUIRED_GPU,
            "cuda_runtime": runtime.REQUIRED_CUDA,
            "nccl": runtime.REQUIRED_NCCL,
            "lightgbm_version": runtime.REQUIRED_LIGHTGBM_VERSION,
            "lightgbm_library_sha256": runtime.REQUIRED_LIGHTGBM_LIBRARY_SHA256,
            "trained_device_type": "cuda",
            "trained_gpu_device_id": 0,
            "trained_num_gpu": 1,
            "prediction_backend": "cpu_native_tree_traversal",
        },
        "validation_accessed": False,
        "validation_access_count": 0,
        "production_model_fits": 0,
        "production_tuning_operations": 0,
        "production_recalibrations": 0,
        "production_candidate_reselections": 0,
        "E10_accessed": False,
        "E11_accessed": False,
    }


def _roots(tmp_path: Path) -> runtime.EvaluationRoots:
    return runtime.EvaluationRoots(
        repository=tmp_path,
        population=tmp_path / "population",
        population_manifest=tmp_path / "manifest.json",
        candidate_lock=tmp_path / "candidate_lock.json",
        candidate_marker=tmp_path / "candidate_run.json",
        ledger=tmp_path / "cache/one_shot_ledger.json",
        result=tmp_path / "experiments/result.json",
    )


def test_v15_contract_and_all_schemas_are_draft_2020_12() -> None:
    payload = command.load_evaluation_contract()
    schema = load_json(command.EVALUATION_SCHEMA_PATH)
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(payload)
    for path in (command.LEDGER_SCHEMA_PATH, command.RESULT_SCHEMA_PATH):
        Draft202012Validator.check_schema(load_json(path))
    assert payload["acceptance_contract"]["confirmatory_family"] == "D0"
    assert payload["backend_contract"]["prediction_backend"] == "cpu_native_tree_traversal"


def test_locked_representatives_and_gates_are_exact() -> None:
    summary = command.verify_evaluation()
    assert summary["validated_model_artifacts"] == 36
    assert summary["validation_records_accessed"] is False
    contract = command.load_evaluation_contract()
    assert tuple(contract["locked_representatives"]) == runtime.FAMILIES
    assert contract["acceptance_contract"] == {
        "event_recall_metric": "micro_incident_recall",
        "event_recall_min": 0.9,
        "false_alarms_per_campaign_day_max": 0.25,
        "median_detection_delay_intervals_max": 96,
        "confirmatory_family": "D0",
        "final_disposition": "PASS iff the locked D0 representative passes every gate; otherwise ITERATE",
        "descriptive_families_cannot_change_disposition": True,
    }


def test_metrics_denominators_censoring_and_gates() -> None:
    rows = _outcomes(detected=108, false_alarms=600)
    metric = runtime.aggregate_metrics(rows, bootstrap=False)
    assert metric["incident_count"] == 120
    assert metric["detected_count"] == 108
    assert metric["micro_incident_recall"] == pytest.approx(0.9)
    assert metric["macro_nine_cause_recall"] == pytest.approx(
        np.mean(list(metric["cause_specific_recall"].values()))
    )
    assert metric["clean_campaign_days"] == 2400
    assert metric["false_alarms_per_clean_campaign_day"] == pytest.approx(0.25)
    assert metric["detected_delay_count"] == 108
    assert metric["median_censored_delay_intervals"] is not None
    assert runtime.acceptance_gates(metric)["all_pass"] is True


def test_undetected_delay_is_censored_but_not_detected() -> None:
    metric = runtime.aggregate_metrics(_outcomes(detected=0), bootstrap=False)
    assert metric["detected_count"] == 0
    assert metric["median_detected_delay_intervals"] is None
    assert metric["mean_detected_delay_intervals"] is None
    assert metric["median_censored_delay_intervals"] == 96
    gates = runtime.acceptance_gates(metric)
    assert gates["event_recall"] is False
    assert gates["median_detection_delay_intervals"] is True
    assert gates["all_pass"] is False


def test_cause_and_severity_aggregation_are_complete() -> None:
    metric = runtime.aggregate_metrics(_outcomes(), bootstrap=False)
    assert tuple(metric["cause_specific_recall"]) == tuple(science.CANONICAL_LABELS)
    assert len(metric["severity_specific_recall"]) == 20
    assert all(value is not None for value in metric["cause_specific_recall"].values())


def test_bootstrap_is_bitwise_deterministic() -> None:
    first = runtime.bootstrap_metrics(_outcomes())
    second = runtime.bootstrap_metrics(_outcomes())
    assert runtime.canonical_json(first) == runtime.canonical_json(second)
    assert set(first) == {
        "micro_incident_recall",
        "macro_nine_cause_recall",
        "cause_specific_recall",
        "severity_specific_recall",
        "false_alarms_per_clean_campaign_day",
        "median_detected_delay_intervals",
        "mean_detected_delay_intervals",
        "median_censored_delay_intervals",
        "mean_censored_delay_intervals",
    }
    assert tuple(first["cause_specific_recall"]) == tuple(science.CANONICAL_LABELS)
    assert len(first["severity_specific_recall"]) == 20


def test_pointwise_prediction_rearrangement_precedes_d2_d4() -> None:
    class Fixed:
        def __init__(self, value: float) -> None:
            self.value = value

        def predict(self, data: object) -> np.ndarray:
            return np.full(len(data), self.value)

    lower, median, upper = runtime._prediction_triplet(
        np.zeros((4, 14)), {"0.1": Fixed(9), "0.5": Fixed(1), "0.9": Fixed(5)}
    )
    assert np.array_equal(lower, np.ones(4))
    assert np.array_equal(median, np.full(4, 5))
    assert np.array_equal(upper, np.full(4, 9))


def test_all_six_locked_detector_paths_run_on_one_synthetic_campaign() -> None:
    start = datetime(2026, 2, 9, tzinfo=timezone.utc)
    records = [
        {
            "timestamp": (start + timedelta(minutes=15 * index)).isoformat(),
            "campaign_archetype": 0,
            "available_supply": 200,
            "eligible_requests": 180,
            "submitted_bids": 160,
            "wins": 140,
            "impressions": 100 if index < 1344 else 40,
            "avg_bid": 2.0,
            "market_price": 1.5,
            "win_rate": 0.875,
            "target_spend": 10.0,
            "actual_spend": 2.0,
            "remaining_budget": 1000.0,
            "pacing_multiplier": 0.9,
            "deal_match_rate": 0.9,
            "targeting_coverage": 0.9,
            "clicks": 5,
            "conversions": 1,
            "ctr": 0.05,
            "cvr": 0.2,
            "canonical_cause_label": "SUPPLY_COLLAPSE",
            "fault_onset": 1344,
            "fault_end_exclusive": 1440,
            "severity": 0.3,
        }
        for index in range(runtime.INTERVALS_PER_CAMPAIGN)
    ]
    representatives = {
        "D0": {"parameters": {"ratio": 0.65, "window": 96, "consecutive": 2}},
        "D1": {"parameters": {"window": 48, "multiplier": 2.5, "consecutive": 2}},
        "D2": {
            "parameters": {"consecutive": 4},
            "model_configuration": {"identity": "a" * 64},
        },
        "D3": {
            "parameters": {"drift": 0.25, "threshold": 3.0},
            "model_configuration": {"identity": "a" * 64},
        },
        "D4": {
            "parameters": {"alpha": 0.1, "threshold": 0.5},
            "model_configuration": {"identity": "b" * 64},
        },
        "D5": {"parameters": {"penalty": 1.0, "min_size": 3}},
    }

    class Fixed:
        def __init__(self, value: float) -> None:
            self.value = value

        def predict(self, data: object) -> np.ndarray:
            return np.full(len(data), self.value)

    boosters = {
        configuration: {"0.1": Fixed(80), "0.5": Fixed(100), "0.9": Fixed(120)}
        for configuration in ("a" * 64, "b" * 64)
    }
    outcomes = runtime.evaluate_campaign(records, representatives, boosters)
    assert tuple(outcomes) == runtime.FAMILIES
    assert all(outcome.cause == "SUPPLY_COLLAPSE" for outcome in outcomes.values())
    assert all(outcome.clean_exposure_intervals == 1920 for outcome in outcomes.values())


def test_claim_precedes_access_and_existing_claim_blocks(tmp_path: Path) -> None:
    roots = _roots(tmp_path)
    claim = _ledger_payload()
    runtime.claim_one_shot(roots, claim, command.LEDGER_SCHEMA_PATH)
    assert roots.ledger.exists()
    runtime.publish_ledger_state(
        roots,
        claim,
        "ACCESS_CLAIMED",
        accessed=True,
        ledger_schema=command.LEDGER_SCHEMA_PATH,
    )
    assert roots.ledger.with_name("one_shot_ledger.json.accessed.json").exists()
    with pytest.raises(PermissionError, match="already claimed"):
        runtime.claim_one_shot(roots, claim, command.LEDGER_SCHEMA_PATH)


def test_interruption_after_claim_consumes_authorization(tmp_path: Path) -> None:
    roots = _roots(tmp_path)
    claim = _ledger_payload()
    runtime.claim_one_shot(roots, claim, command.LEDGER_SCHEMA_PATH)
    runtime.publish_ledger_state(
        roots,
        claim,
        "FAILED",
        accessed=True,
        ledger_schema=command.LEDGER_SCHEMA_PATH,
        failure=RuntimeError("synthetic interruption"),
    )
    with pytest.raises(PermissionError):
        runtime.claim_one_shot(roots, claim, command.LEDGER_SCHEMA_PATH)


def test_atomic_new_json_refuses_overwrite_and_validates_schema(tmp_path: Path) -> None:
    path = tmp_path / "ledger.json"
    payload = _ledger_payload()
    runtime._atomic_new_json(path, payload, command.LEDGER_SCHEMA_PATH)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        runtime._atomic_new_json(path, payload, command.LEDGER_SCHEMA_PATH)
    assert path.read_bytes() == before


def test_mismatch_fails_before_access_claim(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    roots = _roots(tmp_path)

    @contextmanager
    def singleton(repository: Path):
        del repository
        yield

    monkeypatch.setattr(runtime, "evaluation_singleton", singleton)
    monkeypatch.setattr(runtime, "_git_head", lambda repository: "f" * 40)
    monkeypatch.setattr(
        runtime.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout=""),
    )
    monkeypatch.setattr(
        runtime,
        "verify_population_manifest_only",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("synthetic identity mismatch")),
    )
    with pytest.raises(ValueError, match="synthetic identity mismatch"):
        runtime.execute_one_shot(
            roots,
            freeze_commit="f" * 40,
            evaluator_identities={"freeze_commit": "f" * 40},
            evaluation_manifest={},
            population_manifest_schema=command.V14_POPULATION_SCHEMA_PATH,
            record_schema=command.RECORD_SCHEMA_PATH,
            ledger_schema=command.LEDGER_SCHEMA_PATH,
            result_schema=command.RESULT_SCHEMA_PATH,
        )
    assert not roots.ledger.exists()


def test_backend_mismatch_fails_before_access_claim(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    roots = _roots(tmp_path)

    @contextmanager
    def singleton(repository: Path):
        del repository
        yield

    monkeypatch.setattr(runtime, "evaluation_singleton", singleton)
    monkeypatch.setattr(runtime, "_git_head", lambda repository: "f" * 40)
    monkeypatch.setattr(
        runtime.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="")
    )
    monkeypatch.setattr(runtime, "verify_population_manifest_only", lambda *args: {})
    monkeypatch.setattr(runtime, "verify_candidate_lock", lambda roots: ({}, []))
    monkeypatch.setattr(
        runtime,
        "_locked_representatives",
        lambda lock: {
            family: {"candidate_identity": str(index) * 64}
            for index, family in enumerate(runtime.FAMILIES)
        },
    )
    with pytest.raises(RuntimeError, match="backend mismatch"):
        runtime.execute_one_shot(
            roots,
            freeze_commit="f" * 40,
            evaluator_identities={"freeze_commit": "f" * 40},
            evaluation_manifest={},
            population_manifest_schema=command.V14_POPULATION_SCHEMA_PATH,
            record_schema=command.RECORD_SCHEMA_PATH,
            ledger_schema=command.LEDGER_SCHEMA_PATH,
            result_schema=command.RESULT_SCHEMA_PATH,
            backend_inspector=lambda repository: (_ for _ in ()).throw(
                RuntimeError("backend mismatch")
            ),
        )
    assert not roots.ledger.exists()


def test_synthetic_one_shot_publishes_result_after_access_claim(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    roots = _roots(tmp_path)
    identities = {
        "freeze_commit": "f" * 40,
        "runner_sha256": "1" * 64,
        "runtime_sha256": "2" * 64,
        "evaluation_manifest_sha256": "3" * 64,
        "evaluation_schema_sha256": "4" * 64,
        "ledger_schema_sha256": "5" * 64,
        "result_schema_sha256": "6" * 64,
    }
    representatives = {
        family: {
            "candidate_identity": str(index) * 64,
            "parameters": {},
            "seeds": [],
        }
        for index, family in enumerate(runtime.FAMILIES)
    }
    model_rows = [
        {
            "model_configuration_id": f"{index:064x}",
            "quantile": quantile,
            "path": f"models/{index}/{quantile}.txt",
            "sha256": f"{index + 1:064x}",
            "trained_device_type": "cuda",
            "seed": 2026090100 + index,
            "configuration": {
                "identity": f"{index:064x}",
                "seed": 2026090100 + index,
                "num_leaves": 15,
                "learning_rate": 0.03,
                "boosting_rounds": 140,
            },
        }
        for index in range(12)
        for quantile in ("0.1", "0.5", "0.9")
    ]
    family_results = {
        family: _family_result(str(index) * 64, pass_gates=family == "D0")
        for index, family in enumerate(runtime.FAMILIES)
    }
    family_results["D0"]["descriptive_only"] = False

    @contextmanager
    def singleton(repository: Path):
        del repository
        yield

    monkeypatch.setattr(runtime, "evaluation_singleton", singleton)
    monkeypatch.setattr(runtime, "_git_head", lambda repository: "f" * 40)
    monkeypatch.setattr(
        runtime.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout=""),
    )
    monkeypatch.setattr(
        runtime, "verify_population_manifest_only", lambda *args: {"inventory": [{"size": 1}]}
    )
    monkeypatch.setattr(runtime, "verify_candidate_lock", lambda roots: ({}, model_rows))
    monkeypatch.setattr(runtime, "_locked_representatives", lambda lock: representatives)

    def stream(*args: object, **kwargs: object):
        assert roots.ledger.exists()
        assert roots.ledger.with_name("one_shot_ledger.json.accessed.json").exists()
        return family_results, {
            "manifest_sha256": runtime.VALIDATION_MANIFEST_SHA256,
            "population_sha256": runtime.POPULATION_SHA256,
            "inventory_sha256": runtime.INVENTORY_SHA256,
            "file_count": 1,
            "total_bytes": 1,
            "rows": 322560,
            "campaigns": 120,
            "incidents": 120,
        }

    monkeypatch.setattr(runtime, "evaluate_stream", stream)
    backend = {
        "gpu_available": True,
        "gpu_name": runtime.REQUIRED_GPU,
        "cuda_runtime": runtime.REQUIRED_CUDA,
        "nccl": runtime.REQUIRED_NCCL,
        "lightgbm_version": runtime.REQUIRED_LIGHTGBM_VERSION,
        "lightgbm_module": "/synthetic/lightgbm/__init__.py",
        "lightgbm_library": "/synthetic/lib_lightgbm.so",
        "lightgbm_library_sha256": runtime.REQUIRED_LIGHTGBM_LIBRARY_SHA256,
        "trained_device_type": "cuda",
        "trained_gpu_device_id": 0,
        "trained_num_gpu": 1,
        "prediction_backend": "cpu_native_tree_traversal",
    }
    result = runtime.execute_one_shot(
        roots,
        freeze_commit="f" * 40,
        evaluator_identities=identities,
        evaluation_manifest={},
        population_manifest_schema=command.V14_POPULATION_SCHEMA_PATH,
        record_schema=command.RECORD_SCHEMA_PATH,
        ledger_schema=command.LEDGER_SCHEMA_PATH,
        result_schema=command.RESULT_SCHEMA_PATH,
        backend_inspector=lambda repository: backend,
        booster_loader=lambda roots, lock: {},
        bootstrap=False,
    )
    assert result["disposition"] == "PASS"
    assert roots.result.exists()
    assert roots.ledger.with_name("one_shot_ledger.json.complete.json").exists()
    assert (
        runtime.verify_result_read_only(
            roots, command.RESULT_SCHEMA_PATH, command.LEDGER_SCHEMA_PATH
        )["status"]
        == "COMPLETE"
    )
    with pytest.raises(PermissionError):
        runtime.execute_one_shot(
            roots,
            freeze_commit="f" * 40,
            evaluator_identities=identities,
            evaluation_manifest={},
            population_manifest_schema=command.V14_POPULATION_SCHEMA_PATH,
            record_schema=command.RECORD_SCHEMA_PATH,
            ledger_schema=command.LEDGER_SCHEMA_PATH,
            result_schema=command.RESULT_SCHEMA_PATH,
            backend_inspector=lambda repository: backend,
            booster_loader=lambda roots, lock: {},
            bootstrap=False,
        )


def test_cli_help_and_execution_acknowledgements() -> None:
    top = subprocess.run(
        [sys.executable, "-m", "ad_diag.e1_v2_validation_v15", "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "verify-evaluation" in top.stdout and "evaluate" in top.stdout
    evaluation = (
        next(
            action
            for action in command._parser()._actions
            if isinstance(action, command.argparse._SubParsersAction)
        )
        .choices["evaluate"]
        .format_help()
    )
    assert "--execute" in evaluation and "--acknowledge-one-shot" in evaluation
    assert "--freeze-commit" in evaluation


def test_no_training_or_selection_api_exists_in_v15_cli() -> None:
    help_text = command._parser().format_help()
    assert "fit" not in help_text.lower()
    assert "tune" not in help_text.lower()
    assert "select" not in help_text.lower()


def test_protected_experiments_are_not_referenced_by_runtime() -> None:
    source = Path(runtime.__file__).read_text(encoding="utf-8")
    assert "artifacts/experiments/E10" not in source
    assert "artifacts/experiments/E11" not in source
    assert "data/final/e10" not in source
    assert "data/final/e11" not in source
