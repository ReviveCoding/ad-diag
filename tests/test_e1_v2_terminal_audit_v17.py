from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from jsonschema import Draft202012Validator

from ad_diag import e1_v2_terminal_audit_v17 as audit
from ad_diag import e1_v2_validation_v15_runtime as evaluation
from ad_diag import e1_v2_validation_v16 as v16
from ad_diag.detectors import (
    cusum_flags,
    ewma_flags,
    pelt_change_flags,
    persistent_flags,
    seasonal_residual_flags,
    two_sided_interval_violation,
)
from ad_diag.digital_twin import trajectory_features
from ad_diag.util import load_json


def _claim(state: str, accessed: bool, count: int) -> dict[str, object]:
    return {
        "state": state,
        "run_identity": "a" * 64,
        "claimed_at": "2026-09-06T00:00:00+00:00",
        "evaluator": {"freeze_commit": "f" * 40},
        "inputs": {"population_sha256": "b" * 64},
        "locked_representatives": {family: family for family in audit.FAMILIES},
        "backend": {"prediction_backend": "cpu_native_tree_traversal"},
        "validation_accessed": accessed,
        "validation_access_count": count,
        "production_model_fits": 0,
        "production_tuning_operations": 0,
        "production_recalibrations": 0,
        "production_candidate_reselections": 0,
        "E10_accessed": False,
        "E11_accessed": False,
    }


def test_archive_manifest_is_closed_draft_2020_12() -> None:
    schema = load_json(audit.SCHEMA_PATH)
    payload = load_json(audit.MANIFEST_PATH)
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(payload)
    assert schema["additionalProperties"] is False
    assert payload["immutable_terminal"]["validation_access_count"] == 1
    assert payload["immutable_terminal"]["disposition"] == "ITERATE"


def test_metric_archive_binds_every_family_and_metric_layer() -> None:
    payload = load_json(audit.MANIFEST_PATH)
    archive = payload["metric_archive"]
    assert tuple(archive["per_family_sha256"]) == audit.FAMILIES
    assert set(archive["covered_fields"]) == {
        "aggregate_metrics",
        "cause_specific_recall",
        "severity_specific_recall",
        "bootstrap_95pct",
        "false_alarm_counts_and_exposure",
        "detected_and_censored_delay",
        "acceptance_gates",
        "candidate_parameters_and_seeds",
    }


def test_terminal_phase_state_reads_paths_instead_of_phase_constants(tmp_path: Path) -> None:
    paths = audit.production_paths(tmp_path)
    paths.ledger.parent.mkdir(parents=True)
    paths.result.parent.mkdir(parents=True)
    paths.ledger.write_text("claim", encoding="utf-8")
    paths.result.write_text("result", encoding="utf-8")
    assert audit.terminal_phase_state(paths) == {
        "claim_exists": True,
        "accessed_exists": False,
        "complete_exists": False,
        "result_exists": True,
    }
    historical_source = inspect.getsource(v16.verify_evaluation)
    assert '"production_ledger_created": False' in historical_source
    assert '"production_result_created": False' in historical_source


def test_complete_ledger_chain_requires_access_claim_and_immutable_bindings() -> None:
    claim = _claim("IN_PROGRESS", False, 0)
    accessed = _claim("ACCESS_CLAIMED", True, 1)
    complete = _claim("COMPLETE", True, 1)
    complete["result_sha256"] = "c" * 64
    result = {
        "run_identity": "a" * 64,
        "evaluator": claim["evaluator"],
        "inputs": claim["inputs"],
    }
    audit.validate_ledger_chain(claim, accessed, complete, result, result_sha256="c" * 64)
    accessed["run_identity"] = "d" * 64
    with pytest.raises(ValueError, match="immutable field run_identity"):
        audit.validate_ledger_chain(claim, accessed, complete, result, result_sha256="c" * 64)


def test_complete_ledger_chain_rejects_skipped_access_boundary() -> None:
    claim = _claim("IN_PROGRESS", False, 0)
    accessed = _claim("IN_PROGRESS", False, 0)
    complete = _claim("COMPLETE", True, 1)
    complete["result_sha256"] = "c" * 64
    result = {
        "run_identity": "a" * 64,
        "evaluator": claim["evaluator"],
        "inputs": claim["inputs"],
    }
    with pytest.raises(ValueError, match="ACCESS_CLAIMED"):
        audit.validate_ledger_chain(claim, accessed, complete, result, result_sha256="c" * 64)


def test_transfer_classification_distinguishes_eligible_and_ineligible() -> None:
    passing = {"acceptance_gates": {"all_pass": True}}
    failing = {"acceptance_gates": {"all_pass": False}}
    assert audit.classify_transfer({"eligible": True}, failing) == "calibration_transfer_failure"
    assert (
        audit.classify_transfer({"eligible": False}, failing)
        == "detector_family_scientific_failure"
    )
    assert audit.classify_transfer({"eligible": True}, passing) == "confirmed_transfer"
    assert audit.classify_transfer({"eligible": False}, passing) == "insufficient_evidence"


@pytest.mark.parametrize("family", audit.FAMILIES)
def test_validation_family_flags_match_frozen_reference_formula(family: str) -> None:
    actual = np.asarray([100, 100, 100, 30, 20, 10, 100, 100], dtype=float)
    seasonal = np.full(len(actual), 100.0)
    lower = np.full(len(actual), 80.0)
    median = np.full(len(actual), 100.0)
    upper = np.full(len(actual), 120.0)
    parameters: dict[str, dict[str, object]] = {
        "D0": {"ratio": 0.65, "window": 3, "consecutive": 2},
        "D1": {"window": 4, "multiplier": 2.5, "consecutive": 2},
        "D2": {"consecutive": 2},
        "D3": {"drift": 0.25, "threshold": 3.0},
        "D4": {"alpha": 0.1, "threshold": 0.5},
        "D5": {"penalty": 1.0, "min_size": 2},
    }
    quantiles = (lower, median, upper) if family in {"D2", "D3", "D4"} else None
    observed = evaluation._candidate_flags(family, parameters[family], actual, seasonal, quantiles)
    if family == "D0":
        expected = persistent_flags(seasonal_residual_flags(actual, seasonal, 0.65, 3), 2)
    elif family == "D1":
        series = pd.Series(actual)
        rolling_median = series.rolling(4, min_periods=1).median().shift(1).to_numpy()
        rolling_mad = (
            series.rolling(4, min_periods=1)
            .apply(lambda values: float(np.median(np.abs(values - np.median(values)))), raw=True)
            .shift(1)
            .to_numpy()
        )
        expected = persistent_flags(actual < rolling_median - 2.5 * np.maximum(rolling_mad, 1.0), 2)
    elif family == "D2":
        expected = persistent_flags(two_sided_interval_violation(actual, lower, upper), 2)
    elif family == "D3":
        expected = cusum_flags((median - actual) / np.maximum(median - lower, 1.0), 0.25, 3.0)
    elif family == "D4":
        expected = ewma_flags((median - actual) / np.maximum(median - lower, 1.0), 0.1, 0.5)
    else:
        expected = pelt_change_flags((seasonal - actual) / np.maximum(seasonal, 1.0), 1.0, 2)
    assert np.array_equal(observed, expected)


def test_feature_preprocessing_is_timestamp_representation_invariant() -> None:
    rows = 700
    seconds = np.arange(rows, dtype=np.int64) * 900 + 1_770_595_200
    base = pd.DataFrame(
        {
            "timestamp": seconds,
            "impressions": np.arange(rows, dtype=float) + 100,
            "ctr": np.full(rows, 0.05),
            "cvr": np.full(rows, 0.2),
            "remaining_budget": np.linspace(1000, 900, rows),
            "campaign_archetype": np.zeros(rows),
        }
    )
    encoded = base.copy()
    encoded["timestamp"] = pd.to_datetime(encoded["timestamp"], unit="s", utc=True)
    encoded["timestamp"] = (encoded["timestamp"].astype("int64") // 1_000_000_000).astype("int64")
    first, first_index = trajectory_features(base)
    second, second_index = trajectory_features(encoded)
    assert np.array_equal(first_index, second_index)
    assert np.array_equal(first, second)


def test_archive_source_cannot_open_population_or_protected_experiments() -> None:
    source = Path(audit.__file__).read_text(encoding="utf-8")
    assert "population.jsonl" not in source
    assert ".open(" not in source
    assert "experiments/E10" not in source
    assert "experiments/E11" not in source


def test_prospective_plan_excludes_v2_validation_as_design_input() -> None:
    plan = load_json(audit.MANIFEST_PATH)["prospective_e1_v3"]
    assert plan["parameter_source"] == "train_and_calibration_only"
    assert plan["validation_population"] == "new_campaign_disjoint_population"
    assert plan["validation_seed_policy"] == "new_prespecified_seed_namespace"
    assert len(plan["prohibited_design_inputs"]) == 4
