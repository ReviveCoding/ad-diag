from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, ValidationError

from ad_diag import e1_v2_validation_science_v10 as science
from ad_diag import e1_v2_validation_v11 as v11
from ad_diag import e1_v2_validation_v11_runtime as runtime
from ad_diag.util import ROOT, load_json


def _roots(tmp_path: Path) -> runtime.ExecutionRoots:
    repository = tmp_path / "repository"
    (repository / "data/prepared").mkdir(parents=True)
    return runtime.ExecutionRoots(
        repository=repository,
        population=repository / "data/prepared/e1_v2_validation",
        population_manifest=repository / "data/prepared/e1_v2_validation_manifest.json",
        ledger=repository / "artifacts/cache/e1_v2/one_shot_ledger.json",
        result=repository / "artifacts/experiments/E1_v2/result.json",
        staging_parent=repository / "data/prepared",
    )


def _anchor() -> runtime.AnchorProfile:
    return runtime.AnchorProfile(100.0, 0.1, 0.1, 10_000.0, 28.0, 2.0)


def _allocation(cause: str = "SUPPLY_COLLAPSE") -> runtime.Allocation:
    return runtime.Allocation("E1V2V10_1_000000", cause, 0.3, 1344, "synthetic")


def _binding() -> dict[str, object]:
    return {
        "v9_lock_sha256": "a" * 64,
        "v9_marker_sha256": "b" * 64,
        "v10_manifest_sha256": "c" * 64,
        "v10_1_manifest_sha256": "d" * 64,
        "v11_execution_sha256": "e" * 64,
        "population_manifest_sha256": "f" * 64,
        "primary_candidate_identity": "9ddd9d03b35d18eae36db79e48cb1a0ea02ea19df37a98c8fe1aada13466136a",
        "family_representatives": {
            family: f"{index}" * 64 for index, family in enumerate(runtime.FAMILIES, 1)
        },
        "cuda": {
            "device_type": "cuda",
            "gpu_device_id": 0,
            "num_gpu": 1,
            "device_name": runtime.REQUIRED_GPU,
            "lightgbm_version": "4.7.0",
            "lightgbm_library_sha256": runtime.REQUIRED_LIGHTGBM_SHA256,
        },
    }


def _record() -> dict[str, object]:
    record: dict[str, object] = {
        "timestamp": "2030-01-07T00:00:00+00:00",
        "campaign_identity": "E1V2V10_1_000000",
        "I_true": 1,
    }
    for name in science.validate_manifest()["observability_contract"]["detector_visible_fields"]:
        record[str(name)] = 0
    return record


def test_v11_execution_manifest_and_parent_bindings_validate() -> None:
    execution = v11.verify_execution()
    assert execution["protocol_identifier"] == runtime.V11_PROTOCOL
    assert execution["execution_contract"]["population"]["rows"] == runtime.POPULATION_ROWS


def test_first_120_allocation_has_all_causes_and_maximal_balance() -> None:
    allocations = runtime.frozen_allocations(lambda campaign, cause, severity: True)
    causes, severities = runtime.allocation_counts(allocations)
    assert tuple(causes[label] for label in science.CANONICAL_LABELS) == (
        14,
        14,
        14,
        13,
        13,
        13,
        13,
        13,
        13,
    )
    assert len(causes) == 9 and set(severities.values()) == {6}
    assert runtime.POPULATION_ROWS == runtime.CAMPAIGNS * runtime.INTERVALS_PER_CAMPAIGN


@pytest.mark.parametrize("cause", science.CANONICAL_LABELS)
def test_nine_causal_transformations_change_only_their_frozen_semantics(cause: str) -> None:
    allocation = _allocation(cause)
    base = runtime._baseline_state(_anchor(), allocation, allocation.onset)
    state = runtime._fault_state(base, allocation, True, 5000.0)
    if cause == "PACING_THROTTLE":
        assert state["P"] < runtime._fault_state(base, allocation, False, 5000.0)["P"]
    elif cause == "UNDER_BIDDING":
        assert state["B"] < base["B"]
    elif cause == "COMPETITION_SHOCK":
        assert state["C"] > base["C"]
    elif cause == "SUPPLY_COLLAPSE":
        assert state["S"] < base["S"]
    elif cause == "DEAL_ELIGIBILITY_FAILURE":
        assert state["D"] < base["D"]
    elif cause == "TARGETING_RESTRICTION":
        assert state["T"] < base["T"]
    elif cause == "PERFORMANCE_REGIME_SHIFT":
        assert state["CTR"] < base["CTR"] and state["CVR"] < base["CVR"]
    elif cause == "TELEMETRY_CORRUPTION":
        assert state == runtime._fault_state(base, allocation, False, 5000.0)


def test_deterministic_thinning_streams_and_common_random_numbers() -> None:
    allocation = _allocation()
    state = runtime._fault_state(
        runtime._baseline_state(_anchor(), allocation, 5), allocation, False, 10.0
    )
    first = runtime._draw_counts(state, allocation, 5)
    second = runtime._draw_counts(state, allocation, 5)
    assert first == second
    assert first.supply >= first.targeted >= first.deal >= first.budget_available >= first.paced
    assert runtime.deterministic.philox_key(
        1, allocation.campaign_id, 5, "supply"
    ) != runtime.deterministic.philox_key(1, allocation.campaign_id, 5, "deal")


def test_budget_and_pacing_no_op_rules_are_distinct() -> None:
    budget = _allocation("BUDGET_EXHAUSTION")
    pacing = _allocation("PACING_THROTTLE")
    budget_fault_rows = [
        {
            "A_true": 0,
            "RB_true": 0.0,
            "affected_telemetry_channels": [],
            "baseline_expected_delivery": 2.0,
            "fault_expected_delivery": 0.0,
            "I_true": 1,
            "baseline_I_true": 1,
        }
    ] * 96
    budget_rows = [{}] * budget.onset + budget_fault_rows
    runtime.validate_no_op(budget_rows, budget)
    pacing_fault_rows = [
        {
            "A_true": 1,
            "RB_true": 2.0,
            "affected_telemetry_channels": [],
            "baseline_expected_delivery": 2.0,
            "fault_expected_delivery": 1.0,
            "I_true": 1,
            "baseline_I_true": 1,
        }
    ] * 96
    pacing_rows = [{}] * pacing.onset + pacing_fault_rows
    runtime.validate_no_op(pacing_rows, pacing)


def test_feature_projection_excludes_hidden_ground_truth() -> None:
    record = _record()
    record["canonical_cause_label"] = "SUPPLY_COLLAPSE"
    visible = runtime.detector_visible(record)
    assert "canonical_cause_label" not in visible
    assert set(visible) == set(
        science.validate_manifest()["observability_contract"]["detector_visible_fields"]
    )


def test_atomic_synthetic_publication_and_destination_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots = _roots(tmp_path)
    allocations = (_allocation(), _allocation("TARGETING_RESTRICTION"))
    anchors = {item.campaign_id: _anchor() for item in allocations}
    monkeypatch.setattr(runtime, "validate_no_op", lambda records, allocation: None)
    monkeypatch.setattr(
        runtime, "campaign_records", lambda anchor, allocation, start: iter([_record(), _record()])
    )
    manifest = runtime.publish_synthetic_population(
        roots,
        allocations,
        anchors,
        datetime(2030, 1, 7, tzinfo=timezone.utc),
        _testing_expected_rows=4,
        _testing_expected_campaigns=2,
    )
    assert manifest["rows"] == 4 and roots.population_manifest.is_file()
    with pytest.raises(FileExistsError):
        runtime.publish_synthetic_population(
            roots,
            allocations,
            anchors,
            datetime(2030, 1, 7, tzinfo=timezone.utc),
            _testing_expected_rows=4,
            _testing_expected_campaigns=2,
        )


def test_interruption_retains_no_valid_population_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots = _roots(tmp_path)
    allocations = (_allocation(),)
    monkeypatch.setattr(runtime, "validate_no_op", lambda records, allocation: None)
    monkeypatch.setattr(
        runtime, "campaign_records", lambda anchor, allocation, start: iter([_record()])
    )
    with pytest.raises(RuntimeError):
        runtime.publish_synthetic_population(
            roots,
            allocations,
            {allocations[0].campaign_id: _anchor()},
            datetime(2030, 1, 7, tzinfo=timezone.utc),
            failure_hook=lambda point: (
                (_ for _ in ()).throw(RuntimeError("interrupt"))
                if point == "rows_written"
                else None
            ),
            _testing_expected_rows=1,
            _testing_expected_campaigns=1,
        )
    assert not roots.population.exists() and not roots.population_manifest.exists()


def test_one_shot_claim_precedes_read_and_rejects_second_attempt(tmp_path: Path) -> None:
    roots = _roots(tmp_path)
    observed: list[bool] = []
    ledger = runtime.claim_one_shot(
        roots, _binding(), before_read=lambda: observed.append(roots.ledger.exists())
    )
    assert observed == [True] and ledger["validation_accessed"] is False
    with pytest.raises(PermissionError):
        runtime.claim_one_shot(roots, _binding())
    terminal = runtime.terminal_ledger(roots, ledger, "INTERRUPTED", validation_accessed=False)
    assert terminal["state"] == "INTERRUPTED"


def test_one_shot_evaluator_claims_before_reader_and_never_fits(tmp_path: Path) -> None:
    roots = _roots(tmp_path)
    binding = _binding()
    identities = binding["family_representatives"]
    assert isinstance(identities, Mapping)
    seen: list[bool] = []

    def read_outcomes() -> Mapping[str, list[dict[str, bool]]]:
        seen.append(roots.ledger.exists())
        return {family: [{"detected": family == "D0"}] * 120 for family in runtime.FAMILIES}

    result = runtime.evaluate_one_shot(
        roots,
        binding,
        cuda=_binding()["cuda"],
        primary_identity=str(identities["D0"]),
        family_identities={str(key): str(value) for key, value in identities.items()},
        outcome_reader=read_outcomes,
    )
    assert seen == [True]
    assert result["production_model_fits"] == 0
    assert result["production_candidate_reselections"] == 0
    assert (roots.ledger.parent / f"{roots.ledger.name}.complete.json").is_file()


def test_singleton_is_advisory_lock_not_parent_command_matching(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    with (
        runtime.production_singleton(repository),
        pytest.raises(RuntimeError, match="holds the production lock"),
        runtime.production_singleton(repository),
    ):
        pass
    # The implementation contains no process/parent command-line heuristic.
    source = Path(runtime.__file__).read_text(encoding="utf8")
    assert "command-line" in source and "psutil" not in source


def test_cuda_boundary_and_primary_immutability_fail_closed() -> None:
    identity = _binding()["cuda"]
    assert isinstance(identity, Mapping)
    runtime.validate_cuda_backend(identity)
    bad = dict(identity)
    bad["device_type"] = "gpu"
    with pytest.raises(RuntimeError):
        runtime.validate_cuda_backend(bad)
    outcomes = {family: [{"detected": True}] * 120 for family in runtime.FAMILIES}
    with pytest.raises(ValueError):
        runtime.evaluate_locked_outcomes(
            outcomes,
            cuda=identity,
            primary_identity="wrong",
            family_identities=_binding()["family_representatives"],
        )


def test_micro_gate_and_bootstrap_are_deterministic() -> None:
    outcomes = [{"detected": index < 108} for index in range(120)]
    assert runtime.micro_event_recall(outcomes) == 0.9
    assert runtime.bootstrap_metric(outcomes) == runtime.bootstrap_metric(outcomes)


def test_schemas_are_draft_2020_12_and_reject_invalid_execution() -> None:
    execution = copy.deepcopy(dict(load_json(v11.EXECUTION_PATH)))
    execution["extra"] = True
    schema = load_json(v11.SCHEMA_PATH)
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(execution)


def test_cli_verify_is_read_only_and_no_real_validation_path_is_touched() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "ad_diag.e1_v2_validation_v11", "verify-execution"],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["status"] == "FROZEN"
    assert not (ROOT / "data/prepared/e1_v2_validation").exists()
    assert not (ROOT / "artifacts/experiments/E10").exists()
    assert not (ROOT / "artifacts/experiments/E11").exists()
