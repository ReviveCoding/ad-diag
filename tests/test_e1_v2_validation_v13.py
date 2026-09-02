from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from ad_diag import e1_v2_validation_determinism_v10_1 as deterministic
from ad_diag import e1_v2_validation_science_v10 as science
from ad_diag import e1_v2_validation_v11 as v11_command
from ad_diag import e1_v2_validation_v11_runtime as v11
from ad_diag import e1_v2_validation_v12_runtime as v12
from ad_diag import e1_v2_validation_v13 as command
from ad_diag import e1_v2_validation_v13_runtime as runtime
from ad_diag.util import ROOT, load_json


def _profile(*, durable: bool) -> v11.AnchorProfile:
    if durable:
        return v11.AnchorProfile(100.0, 0.1, 0.1, 1_000_000_000.0, 90.0, 2.0)
    return v11.AnchorProfile(100.0, 0.1, 0.1, 1.0, 0.25, 2.0)


def _pacing_cell() -> tuple[str, float]:
    return deterministic.ordered_cells()[1]


def test_v13_execution_contract_and_schema_are_closed() -> None:
    payload = command.verify_execution()
    schema = load_json(command.EXECUTION_SCHEMA_PATH)
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(payload)
    assert schema["additionalProperties"] is False
    assert payload["control_flow_contract"]["scientific_semantics_changed"] is False
    assert payload["failed_v12_provenance"]["partial_staging_inspected"] is False


def test_exact_v12_pacing_failure_is_reproduced_and_becomes_ineligible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cause, severity = _pacing_cell()
    allocation = runtime.allocation_for_cell("E1V2V10_1_000001", cause, severity)
    profile = _profile(durable=False)
    assert v11_command._candidate_eligible(profile, cause, severity)
    records = tuple(
        [{}] * allocation.onset
        + [
            {
                "RB_true": 0.0,
                "baseline_expected_delivery": 2.0,
                "fault_expected_delivery": 1.0,
            }
        ]
        * v11.FAULT_INTERVALS
    )
    with pytest.raises(ValueError, match=runtime.FAILED_V12_EXCEPTION):
        v11.validate_no_op(records, allocation)
    monkeypatch.setattr(v11, "campaign_records", lambda *args, **kwargs: iter(records))
    assert not runtime.candidate_passes_frozen_eligibility(
        profile, allocation.campaign_id, cause, severity
    )


def test_pacing_candidate_is_accepted_only_after_frozen_window_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cause, severity = _pacing_cell()
    campaign = "E1V2V10_1_000001"
    allocation = runtime.allocation_for_cell(campaign, cause, severity)
    records = tuple(
        [{}] * allocation.onset
        + [
            {
                "RB_true": 1.0,
                "baseline_expected_delivery": 2.0,
                "fault_expected_delivery": 1.0,
            }
        ]
        * v11.FAULT_INTERVALS
    )
    monkeypatch.setattr(v11, "campaign_records", lambda *args, **kwargs: iter(records))
    assert runtime.candidate_passes_frozen_eligibility(
        _profile(durable=True), campaign, cause, severity
    )


def test_deterministic_rejection_advances_ordinal_for_same_cell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    def factory(campaign_id: str) -> v11.AnchorProfile:
        seen.append(campaign_id)
        # Slot 0 (budget) accepts ordinal 0. Pacing rejects ordinal 1 and
        # accepts ordinal 2 under the unchanged frozen trajectory check.
        return _profile(durable=campaign_id != "E1V2V10_1_000001")

    original = runtime.candidate_passes_frozen_eligibility

    def eligibility(
        profile: v11.AnchorProfile, campaign_id: str, cause: str, severity: float
    ) -> bool:
        if cause == "PACING_THROTTLE":
            return campaign_id != "E1V2V10_1_000001"
        return original(profile, campaign_id, cause, severity)

    monkeypatch.setattr(runtime, "candidate_passes_frozen_eligibility", eligibility)
    allocations, profiles = runtime.allocate_frozen_profiles(factory, accepted_count=2)
    assert [item.campaign_id for item in allocations] == [
        "E1V2V10_1_000000",
        "E1V2V10_1_000002",
    ]
    assert seen == [
        "E1V2V10_1_000000",
        "E1V2V10_1_000001",
        "E1V2V10_1_000002",
    ]
    assert set(profiles) == {item.campaign_id for item in allocations}
    seen.clear()
    again, _ = runtime.allocate_frozen_profiles(factory, accepted_count=2)
    assert again == allocations
    assert seen == [
        "E1V2V10_1_000000",
        "E1V2V10_1_000001",
        "E1V2V10_1_000002",
    ]


@pytest.mark.parametrize("severity", science.SEVERITY_GRID)
def test_every_frozen_pacing_severity_has_deterministic_boundary_behavior(
    severity: float,
) -> None:
    cause = "PACING_THROTTLE"
    # Every frozen severity is checked at both onset extrema without executing
    # a production allocation or seed.
    allocation_low = v11.Allocation("E1V2V10_1_000000", cause, severity, 1344, "synthetic")
    allocation_high = v11.Allocation("E1V2V10_1_000000", cause, severity, 2015, "synthetic")
    base = v11._baseline_state(_profile(durable=True), allocation_low, 1344)
    low = v11._fault_state(base, allocation_low, True, 1_000_000_000.0)
    high = v11._fault_state(base, allocation_high, True, 1_000_000_000.0)
    baseline = v11._fault_state(base, allocation_low, False, 1_000_000_000.0)
    assert low["P"] == high["P"] < baseline["P"]


@pytest.mark.parametrize("slot", [0, 119])
def test_onset_boundaries_remain_frozen(slot: int) -> None:
    cause, severity = deterministic.ordered_cells()[slot]
    allocation = runtime.allocation_for_cell("E1V2V10_1_000777", cause, severity)
    assert allocation.onset == v11.onset_for_slot(slot)
    assert 1344 <= allocation.onset < 2016


@pytest.mark.parametrize(
    "cause", [label for label in science.CANONICAL_LABELS if label != "PACING_THROTTLE"]
)
def test_non_pacing_eligibility_is_byte_semantically_unchanged(
    cause: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _profile(durable=True)
    severity = 0.3
    expected = v11_command._candidate_eligible(profile, cause, severity)
    monkeypatch.setattr(
        v11,
        "campaign_records",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not generate")),
    )
    assert (
        runtime.candidate_passes_frozen_eligibility(profile, "E1V2V10_1_000000", cause, severity)
        is expected
    )


def test_attempt_limit_and_namespace_are_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        runtime, "candidate_passes_frozen_eligibility", lambda *args, **kwargs: False
    )
    with pytest.raises(RuntimeError, match="attempt budget"):
        runtime.allocate_frozen_profiles(
            lambda campaign: _profile(durable=False), accepted_count=1, attempt_limit=2
        )
    for invalid in ("train_000001", "E1V2V10_1_1", "E1V2V10_1_abcdef"):
        with pytest.raises(ValueError):
            runtime.candidate_ordinal(invalid)


def test_v12_integrity_algorithms_are_directly_preserved() -> None:
    assert runtime.canonical_json is v12.canonical_json
    assert runtime.verify_population is v12.verify_population
    assert runtime.publish_v13_population is v12.publish_v12_population
    assert runtime.Expectations is v12.Expectations


def test_verify_cli_has_no_production_or_protected_access(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    forbidden = {
        ROOT / "data/prepared/e1_v2_validation",
        ROOT / "artifacts/cache/e1_v2/one_shot_ledger.json",
        ROOT / "artifacts/experiments/E1_v2/result.json",
        ROOT / "artifacts/experiments/E10",
        ROOT / "artifacts/experiments/E11",
    }
    original = Path.open

    def guarded_open(path: Path, *args: object, **kwargs: object):
        if path in forbidden:
            raise AssertionError("protected path accessed")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    assert command.main(["verify-execution"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["production_validation_generated"] is False
    assert summary["validation_records_inspected"] is False
    assert summary["validation_evaluated"] is False
    assert summary["E10_accessed"] is False and summary["E11_accessed"] is False


def test_production_constructor_is_not_invoked_without_acknowledgement() -> None:
    with pytest.raises(PermissionError, match="separate explicit authorization"):
        command.main(["construct"])


def test_timestamp_origin_is_not_an_rng_or_causal_input() -> None:
    cause, severity = _pacing_cell()
    allocation = runtime.allocation_for_cell("E1V2V10_1_000001", cause, severity)
    profile = _profile(durable=True)
    state = v11._fault_state(
        v11._baseline_state(profile, allocation, allocation.onset),
        allocation,
        True,
        profile.initial_budget,
    )
    first = v11._draw_counts(state, allocation, allocation.onset)
    second = v11._draw_counts(state, allocation, allocation.onset)
    assert first == second
    assert runtime.ELIGIBILITY_EPOCH == datetime(2000, 1, 3, tzinfo=timezone.utc)
