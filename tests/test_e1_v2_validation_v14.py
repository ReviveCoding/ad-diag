from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from ad_diag import e1_v2_validation_determinism_v10_1 as deterministic
from ad_diag import e1_v2_validation_science_v10 as science
from ad_diag import e1_v2_validation_v11_runtime as v11
from ad_diag import e1_v2_validation_v12_runtime as v12
from ad_diag import e1_v2_validation_v13_runtime as v13
from ad_diag import e1_v2_validation_v14 as command
from ad_diag import e1_v2_validation_v14_runtime as runtime
from ad_diag.util import ROOT, load_json


def _profile(*, durable: bool = True) -> v11.AnchorProfile:
    return v11.AnchorProfile(
        100.0,
        0.1,
        0.1,
        1_000_000_000.0 if durable else 1.0,
        90.0 if durable else 0.25,
        2.0,
    )


def _cell(cause: str) -> tuple[int, float]:
    for slot, (label, severity) in enumerate(deterministic.ordered_cells()[: v11.CAMPAIGNS]):
        if label == cause:
            return slot, severity
    raise AssertionError(f"missing frozen cell for {cause}")


def _valid_row(cause: str) -> dict[str, object]:
    row: dict[str, object] = {
        "RB_true": 10.0,
        "A_true": 1,
        "baseline_expected_delivery": 2.0,
        "fault_expected_delivery": 1.0,
        "I_true": 10,
        "Click_true": 2,
        "Conversion_true": 1,
        "Spend_true": 1.0,
        "baseline_I_true": 10,
        "baseline_Click_true": 2,
        "baseline_Conversion_true": 1,
        "baseline_expected_clicks": 2.0,
        "fault_expected_clicks": 1.0,
        "baseline_expected_conversions": 1.0,
        "fault_expected_conversions": 0.5,
        "affected_telemetry_channels": [],
        "impressions": 10,
        "clicks": 2,
        "conversions": 1,
        "actual_spend": 1.0,
    }
    if cause == "BUDGET_EXHAUSTION":
        row.update(A_true=0, RB_true=0.0, fault_expected_delivery=0.0)
    elif cause == "PERFORMANCE_REGIME_SHIFT":
        row["fault_expected_delivery"] = 2.0
    elif cause == "TELEMETRY_CORRUPTION":
        row.update(
            fault_expected_delivery=2.0,
            affected_telemetry_channels=["impressions", "clicks", "conversions", "actual_spend"],
            impressions=7,
        )
    return row


def _valid_records(
    profile: v11.AnchorProfile, allocation: v11.Allocation, start: object
) -> Iterator[dict[str, object]]:
    del profile, start
    yield from ({} for _ in range(allocation.onset))
    yield from (_valid_row(allocation.cause) for _ in range(v11.FAULT_INTERVALS))


def _valid_budget(
    profile: v11.AnchorProfile, allocation: v11.Allocation
) -> tuple[Sequence[float], Sequence[float]]:
    del profile, allocation
    return (100.0,) * 96, (2.0,) * 96


def _allocation(cause: str, campaign: str = "E1V2V10_1_000000") -> v11.Allocation:
    slot, severity = _cell(cause)
    return v11.Allocation(
        campaign, cause, severity, v11.onset_for_slot(slot), f"ad-diag:e1-v2:v10:validation:{slot}"
    )


def test_v14_execution_contract_and_schemas_are_closed() -> None:
    payload = command.verify_execution()
    schema = load_json(command.EXECUTION_SCHEMA_PATH)
    population_schema = load_json(command.POPULATION_SCHEMA_PATH)
    Draft202012Validator.check_schema(schema)
    Draft202012Validator.check_schema(population_schema)
    Draft202012Validator(schema).validate(payload)
    assert schema["additionalProperties"] is False
    assert population_schema["additionalProperties"] is False
    assert payload["control_flow_contract"]["scientific_semantics_changed"] is False
    assert payload["failed_v13_provenance"]["partial_staging_inspected"] is False


def test_exact_v13_delivery_failure_is_reproduced_then_rejected_preallocation() -> None:
    cause = "SUPPLY_COLLAPSE"
    allocation = _allocation(cause)

    def no_op(
        profile: v11.AnchorProfile, item: v11.Allocation, start: object
    ) -> Iterator[dict[str, object]]:
        del profile, start
        yield from ({} for _ in range(item.onset))
        row = _valid_row(cause)
        row["fault_expected_delivery"] = row["baseline_expected_delivery"]
        yield from (dict(row) for _ in range(v11.FAULT_INTERVALS))

    records = tuple(no_op(_profile(), allocation, object()))
    with pytest.raises(ValueError, match=runtime.FAILED_V13_EXCEPTION):
        v11.validate_no_op(records, allocation)
    assert v13.candidate_passes_frozen_eligibility(
        _profile(), allocation.campaign_id, cause, allocation.severity
    )
    assert not runtime.candidate_passes_frozen_eligibility(
        _profile(),
        allocation.campaign_id,
        cause,
        allocation.severity,
        record_factory=no_op,
    )


@pytest.mark.parametrize("cause", science.CANONICAL_LABELS)
def test_every_family_passes_complete_preallocation_predicate(cause: str) -> None:
    allocation = _allocation(cause)
    assert runtime.candidate_passes_frozen_eligibility(
        _profile(),
        allocation.campaign_id,
        cause,
        allocation.severity,
        record_factory=_valid_records,
        budget_window_factory=_valid_budget,
    )


@pytest.mark.parametrize("cause", science.CANONICAL_LABELS)
def test_every_family_rejects_real_deterministic_late_no_op(cause: str) -> None:
    runtime.enable_semantics_preserving_metadata_cache()
    allocation = _allocation(cause)
    assert not runtime.candidate_passes_frozen_eligibility(
        _profile(durable=False),
        allocation.campaign_id,
        cause,
        allocation.severity,
    )


def test_full_120_campaign_rehearsal_is_balanced_and_causally_non_no_op() -> None:
    checked: list[tuple[str, float, int]] = []

    def records(
        profile: v11.AnchorProfile, allocation: v11.Allocation, start: object
    ) -> Iterator[dict[str, object]]:
        checked.append((allocation.cause, allocation.severity, allocation.onset))
        yield from _valid_records(profile, allocation, start)

    allocations, profiles = runtime.allocate_frozen_profiles(
        lambda campaign: _profile(),
        record_factory=records,
        budget_window_factory=_valid_budget,
    )
    causes, severities = v11.allocation_counts(allocations)
    assert len(allocations) == len(profiles) == len(checked) == 120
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
    assert set(severities.values()) == {6}
    assert Counter(cause for cause, _, _ in checked) == Counter(item.cause for item in allocations)
    assert all(1344 <= onset < 2016 for _, _, onset in checked)


def test_rejection_resampling_is_deterministic_for_a_frozen_cell() -> None:
    calls: list[str] = []

    def records(
        profile: v11.AnchorProfile, allocation: v11.Allocation, start: object
    ) -> Iterator[dict[str, object]]:
        calls.append(allocation.campaign_id)
        yield from _valid_records(profile, allocation, start)

    def budget(
        profile: v11.AnchorProfile, allocation: v11.Allocation
    ) -> tuple[Sequence[float], Sequence[float]]:
        del profile
        if allocation.campaign_id.endswith("000000"):
            return (100.0,) * 96, (0.0,) * 96
        return _valid_budget(_profile(), allocation)

    first, _ = runtime.allocate_frozen_profiles(
        lambda campaign: _profile(),
        accepted_count=1,
        record_factory=records,
        budget_window_factory=budget,
    )
    assert first[0].campaign_id == "E1V2V10_1_000001"
    assert calls == ["E1V2V10_1_000000", "E1V2V10_1_000001"]
    calls.clear()
    second, _ = runtime.allocate_frozen_profiles(
        lambda campaign: _profile(),
        accepted_count=1,
        record_factory=records,
        budget_window_factory=budget,
    )
    assert second == first
    assert calls == ["E1V2V10_1_000000", "E1V2V10_1_000001"]


def test_attempt_limit_terminates_when_every_candidate_is_a_no_op() -> None:
    def no_op(
        profile: v11.AnchorProfile, allocation: v11.Allocation, start: object
    ) -> Iterator[dict[str, object]]:
        del profile, start
        yield from ({} for _ in range(allocation.onset))
        row = _valid_row(allocation.cause)
        row["A_true"] = 1
        yield from (dict(row) for _ in range(v11.FAULT_INTERVALS))

    with pytest.raises(RuntimeError, match="attempt budget"):
        runtime.allocate_frozen_profiles(
            lambda campaign: _profile(),
            accepted_count=1,
            attempt_limit=3,
            record_factory=no_op,
            budget_window_factory=lambda profile, allocation: ((100.0,) * 96, (0.0,) * 96),
        )


def test_budget_and_telemetry_additional_frozen_predicates_reject() -> None:
    budget = _allocation("BUDGET_EXHAUSTION")
    assert not runtime.candidate_passes_frozen_eligibility(
        _profile(),
        budget.campaign_id,
        budget.cause,
        budget.severity,
        record_factory=_valid_records,
        budget_window_factory=lambda profile, allocation: ((100.0,) * 96, (0.0,) * 96),
    )

    telemetry = _allocation("TELEMETRY_CORRUPTION")

    def unchanged(
        profile: v11.AnchorProfile, allocation: v11.Allocation, start: object
    ) -> Iterator[dict[str, object]]:
        for row in _valid_records(profile, allocation, start):
            if row:
                row["impressions"] = row["I_true"]
            yield row

    assert not runtime.candidate_passes_frozen_eligibility(
        _profile(),
        telemetry.campaign_id,
        telemetry.cause,
        telemetry.severity,
        record_factory=unchanged,
    )


def test_unexpected_causal_invariant_error_fails_closed() -> None:
    allocation = _allocation("PERFORMANCE_REGIME_SHIFT")

    def corrupt(
        profile: v11.AnchorProfile, item: v11.Allocation, start: object
    ) -> Iterator[dict[str, object]]:
        del profile, start
        yield from ({} for _ in range(item.onset))
        row = _valid_row(item.cause)
        row["I_true"] = 9
        yield from (dict(row) for _ in range(v11.FAULT_INTERVALS))

    with pytest.raises(ValueError, match="changed latent impressions"):
        runtime.candidate_passes_frozen_eligibility(
            _profile(),
            allocation.campaign_id,
            allocation.cause,
            allocation.severity,
            record_factory=corrupt,
        )


def test_metadata_cache_preserves_generated_record_values() -> None:
    allocation = _allocation("SUPPLY_COLLAPSE")
    before = list(
        __import__("itertools").islice(
            v11.campaign_records(_profile(), allocation, runtime.ELIGIBILITY_EPOCH), 3
        )
    )
    runtime.enable_semantics_preserving_metadata_cache()
    after = list(
        __import__("itertools").islice(
            v11.campaign_records(_profile(), allocation, runtime.ELIGIBILITY_EPOCH), 3
        )
    )
    assert after == before


def test_v12_integrity_algorithms_remain_directly_bound() -> None:
    assert runtime.canonical_json is v12.canonical_json
    assert runtime.verify_population is v12.verify_population
    assert runtime.publish_v14_population is v12.publish_v12_population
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


def test_production_constructor_requires_separate_acknowledgement() -> None:
    with pytest.raises(PermissionError, match="separate explicit authorization"):
        command.main(["construct"])
