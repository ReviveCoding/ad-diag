"""V14 pre-allocation causal-eligibility correction for E1-v2 validation.

V10.1 freezes first-eligible deterministic rejection sampling.  V11 evaluated
the complete causal no-op predicates only after allocation, and v13 moved only
the pacing checks before allocation.  V14 applies those already-frozen checks
to every cause before a candidate can become an accepted allocation.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import datetime, timezone
from functools import cache
from itertools import islice

from ad_diag import e1_v2_validation_determinism_v10_1 as deterministic
from ad_diag import e1_v2_validation_v11 as v11_command
from ad_diag import e1_v2_validation_v11_runtime as v11
from ad_diag import e1_v2_validation_v12_runtime as v12
from ad_diag import e1_v2_validation_v13_runtime as v13

V14_PROTOCOL = "ad-diag-e1-v2-validation-execution-v14"
FAILED_V13_EXCEPTION = "delivery fault is a causal no-op"
ELIGIBILITY_EPOCH = datetime(2000, 1, 3, tzinfo=timezone.utc)

FROZEN_INELIGIBILITY_EXCEPTIONS = frozenset(
    {
        "budget exhaustion did not become unavailable",
        "pacing fault exhausted its budget inside its scoring window",
        "telemetry corruption is a causal no-op",
        "delivery fault is a causal no-op",
        "performance fault is a causal no-op",
    }
)

Record = Mapping[str, object]
RecordFactory = Callable[[v11.AnchorProfile, v11.Allocation, datetime], Iterator[dict[str, object]]]
BudgetWindowFactory = Callable[
    [v11.AnchorProfile, v11.Allocation], tuple[Sequence[float], Sequence[float]]
]


def candidate_ordinal(campaign_id: str) -> int:
    return v13.candidate_ordinal(campaign_id)


def allocation_for_cell(campaign_id: str, cause: str, severity: float) -> v11.Allocation:
    return v13.allocation_for_cell(campaign_id, cause, severity)


def _baseline_budget_window(
    profile: v11.AnchorProfile, allocation: v11.Allocation
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Replay only the frozen baseline budget state needed by v10.1 eligibility."""
    remaining_budget = max(profile.initial_budget, 1.0)
    remaining: list[float] = []
    spend: list[float] = []
    stop = allocation.onset + v11.FAULT_INTERVALS
    for interval in range(stop):
        base = v11._baseline_state(profile, allocation, interval)
        state = v11._fault_state(base, allocation, False, remaining_budget)
        counts = v11._draw_counts(state, allocation, interval)
        interval_spend = v11._spend(state, counts)
        if interval >= allocation.onset:
            remaining.append(remaining_budget)
            spend.append(interval_spend)
        remaining_budget = max(0.0, remaining_budget - interval_spend)
    return tuple(remaining), tuple(spend)


def _telemetry_changes_visible_value(fault: Sequence[Record]) -> bool:
    return any(
        v11._record_integer(row, reported) != v11._record_integer(row, latent)
        for row in fault
        for reported, latent in (
            ("impressions", "I_true"),
            ("clicks", "Click_true"),
            ("conversions", "Conversion_true"),
        )
    ) or any(
        v11._record_number(row, "actual_spend") != v11._record_number(row, "Spend_true")
        for row in fault
    )


def candidate_passes_frozen_eligibility(
    profile: v11.AnchorProfile,
    campaign_id: str,
    cause: str,
    severity: float,
    *,
    record_factory: RecordFactory = v11.campaign_records,
    budget_window_factory: BudgetWindowFactory = _baseline_budget_window,
) -> bool:
    """Evaluate every frozen family predicate before allocation is final.

    Only the prefix through the 96-interval fault window is materialized.  The
    timestamp is fixed and is not part of any RNG key or causal equation.
    """
    if not v11_command._candidate_eligible(profile, cause, severity):
        return False
    allocation = allocation_for_cell(campaign_id, cause, severity)
    stop = allocation.onset + v11.FAULT_INTERVALS
    records = tuple(islice(record_factory(profile, allocation, ELIGIBILITY_EPOCH), stop))
    if len(records) != stop:
        raise ValueError("candidate trajectory ended before the frozen fault window")
    try:
        v11.validate_no_op(records, allocation)
    except ValueError as error:
        if str(error) in FROZEN_INELIGIBILITY_EXCEPTIONS:
            return False
        raise

    fault = records[allocation.onset : stop]
    if cause == "BUDGET_EXHAUSTION":
        remaining, spend = budget_window_factory(profile, allocation)
        if not deterministic.budget_exhaustion_eligible(remaining, spend, severity):
            return False
        if not all(v11._record_number(row, "baseline_expected_delivery") > 0.0 for row in fault):
            return False
    elif cause == "TELEMETRY_CORRUPTION":
        if not _telemetry_changes_visible_value(fault):
            return False
        if any(
            v11._record_integer(row, fault_name) != v11._record_integer(row, baseline_name)
            for row in fault
            for fault_name, baseline_name in (
                ("I_true", "baseline_I_true"),
                ("Click_true", "baseline_Click_true"),
                ("Conversion_true", "baseline_Conversion_true"),
            )
        ):
            raise ValueError("telemetry corruption changed a frozen latent count")
    return True


def allocate_frozen_profiles(
    profile_factory: Callable[[str], v11.AnchorProfile],
    *,
    accepted_count: int = v11.CAMPAIGNS,
    attempt_limit: int = 100_000,
    record_factory: RecordFactory = v11.campaign_records,
    budget_window_factory: BudgetWindowFactory = _baseline_budget_window,
) -> tuple[tuple[v11.Allocation, ...], Mapping[str, v11.AnchorProfile]]:
    """Run bounded first-eligible rejection sampling for all frozen causes."""
    profiles: dict[str, v11.AnchorProfile] = {}

    def eligible(campaign_id: str, cause: str, severity: float) -> bool:
        profile = profile_factory(campaign_id)
        profiles[campaign_id] = profile
        return candidate_passes_frozen_eligibility(
            profile,
            campaign_id,
            cause,
            severity,
            record_factory=record_factory,
            budget_window_factory=budget_window_factory,
        )

    accepted = deterministic.allocate_campaigns(
        eligible, accepted_count=accepted_count, attempt_limit=attempt_limit
    )
    allocations = tuple(
        v11.Allocation(
            campaign_id=campaign_id,
            cause=cause,
            severity=severity,
            onset=v11.onset_for_slot(slot),
            seed_namespace=f"ad-diag:e1-v2:v10:validation:{slot}",
        )
        for slot, (campaign_id, cause, severity) in enumerate(accepted)
    )
    return allocations, {item.campaign_id: profiles[item.campaign_id] for item in allocations}


_UNCACHED_HIDDEN_FIELDS = v11._detector_hidden_fields


@cache
def _cached_hidden_fields() -> tuple[str, ...]:
    """Cache immutable contract metadata; generated record values are unchanged."""
    return _UNCACHED_HIDDEN_FIELDS()


def enable_semantics_preserving_metadata_cache() -> None:
    """Avoid revalidating the immutable v10 manifest once per generated row."""
    current = v11._detector_hidden_fields
    if current not in {_UNCACHED_HIDDEN_FIELDS, _cached_hidden_fields}:
        raise RuntimeError("v11 hidden-field resolver has an unexpected identity")
    v11._detector_hidden_fields = _cached_hidden_fields


# V14 retains v12 physical-integrity and verification algorithms directly.
canonical_json = v12.canonical_json
verify_population = v12.verify_population
publish_v14_population = v12.publish_v12_population
Expectations = v12.Expectations
