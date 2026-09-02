"""V13 allocation control-flow correction for E1-v2 validation construction.

V10.1 requires allocation-time rejection sampling.  V11/v12 checked the
PACING_THROTTLE budget invariant only after an allocation had become final.
This module moves that already-frozen check into the deterministic allocator;
it does not change simulation, severity, onset, RNG, record, or publication
semantics.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime, timezone

from ad_diag import e1_v2_validation_determinism_v10_1 as deterministic
from ad_diag import e1_v2_validation_v11 as v11_command
from ad_diag import e1_v2_validation_v11_runtime as v11
from ad_diag import e1_v2_validation_v12_runtime as v12

V13_PROTOCOL = "ad-diag-e1-v2-validation-execution-v13"
FAILED_V12_EXCEPTION = "pacing fault exhausted its budget inside its scoring window"
PACING_NO_OP_EXCEPTION = "delivery fault is a causal no-op"
ELIGIBILITY_EPOCH = datetime(2000, 1, 3, tzinfo=timezone.utc)


def candidate_ordinal(campaign_id: str) -> int:
    """Parse only the frozen validation-only campaign namespace."""
    prefix = "E1V2V10_1_"
    if not campaign_id.startswith(prefix):
        raise ValueError("candidate is outside the frozen validation namespace")
    suffix = campaign_id[len(prefix) :]
    if len(suffix) != 6 or not suffix.isascii() or not suffix.isdecimal():
        raise ValueError("candidate ordinal is not canonical")
    ordinal = int(suffix)
    if deterministic.campaign_identifier(ordinal) != campaign_id:
        raise ValueError("candidate identity is not canonical")
    return ordinal


def allocation_for_cell(campaign_id: str, cause: str, severity: float) -> v11.Allocation:
    """Bind a candidate to the unique frozen accepted-cell slot."""
    cells = deterministic.ordered_cells()[: v11.CAMPAIGNS]
    try:
        slot = cells.index((cause, severity))
    except ValueError as error:
        raise ValueError("cause/severity is not a frozen accepted allocation cell") from error
    candidate_ordinal(campaign_id)
    return v11.Allocation(
        campaign_id=campaign_id,
        cause=cause,
        severity=severity,
        onset=v11.onset_for_slot(slot),
        seed_namespace=f"ad-diag:e1-v2:v10:validation:{slot}",
    )


def candidate_passes_frozen_eligibility(
    profile: v11.AnchorProfile,
    campaign_id: str,
    cause: str,
    severity: float,
) -> bool:
    """Apply unchanged v11 eligibility, plus the omitted pacing precheck.

    The generated rows are an ephemeral model-blind causal simulation used
    only to decide the frozen allocation predicate.  No detector or metric is
    called.  The fixed timestamp origin cannot affect any causal draw.
    """
    if not v11_command._candidate_eligible(profile, cause, severity):
        return False
    if cause != "PACING_THROTTLE":
        return True
    allocation = allocation_for_cell(campaign_id, cause, severity)
    records = tuple(v11.campaign_records(profile, allocation, ELIGIBILITY_EPOCH))
    try:
        v11.validate_no_op(records, allocation)
    except ValueError as error:
        if str(error) in {FAILED_V12_EXCEPTION, PACING_NO_OP_EXCEPTION}:
            return False
        raise
    return True


def allocate_frozen_profiles(
    profile_factory: Callable[[str], v11.AnchorProfile],
    *,
    accepted_count: int = v11.CAMPAIGNS,
    attempt_limit: int = 100_000,
) -> tuple[tuple[v11.Allocation, ...], Mapping[str, v11.AnchorProfile]]:
    """Run the frozen ordinal rejection sampler and retain accepted profiles."""
    profiles: dict[str, v11.AnchorProfile] = {}

    def eligible(campaign_id: str, cause: str, severity: float) -> bool:
        profile = profile_factory(campaign_id)
        profiles[campaign_id] = profile
        return candidate_passes_frozen_eligibility(profile, campaign_id, cause, severity)

    accepted = deterministic.allocate_campaigns(
        eligible,
        accepted_count=accepted_count,
        attempt_limit=attempt_limit,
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


# V13 deliberately retains the frozen v12 integrity and read-only verification
# algorithms byte-for-byte by direct binding rather than reimplementation.
canonical_json = v12.canonical_json
verify_population = v12.verify_population
publish_v13_population = v12.publish_v12_population
Expectations = v12.Expectations
