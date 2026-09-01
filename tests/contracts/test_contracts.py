import pytest
from pydantic import ValidationError

from ad_diag.schemas.core import *
from ad_diag.simulator.core import generate_incidents, replay


def test_campaign_disjoint():
    x = generate_incidents("smoke", 400)
    groups = {}
    for i in x:
        groups.setdefault(i["split"], set()).add(i["campaign_id"])
    seen = set()
    for s in groups.values():
        assert not seen.intersection(s)
        seen |= s


def test_selective_generation_materializes_only_requested_nonfinal_roles():
    rows = generate_incidents("smoke", roles=("train", "dev", "calibration", "policy"))
    assert len(rows) == 300
    assert {row["split"] for row in rows} == {"train", "dev", "calibration", "policy"}


def test_crn_replay_identical():
    i = generate_incidents("smoke", 400)[0]
    assert replay(i, ["NO_ACTION"], "x") == replay(i, ["NO_ACTION"], "x")


def test_typed_actions_and_caps():
    d = Diagnosis(
        incident_id="x",
        causes=[AtomicCause.BUDGET_EXHAUSTION],
        cause_probabilities={},
        decision=Decision.DIAGNOSE,
        actions=[RemediationAction.ESCALATE_BUDGET],
        confidence=0.9,
        latency_ms=1,
        model_or_policy_id="x",
    )
    assert d.actions[0] == RemediationAction.ESCALATE_BUDGET
    with pytest.raises(ValidationError):
        Diagnosis(
            incident_id="x",
            causes=[AtomicCause.BUDGET_EXHAUSTION] * 3,
            cause_probabilities={},
            decision=Decision.DIAGNOSE,
            actions=[],
            confidence=0.9,
            latency_ms=1,
            model_or_policy_id="x",
        )
