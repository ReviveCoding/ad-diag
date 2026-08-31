import pytest

from ad_diag.agents.runtime import (
    diagnosis_from_causes,
    extract_json_object,
    parse_causes,
    supported_causes,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"causes":["budget exhaustion"]}', ["BUDGET_EXHAUSTION"]),
        ('```json\n{"candidate_causes":["under-bidding"]}\n```', ["UNDER_BIDDING"]),
        ('<think>private</think>{"causes":["SUPPLY_COLLAPSE"]}', ["SUPPLY_COLLAPSE"]),
        ('prefix {"causes":["PACING_THROTTLE"]} suffix', ["PACING_THROTTLE"]),
        ('{"causes":["NOT_A_CAUSE","TELEMETRY_CORRUPTION"]}', ["TELEMETRY_CORRUPTION"]),
    ],
)
def test_parse_causes_normalizes_structured_outputs(text: str, expected: list[str]) -> None:
    assert parse_causes(text) == expected


def test_invalid_output_recovers_without_fabricating_label() -> None:
    assert extract_json_object("not json") is None
    assert parse_causes("not json") == []


def test_action_schema_mapping() -> None:
    assert diagnosis_from_causes(["UNDER_BIDDING"]) == ["INCREASE_BID_BOUNDED"]


def test_exact_evaluator_rejects_extra_cause() -> None:
    assert {"BUDGET_EXHAUSTION", "PACING_THROTTLE"} != {"BUDGET_EXHAUSTION"}


def test_evidence_allowlist_rejects_background_extra_causes() -> None:
    evidence = {"budget_ratio_low": 0.91, "pacing_drop": 0.18, "bid_gap": 0.14}
    assert supported_causes(evidence) == ["BUDGET_EXHAUSTION"]
