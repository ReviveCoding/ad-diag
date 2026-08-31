from datetime import datetime, timedelta, timezone

import pytest

from ad_diag.governance import (
    FinalState,
    FinalTransaction,
    ResourceBudget,
    assert_campaign_disjoint,
    stable_review_allocation,
    temporal_filter,
    validate_feature_names,
)


def test_feature_leakage_rejected() -> None:
    validate_feature_names(["pacing_drop", "bid_gap"])
    with pytest.raises(ValueError):
        validate_feature_names(["fault_parameters"])


def test_campaign_overlap_rejected() -> None:
    rows = [{"split": "train", "campaign_id": "c1"}, {"split": "dev", "campaign_id": "c1"}]
    with pytest.raises(ValueError):
        assert_campaign_disjoint(rows)


def test_temporal_retrieval_filters_future() -> None:
    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    items = [
        {
            "resolution_time": (now - timedelta(days=1)).isoformat(),
            "valid_from": (now - timedelta(days=2)).isoformat(),
            "valid_to": None,
        },
        {
            "resolution_time": (now + timedelta(days=1)).isoformat(),
            "valid_from": (now - timedelta(days=2)).isoformat(),
            "valid_to": None,
        },
    ]
    assert len(temporal_filter(items, now)) == 1


def test_stable_review_capacity() -> None:
    selected = stable_review_allocation([0.1, 0.1, 0.9, 0.8, 0.7], ["b", "a", "c", "d", "e"], 0.4)
    assert selected == {0, 1}


def test_budget_is_global() -> None:
    budget = ResourceBudget(max_tool_calls=1, max_llm_calls=1, max_generated_tokens=10)
    budget.consume_tool()
    budget.consume_llm(10)
    with pytest.raises(RuntimeError):
        budget.consume_tool()


def test_final_transaction_cannot_restart() -> None:
    transaction = FinalTransaction()
    transaction.start()
    transaction.fail()
    assert transaction.state == FinalState.TERMINAL_FAILURE
    with pytest.raises(RuntimeError):
        transaction.restart()
