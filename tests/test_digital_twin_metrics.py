from __future__ import annotations

import numpy as np

from ad_diag.digital_twin import TWIN_COLUMNS, TWIN_ROWS, autocorrelation


def test_full_twin_contract_shape_and_required_columns() -> None:
    assert TWIN_ROWS == 1_344_000
    assert len(TWIN_COLUMNS) == len(set(TWIN_COLUMNS))
    for required in (
        "available_supply",
        "eligible_requests",
        "submitted_bids",
        "wins",
        "impressions",
        "target_spend",
        "remaining_budget",
        "clicks",
        "conversions",
    ):
        assert required in TWIN_COLUMNS


def test_autocorrelation_reports_declared_lags() -> None:
    values = np.tile(np.arange(24, dtype=float), 30)
    result = autocorrelation(values, (1, 24, 10_000))
    assert set(result) == {"1", "24", "10000"}
    assert result["24"] > result["1"]
    assert result["10000"] == 0
