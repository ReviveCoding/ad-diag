from __future__ import annotations

import pandas as pd

from ad_diag.criteo_profile import EXPECTED_COLUMNS
from ad_diag.criteo_reconcile import reconcile_chunks


def _frame(rows: list[dict[str, int | float]]) -> pd.DataFrame:
    defaults: dict[str, int | float] = {name: 0 for name in EXPECTED_COLUMNS}
    return pd.DataFrame([{**defaults, **row} for row in rows], columns=EXPECTED_COLUMNS)


def test_conversion_identities_are_distinct_from_impression_flags() -> None:
    first = _frame(
        [
            {"uid": 10, "conversion": 1, "conversion_id": 100, "attribution": 1},
            {"uid": 10, "conversion": 1, "conversion_id": 100, "attribution": 0},
            {"uid": 10, "conversion": 0, "conversion_id": -1, "attribution": 0},
        ]
    )
    second = _frame(
        [
            {"uid": 11, "conversion": 1, "conversion_id": 100, "attribution": 1},
            {"uid": 11, "conversion": 1, "conversion_id": 101, "attribution": 1},
            {"uid": 12, "conversion": 0, "conversion_id": -1, "attribution": 1},
        ]
    )

    counts = reconcile_chunks([first, second])

    assert counts == {
        "rows": 6,
        "rows_with_conversion_eq_1": 4,
        "distinct_nonnegative_conversion_id": 2,
        "distinct_uid_conversion_id": 3,
        "rows_with_attribution_eq_1": 4,
        "distinct_attributed_conversions": 3,
        "distinct_attributed_conversion_id": 2,
    }


def test_conversion_identity_accepts_zero_and_rejects_negative_ids() -> None:
    frame = _frame(
        [
            {"uid": 1, "conversion_id": 0, "attribution": 1},
            {"uid": 2, "conversion_id": -1, "attribution": 1},
        ]
    )
    counts = reconcile_chunks([frame])
    assert counts["distinct_nonnegative_conversion_id"] == 1
    assert counts["distinct_uid_conversion_id"] == 1
    assert counts["distinct_attributed_conversions"] == 1
