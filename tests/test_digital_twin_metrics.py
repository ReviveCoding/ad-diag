from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ad_diag import digital_twin
from ad_diag.digital_twin import TWIN_COLUMNS, TWIN_ROWS, autocorrelation, cap_campaign_spend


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


def test_campaign_spend_cap_preserves_budget_conservation() -> None:
    desired = np.asarray([8.0, 7.0, 1.0, 2.0])
    campaign = np.asarray([0, 0, 1, 1])
    actual, spent = cap_campaign_spend(desired, campaign, np.asarray([10.0, 5.0]))
    assert np.allclose(spent, [10.0, 3.0])
    assert np.allclose(actual[:2], [8.0 * 2 / 3, 7.0 * 2 / 3])
    assert np.all(actual >= 0)


def test_calibration_candidates_are_hashed_out_of_compact_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidate_path = tmp_path / "calibration.json"
    monkeypatch.setattr(digital_twin, "ROOT", tmp_path)
    monkeypatch.setattr(digital_twin, "E1_CALIBRATION_PATH", candidate_path)
    metrics = {
        "event_recall": 0.9,
        "false_alarms_per_campaign_day": 0.2,
        "median_detection_delay_intervals": 10.0,
    }
    candidate = {"ratio": 0.7, "metrics": metrics}
    summaries = digital_twin.persist_e1_calibration_evidence(
        "twin-hash", 50, candidate, [candidate], candidate, [candidate]
    )
    payload = json.loads(candidate_path.read_text(encoding="utf-8"))
    assert payload["status"] == "COMPLETE"
    assert summaries["d0"]["candidate_count"] == 1
    assert summaries["d0"]["eligible_count"] == 1
    assert "candidates" not in summaries["d0"]


def test_e1_fallback_maximizes_recall_inside_fixed_false_alarm_gate() -> None:
    def row(recall: float, false_alarms: float, delay: float) -> dict[str, float]:
        return {
            "event_recall": recall,
            "false_alarms_per_campaign_day": false_alarms,
            "median_detection_delay_intervals": delay,
            "mean_detection_delay_intervals": delay,
            "p95_detector_latency_ms": 1.0,
        }

    selected, eligible, fallback = digital_twin.select_e1_candidate(
        {
            "high_recall_safe": row(0.86, 0.18, 42.0),
            "inert_low_alarm": row(0.02, 0.01, 7.0),
            "high_recall_unsafe": row(0.89, 0.30, 10.0),
        }
    )
    assert eligible == []
    assert selected == "high_recall_safe"
    assert fallback is not None
