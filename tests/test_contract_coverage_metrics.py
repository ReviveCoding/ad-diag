from __future__ import annotations

import numpy as np
import pandas as pd

from ad_diag.contract_coverage import (
    _campaign_anchor_projection,
    _complete_metrics,
    _paired_bootstrap,
    _tune_thresholds,
    expected_calibration_error,
)


def test_campaign_anchor_projection_reconstructs_budget_and_consumption() -> None:
    frame = pd.DataFrame(
        {
            "campaign_id": ["a", "a", "b", "b"],
            "anchor_criteo_campaign": ["ca", "ca", "cb", "cb"],
            "anchor_bat_campaign": ["ba", "ba", "bb", "bb"],
            "available_supply": [4, 6, 3, 7],
            "actual_spend": [2.0, 8.0, 1.0, 4.0],
            "remaining_budget": [8.0, 0.0, 9.0, 5.0],
            "market_price": [2.0, 4.0, 5.0, 7.0],
        }
    )
    projected = _campaign_anchor_projection(frame)
    assert projected.loc["a", "initial_budget"] == 10.0
    assert projected.loc["a", "budget_consumption_ratio"] == 1.0
    assert projected.loc["b", "initial_budget"] == 10.0
    assert projected.loc["b", "budget_consumption_ratio"] == 0.5
    assert projected.loc["a", "volume"] == 10


from ad_diag.simulator.core import CAUSES


def test_ece_and_calibration_curve_are_weighted_and_bounded() -> None:
    truth = np.asarray([0, 0, 1, 1])
    probability = np.asarray([0.1, 0.2, 0.8, 0.9])
    ece, curve = expected_calibration_error(truth, probability, bins=2)
    assert 0 <= ece <= 1
    assert sum(int(row["count"]) for row in curve) == 4


def test_complete_multilabel_metrics_include_contract_fields() -> None:
    truth = np.eye(len(CAUSES), dtype=int)
    probability = np.full_like(truth, 0.1, dtype=float)
    np.fill_diagonal(probability, 0.9)
    metrics = _complete_metrics(truth, probability)
    for name in (
        "top1_single_accuracy",
        "top3_recall",
        "micro_f1",
        "macro_f1",
        "jaccard_samples",
        "log_loss",
        "brier",
        "ece",
        "per_fault_recall",
        "calibration_curves",
    ):
        assert name in metrics


def test_threshold_tuning_and_paired_bootstrap_are_deterministic() -> None:
    truth = np.asarray([[1, 0], [1, 0], [0, 1], [0, 1]])
    probability = np.asarray([[0.9, 0.1], [0.7, 0.2], [0.3, 0.8], [0.2, 0.7]])
    first = _tune_thresholds(truth, probability)
    second = _tune_thresholds(truth, probability)
    assert np.array_equal(first, second)
    interval = _paired_bootstrap(np.asarray([0.1, 0.2, -0.1, 0.0]), iterations=100)
    assert interval == _paired_bootstrap(np.asarray([0.1, 0.2, -0.1, 0.0]), iterations=100)
