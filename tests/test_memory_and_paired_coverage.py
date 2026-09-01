from __future__ import annotations

from ad_diag.contract_coverage import _simulate_memory_policy


def test_multi_signature_memory_metrics_and_freeze_inputs() -> None:
    result = _simulate_memory_policy(5, 0.8, 0.6)
    assert len(result["signatures"]) == 4
    metrics = result["metrics"]
    assert metrics["peak_memory_size"] <= 4
    assert metrics["mean_time_to_retire_events"] >= 0
    assert metrics["governed_stale_signature_error"] < metrics["append_only_stale_signature_error"]
    assert all(
        set(signature)
        >= {
            "signature_id",
            "fault_family",
            "symptom_pattern",
            "required_evidence",
            "valid_from",
            "valid_to",
            "support_count",
            "validation_precision",
            "rolling_precision",
            "last_validated",
            "status",
        }
        for signature in result["signatures"].values()
    )
