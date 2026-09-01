from __future__ import annotations

from collections.abc import Mapping

from ad_diag.e1_v2_candidate import select_candidate
from ad_diag.util import ROOT, atomic_json, load_json, sha

SOURCE = ROOT / "artifacts/cache/e1_v2/candidate_metrics.json"
OUTPUT = ROOT / "artifacts/manifests/e1_v2_family_calibration_audit.json"


def metric(row: Mapping[str, object], name: str) -> float | None:
    metrics = row["metrics"]
    if not isinstance(metrics, Mapping):
        raise TypeError("candidate metrics must be an object")
    value = metrics.get(name)
    return None if value is None else float(value)


def pareto(rows: list[Mapping[str, object]]) -> list[str]:
    def vector(row: Mapping[str, object]) -> tuple[float, float, float, float]:
        recall = metric(row, "event_recall") or 0.0
        false_alarms = metric(row, "false_alarms_per_campaign_day")
        delay = metric(row, "median_detection_delay_intervals")
        latency = metric(row, "p95_detector_latency_ms")
        return (
            -recall,
            float("inf") if false_alarms is None else false_alarms,
            float("inf") if delay is None else delay,
            float("inf") if latency is None else latency,
        )

    frontier: list[str] = []
    for candidate in rows:
        candidate_vector = vector(candidate)
        dominated = any(
            all(left <= right for left, right in zip(vector(other), candidate_vector, strict=True))
            and any(
                left < right for left, right in zip(vector(other), candidate_vector, strict=True)
            )
            for other in rows
            if other is not candidate
        )
        if not dominated:
            frontier.append(str(candidate["identity"]))
    return sorted(frontier)


def build() -> dict[str, object]:
    payload = load_json(SOURCE)
    if not isinstance(payload, Mapping) or payload.get("status") != "COMPLETE":
        raise ValueError("historical candidate metrics are not COMPLETE")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        raise TypeError("historical candidates must be an array")
    families: dict[str, object] = {}
    for family in ("D0", "D1", "D2", "D3", "D4", "D5"):
        rows = [
            row for row in candidates if isinstance(row, Mapping) and row.get("detector") == family
        ]
        eligible = []
        for row in rows:
            recall = metric(row, "event_recall")
            false_alarms = metric(row, "false_alarms_per_campaign_day")
            delay = metric(row, "median_detection_delay_intervals")
            if (
                recall is not None
                and recall >= 0.9
                and false_alarms is not None
                and false_alarms <= 0.25
                and delay is not None
                and delay <= 96
            ):
                eligible.append(row)
        champion = select_candidate(rows, {})
        delays = [metric(row, "median_detection_delay_intervals") for row in rows]
        means = [metric(row, "mean_detection_delay_intervals") for row in rows]
        families[family] = {
            "candidate_count": len(rows),
            "unique_candidate_count": len({str(row["identity"]) for row in rows}),
            "complete_count": len(rows),
            "incomplete_count": 0,
            "eligible_count": len(eligible),
            "gate_failure_counts": {
                "event_recall": sum((metric(row, "event_recall") or 0.0) < 0.9 for row in rows),
                "false_alarms": sum(
                    (metric(row, "false_alarms_per_campaign_day") or 0.0) > 0.25 for row in rows
                ),
                "median_delay": sum(value is None or value > 96 for value in delays),
            },
            "extrema": {
                "best_recall": max(metric(row, "event_recall") or 0.0 for row in rows),
                "lowest_false_alarms_per_campaign_day": min(
                    metric(row, "false_alarms_per_campaign_day") or 0.0 for row in rows
                ),
                "lowest_median_delay": min(value for value in delays if value is not None),
                "lowest_mean_delay": min(value for value in means if value is not None),
                "p95_latency_range_ms": [
                    min(metric(row, "p95_detector_latency_ms") or 0.0 for row in rows),
                    max(metric(row, "p95_detector_latency_ms") or 0.0 for row in rows),
                ],
            },
            "pareto_front_candidate_identities": pareto(rows),
            "historical_within_family_selection": champion,
            "contract_validity": "VALID" if family in {"D0", "D1"} else "INVALIDATED",
            "not_selected_globally_reason": "D0 was the deterministic global selection"
            if family == "D0"
            else "failed global selection ordering; affected family evidence is also invalidated by the implementation audit",
        }
    return {
        "kind": "e1_v2_family_calibration_audit",
        "status": "COMPLETE_WITH_INVALIDATED_FAMILIES",
        "source": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": sha(SOURCE),
        "candidate_count": len(candidates),
        "families": families,
        "acceptance_gates": {
            "event_recall_min": 0.9,
            "false_alarms_per_campaign_day_max": 0.25,
            "median_detection_delay_intervals_max": 96,
        },
        "global_selection_replayed": "9ddd9d03b35d18eae36db79e48cb1a0ea02ea19df37a98c8fe1aada13466136a",
        "not_measured": [
            "compute_time",
            "peak_memory",
            "fault-family slices",
            "fault-severity slices",
            "campaign-archetype slices",
            "catastrophic-delay slices",
            "seed stability",
            "rank stability under case resampling",
        ],
        "not_measured_reason": "The immutable v2 aggregate artifact omitted per-case, resource, and seed-level records; fabricating these values or rerunning after the defect finding is prohibited.",
        "calibration_is_not_generalization_evidence": True,
        "dev_accessed": False,
        "validation_accessed": False,
        "E10_accessed": False,
        "E11_accessed": False,
    }


if __name__ == "__main__":
    atomic_json(OUTPUT, build())
