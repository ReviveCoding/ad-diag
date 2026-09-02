from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from jsonschema import ValidationError

from ad_diag import e1_v2_validation_science_v10 as science
from ad_diag.util import ROOT, load_json


def _manifest() -> dict[str, object]:
    return copy.deepcopy(dict(load_json(science.MANIFEST_PATH)))


def _transformations(manifest: dict[str, object]) -> dict[str, dict[str, object]]:
    rows = manifest["fault_transformations"]
    assert isinstance(rows, list)
    return {str(row["label"]): row for row in rows}


def test_production_science_manifest_and_runtime_bindings_validate() -> None:
    manifest = science.validate_manifest()
    assert manifest["protocol_identifier"] == "ad-diag-e1-v2-validation-science-v10"


def test_taxonomy_is_exact_bijective_and_has_no_policy_creative_fault() -> None:
    manifest = _manifest()
    taxonomy = manifest["canonical_taxonomy"]
    assert isinstance(taxonomy, list)
    assert tuple(row["label"] for row in taxonomy) == science.CANONICAL_LABELS
    assert tuple(row["causal_node"] for row in taxonomy) == science.CANONICAL_NODES
    assert tuple(row["family_index"] for row in taxonomy) == tuple(range(9))
    assert len({row["causal_node"] for row in taxonomy}) == 9
    assert all(
        "policy" not in str(row).lower() and "creative" not in str(row).lower() for row in taxonomy
    )
    assert taxonomy[0]["causal_node"] != taxonomy[1]["causal_node"]


def test_all_nine_transformations_are_upstream_and_explicit() -> None:
    rows = _transformations(_manifest())
    assert tuple(rows) == science.CANONICAL_LABELS
    assert all(row["direct_impression_multiplier"] is False for row in rows.values())
    assert "recompute W" in str(rows["UNDER_BIDDING"]["operation"])
    assert "recompute W" in str(rows["COMPETITION_SHOCK"]["operation"])
    assert "true impressions are unchanged" in str(rows["PERFORMANCE_REGIME_SHIFT"]["operation"])
    assert "no latent variable changes" in str(rows["TELEMETRY_CORRUPTION"]["operation"])


def test_budget_exhaustion_recurses_to_unavailable_without_direct_delivery_change() -> None:
    rb, available, spend = science.budget_state_semantics(100.0, [20.0] * 8, 0.5)
    assert rb[:4] == (50.0, 30.0, 10.0, 0.0)
    assert available[:4] == (1, 1, 1, 0)
    assert spend[:4] == (20.0, 20.0, 10.0, 0.0)
    assert available[-1] == 0 and spend[-1] == 0.0
    assert science.budget_state_semantics(100.0, [20.0] * 8, 0.5) == (rb, available, spend)


def test_pacing_throttle_has_no_onset_budget_shock_and_starts_available() -> None:
    rb, pacing = science.pacing_state_semantics(100.0, [0.8] * 4, [5.0] * 4, 0.5)
    assert rb == (100.0, 95.0, 90.0, 85.0)
    assert all(value > 0 for value in rb)
    assert pacing == (0.4, 0.4, 0.4, 0.4)
    assert science.pacing_state_semantics(100.0, [0.8] * 4, [5.0] * 4, 0.5) == (rb, pacing)


@pytest.mark.parametrize("severity", [0.0, 1.0, float("nan"), float("inf")])
def test_budget_and_pacing_helpers_reject_invalid_severity(severity: float) -> None:
    with pytest.raises(ValueError):
        science.budget_state_semantics(10.0, [1.0], severity)
    with pytest.raises(ValueError):
        science.pacing_state_semantics(10.0, [0.5], [1.0], severity)


def test_common_random_numbers_are_deterministic_and_monotone() -> None:
    uniforms = (0.05, 0.2, 0.4, 0.7, 0.95)
    assert science.count_draw_from_uniforms(5, 0.5, uniforms) == 3
    assert science.count_draw_from_uniforms(5, 0.5, uniforms) == 3
    assert science.count_draw_from_uniforms(5, 0.25, uniforms) <= science.count_draw_from_uniforms(
        5, 0.75, uniforms
    )


def test_duration_population_allocation_and_model_blindness_are_frozen() -> None:
    manifest = _manifest()
    assert manifest["duration_contract"] == {
        "interval_minutes": 15,
        "intervals": 96,
        "duration_minutes": 1440,
        "constant_severity": True,
        "ramp_up": False,
        "recovery_inside_window": False,
        "baseline_restored_after_window": True,
        "scoring_window_matches_fault_window": True,
        "budget_shock_once_at_onset": True,
        "pacing_reduction_entire_window": True,
    }
    assert manifest["population_specification"]["campaigns"] == 120
    assert manifest["population_specification"]["days"] == 28
    assert manifest["population_specification"]["total_rows"] == 322_560
    allocation = manifest["incident_allocation_contract"]
    assert sum(allocation["cause_counts"].values()) == 120
    assert max(allocation["cause_counts"].values()) - min(allocation["cause_counts"].values()) == 1
    assert allocation["severity_count_each"] == 6
    assert allocation["allocation_uses_detector_outputs"] is False
    assert "detector" not in allocation["source_selection"].lower()


def test_temporal_guard_returns_first_monday_after_seven_complete_days() -> None:
    maximum = datetime(2026, 2, 1, 23, 45, tzinfo=timezone.utc)
    start = science.first_validation_monday(maximum)
    assert start.weekday() == 0 and start.time().isoformat() == "00:00:00"
    assert start >= maximum + timedelta(days=7)
    assert start < maximum + timedelta(days=14)


def test_primary_and_descriptive_scopes_cannot_reselect() -> None:
    scope = _manifest()["evaluation_scope"]
    assert scope["confirmatory_primary"]["family"] == "D0"
    assert scope["confirmatory_primary"]["all_nine_causes_in_recall_denominator"] is True
    assert scope["descriptive_family_analysis"]["families"] == ["D0", "D1", "D2", "D3", "D4", "D5"]
    assert scope["descriptive_family_analysis"]["can_replace_primary"] is False
    assert scope["descriptive_family_analysis"]["can_change_pass_iterate"] is False


def test_block_hashes_bind_every_scientific_contract() -> None:
    manifest = _manifest()
    assert manifest["block_hashes"] == science.expected_block_hashes(manifest)
    changed = copy.deepcopy(manifest)
    changed["duration_contract"]["intervals"] = 95
    with pytest.raises(ValueError):
        science.validate_semantics(changed)


def test_schema_rejects_unknown_fields_and_taxonomy_mutation(tmp_path: Path) -> None:
    manifest = _manifest()
    manifest["causal_dag"]["variables"]["unexpected"] = "not allowed"
    path = tmp_path / "manifest.json"
    path.write_text(__import__("json").dumps(manifest), encoding="utf8")
    with pytest.raises(ValidationError):
        science.validate_manifest(path, science.SCHEMA_PATH, verify_runtime_bindings=False)


def test_validation_and_protected_paths_are_never_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    original = science.load_json
    forbidden = (
        ROOT / "data/prepared/e1_v2_validation",
        ROOT / "artifacts/experiments/E10",
        ROOT / "artifacts/experiments/E11",
    )
    seen: list[Path] = []

    def guarded(path: Path) -> object:
        candidate = Path(path)
        if any(candidate == root or root in candidate.parents for root in forbidden):
            raise AssertionError("protected path accessed")
        seen.append(candidate)
        return original(candidate)

    monkeypatch.setattr(science, "load_json", guarded)
    science.validate_manifest()
    assert seen
    assert all(not any(path == root or root in path.parents for root in forbidden) for path in seen)


def test_science_amendment_exposes_no_constructor_or_evaluator() -> None:
    assert not hasattr(science, "construct_validation")
    assert not hasattr(science, "evaluate_validation")
    access = _manifest()["access_attestations"]
    assert all(value is False for value in access.values())
