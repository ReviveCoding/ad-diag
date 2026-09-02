from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from jsonschema import ValidationError

from ad_diag import e1_v2_validation_determinism_v10_1 as determinism
from ad_diag import e1_v2_validation_science_v10 as science
from ad_diag.util import ROOT, load_json


def _manifest() -> dict[str, object]:
    return copy.deepcopy(dict(load_json(determinism.MANIFEST_PATH)))


def test_manifest_schema_parent_bindings_and_block_hashes_validate() -> None:
    manifest = determinism.validate_manifest()
    assert manifest["protocol_identifier"] == determinism.PROTOCOL_IDENTIFIER
    assert manifest["block_hashes"] == determinism.expected_block_hashes(manifest)
    assert manifest["parent_v10"]["freeze_commit"] == "2b711b90a06528798dc03762074ed73c3411ae30"


def test_every_latent_has_exactly_one_binding_and_no_source_trajectory_is_copied() -> None:
    manifest = _manifest()
    baseline = manifest["baseline_binding_contract"]
    variables = tuple(row["variable"] for row in baseline["bindings"])
    assert variables == determinism.LATENT_VARIABLES
    assert len(variables) == len(set(variables)) == 17
    tracked = manifest["tracked_baseline"]
    assert "never copy" in tracked["fresh_generation_rule"]
    assert tracked["train_calibration_read_scope"] == [
        "hash_verification",
        "maximum_timestamp_verification",
        "campaign_disjointness_verification",
    ]


def test_sequential_thinning_is_deterministic_integer_and_monotone() -> None:
    arguments = {
        "master_seed": 17,
        "campaign_id": "E1V2V10_1_000001",
        "interval_index": 3,
        "supply_expected": 100.0,
        "targeting_probability": 0.9,
        "deal_probability": 0.8,
        "remaining_budget": 50.0,
        "pacing_probability": 0.7,
        "win_probability": 0.6,
        "render_probability": 0.95,
        "ctr": 0.1,
        "cvr": 0.2,
    }
    first = determinism.sequential_thinning(**arguments)
    second = determinism.sequential_thinning(**arguments)
    assert first == second
    values = tuple(first.__dict__.values())
    assert all(isinstance(value, int) and value >= 0 for value in values)
    assert first.supply >= first.targeted >= first.deal >= first.budget_available
    assert first.budget_available >= first.paced >= first.won >= first.impressions
    assert first.impressions >= first.clicks >= first.conversions


def test_philox_key_matches_contract_is_stream_separated_and_common() -> None:
    material = f"{determinism.PROTOCOL_IDENTIFIER}|7|E1V2V10_1_000003|11|supply".encode()
    expected = int.from_bytes(hashlib.sha256(material).digest()[:16], "big")
    assert determinism.philox_key(7, "E1V2V10_1_000003", 11, "supply") == expected
    keys = {
        determinism.philox_key(7, "E1V2V10_1_000003", 11, stream)
        for stream in determinism.STREAM_NAMES
    }
    assert len(keys) == len(determinism.STREAM_NAMES)
    baseline = determinism.philox_generator(7, "E1V2V10_1_000003", 11, "render").random(8)
    fault = determinism.philox_generator(7, "E1V2V10_1_000003", 11, "render").random(8)
    assert baseline.tobytes() == fault.tobytes()


def test_rng_and_allocation_are_independent_of_iteration_order() -> None:
    identifiers = [determinism.campaign_identifier(index) for index in range(5)]
    ascending = {
        value: determinism.philox_generator(4, value, 2, "allocation").random()
        for value in identifiers
    }
    descending = {
        value: determinism.philox_generator(4, value, 2, "allocation").random()
        for value in reversed(identifiers)
    }
    assert ascending == descending
    accepted = determinism.allocate_campaigns(lambda campaign, cause, severity: True)
    assert tuple(row[0] for row in accepted) == tuple(identifiers[:0]) + tuple(
        determinism.campaign_identifier(index) for index in range(120)
    )


def test_cartesian_cell_order_and_rejection_allocation_are_exact() -> None:
    cells = determinism.ordered_cells()
    assert len(cells) == len(set(cells)) == 180
    causes = Counter(cause for cause, _ in cells[:120])
    severities = Counter(severity for _, severity in cells[:120])
    assert tuple(causes[label] for label in science.CANONICAL_LABELS) == (
        14,
        14,
        14,
        13,
        13,
        13,
        13,
        13,
        13,
    )
    assert set(severities.values()) == {6}
    accepted = determinism.allocate_campaigns(
        lambda campaign, cause, severity: int(campaign.rsplit("_", 1)[1]) % 2 == 1,
        accepted_count=3,
    )
    assert [row[0] for row in accepted] == [
        "E1V2V10_1_000001",
        "E1V2V10_1_000003",
        "E1V2V10_1_000005",
    ]
    with pytest.raises(RuntimeError):
        determinism.allocate_campaigns(
            lambda campaign, cause, severity: False, accepted_count=1, attempt_limit=2
        )


def test_budget_timing_spend_and_eligibility_are_exact() -> None:
    assert (
        determinism.spend_true(
            remaining_budget=4.0,
            initial_budget=960.0,
            duration_days=10.0,
            expected_wins=5.0,
            won_count=10,
        )
        == 2.0
    )
    remaining = tuple(100.0 - index for index in range(96))
    assert determinism.budget_exhaustion_eligible(remaining, (1.0,) * 96, 0.5)
    assert not determinism.budget_exhaustion_eligible(remaining, (0.0,) * 96, 0.5)
    assert _manifest()["budget_semantics_contract"]["remaining_budget_timing"].startswith(
        "RB_ct is interval-start"
    )


def test_no_op_rules_are_cause_specific_and_not_realized_impression_only() -> None:
    contract = _manifest()["no_op_contract"]
    assert contract["realized_impression_equality_rejects"] is False
    assert set(contract["expected_delivery_causes"]) == {
        "SUPPLY_COLLAPSE",
        "PACING_THROTTLE",
        "UNDER_BIDDING",
        "COMPETITION_SHOCK",
        "DEAL_ELIGIBILITY_FAILURE",
        "TARGETING_RESTRICTION",
    }
    assert "realized I_true trajectories are unchanged" in contract["performance_rule"]
    assert "latent" in contract["telemetry_rule"]


def test_event_recall_gate_is_micro_and_macro_remains_reported() -> None:
    contract = _manifest()["gate_mapping_contract"]
    detected = [True] * 108 + [False] * 12
    assert determinism.micro_incident_recall(detected) == 0.9
    assert contract["event_recall_gate_metric"] == "micro_incident_recall"
    assert contract["denominator"] == 120
    assert contract["macro_nine_cause_recall_reported"] is True
    assert contract["macro_recall_is_gate"] is False


def test_bootstrap_indices_and_percentiles_are_bitwise_reproducible() -> None:
    first = determinism.bootstrap_indices(19)
    second = determinism.bootstrap_indices(19)
    assert first.dtype == np.int64 and first.shape == (120,)
    assert first.tobytes() == second.tobytes()
    assert int(first.min()) >= 0 and int(first.max()) < 120
    values = [float(index) for index in range(100)]
    expected = np.quantile(np.asarray(values), (0.025, 0.975), method="linear")
    assert determinism.percentile_interval(values) == (float(expected[0]), float(expected[1]))


def test_schema_rejects_unknown_fields_and_hash_mutation(tmp_path: Path) -> None:
    manifest = _manifest()
    manifest["unexpected"] = True
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf8")
    with pytest.raises(ValidationError):
        determinism.validate_manifest(path, determinism.SCHEMA_PATH, verify_runtime_bindings=False)
    changed = _manifest()
    changed["bootstrap_contract"]["replicates"] = 1999
    with pytest.raises(ValueError):
        determinism.validate_semantics(changed)


def test_validation_and_protected_paths_are_never_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    original = determinism.load_json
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

    monkeypatch.setattr(determinism, "load_json", guarded)
    determinism.validate_manifest()
    assert seen


def test_clarification_exposes_no_constructor_evaluator_or_v11() -> None:
    assert not hasattr(determinism, "construct_validation")
    assert not hasattr(determinism, "evaluate_validation")
    access = _manifest()["access_attestations"]
    assert access == {
        "validation_generated": False,
        "validation_accessed": False,
        "one_shot_evaluation_started": False,
        "v11_implemented": False,
        "E10_accessed": False,
        "E11_accessed": False,
    }
