from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import pytest

from ad_diag import e1_v2_candidate_v3 as v3
from ad_diag import e1_v2_candidate_v5 as v5
from ad_diag.e1_v2 import canonical_hash
from ad_diag.util import load_json, sha


def test_ordered_quantiles_remain_numerically_identical() -> None:
    values = v5.rearrange_quantiles([-0.0, -2.0], [0.0, 1.0], [3.0, 4.0])
    assert [value.hex() for value in values.adjusted_q10] == [(-0.0).hex(), (-2.0).hex()]
    assert [value.hex() for value in values.adjusted_q50] == [(0.0).hex(), (1.0).hex()]
    assert values.adjusted_q90 == [3.0, 4.0]


@pytest.mark.parametrize(
    ("raw", "flags"),
    [
        ((2.0, 1.0, 3.0), (True, False, False)),
        ((1.0, 3.0, 2.0), (False, True, False)),
        ((3.0, 2.0, 1.0), (True, True, True)),
    ],
)
def test_each_crossing_type_is_sorted(
    raw: tuple[float, float, float], flags: tuple[bool, bool, bool]
) -> None:
    values = v5.rearrange_quantiles([raw[0]], [raw[1]], [raw[2]])
    assert (values.adjusted_q10, values.adjusted_q50, values.adjusted_q90) == (
        [min(raw)],
        [sorted(raw)[1]],
        [max(raw)],
    )
    assert (values.q10_gt_q50[0], values.q50_gt_q90[0], values.q10_gt_q90[0]) == flags


def test_all_six_permutations_have_one_sorted_result() -> None:
    results = {
        (
            tuple(values.adjusted_q10),
            tuple(values.adjusted_q50),
            tuple(values.adjusted_q90),
        )
        for raw in itertools.permutations((1.0, 2.0, 3.0))
        for values in [v5.rearrange_quantiles([raw[0]], [raw[1]], [raw[2]])]
    }
    assert results == {((1.0,), (2.0,), (3.0,))}


def test_equal_negative_and_zero_quantiles_are_deterministic() -> None:
    first = v5.rearrange_quantiles([-2.0, 0.0], [-2.0, -0.0], [-2.0, 0.0])
    second = v5.rearrange_quantiles([-2.0, 0.0], [-2.0, -0.0], [-2.0, 0.0])
    assert first == second
    assert first.adjusted_q10 == [-2.0, 0.0]
    assert not any(first.q10_gt_q50 + first.q50_gt_q90 + first.q10_gt_q90)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_nonfinite_predictions_are_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        v5.rearrange_quantiles([bad], [1.0], [2.0])


def test_lengths_and_non_numeric_predictions_are_rejected() -> None:
    with pytest.raises(ValueError, match="identical lengths"):
        v5.rearrange_quantiles([1.0], [], [2.0])
    with pytest.raises(TypeError, match="numeric"):
        v5.rearrange_quantiles(["1"], [1.0], [2.0])


def test_multiset_preservation_and_monotonicity() -> None:
    values = v5.rearrange_quantiles([3.0, -1.0], [1.0, 4.0], [2.0, 0.0])
    for index in range(2):
        raw = [values.raw_q10[index], values.raw_q50[index], values.raw_q90[index]]
        adjusted = [
            values.adjusted_q10[index],
            values.adjusted_q50[index],
            values.adjusted_q90[index],
        ]
        assert sorted(raw) == adjusted
        assert adjusted[0] <= adjusted[1] <= adjusted[2]


def test_crossing_counts_rates_and_magnitudes_are_exact() -> None:
    values = v5.rearrange_quantiles([3.0, 1.0], [2.0, 3.0], [1.0, 2.0])
    result = v5.crossing_diagnostics(values)
    assert result["total_prediction_count"] == 2
    assert result["any_crossing_count"] == 2
    assert result["any_crossing_rate"] == 1.0
    assert result["raw_q10_gt_raw_q50_count"] == 1
    assert result["raw_q50_gt_raw_q90_count"] == 2
    assert result["raw_q10_gt_raw_q90_count"] == 1
    assert result["max_q10_q50_violation"] == 1.0
    assert result["max_q50_q90_violation"] == 1.0
    assert result["max_q10_q90_violation"] == 2.0
    assert result["mean_positive_violation"] == pytest.approx(1.25)
    assert result["adjusted_value_postcondition_pass"] is True


def test_raw_adjusted_hashes_and_evidence_are_deterministic() -> None:
    values = v5.rearrange_quantiles([3.0], [1.0], [2.0])
    again = v5.rearrange_quantiles([3.0], [1.0], [2.0])
    assert values.raw_sha256 == again.raw_sha256
    assert values.adjusted_sha256 == again.adjusted_sha256
    evidence = v5.prediction_evidence_record("a" * 64, "campaign", values)
    assert set(evidence) == set(v5.PREDICTION_EVIDENCE_SCHEMA["required"])
    assert evidence["rearrangement_applied"] is True


@pytest.mark.parametrize("detector", ["D2", "D3", "D4"])
def test_d2_d4_require_rearranged_quantiles_before_evaluation(
    monkeypatch: pytest.MonkeyPatch, detector: str
) -> None:
    case = v3.CalibrationCase("c", [1.0], [1.0], 0, 0.5, "a", [3.0], [2.0], [1.0])
    spec = v3.CandidateSpec("x", detector, {"consecutive": 1}, "m")
    with pytest.raises(ValueError, match="before rearrangement"):
        v5.evaluate_adjusted_candidate(spec, [case])
    adjusted = v5.rearrange_quantiles([3.0], [2.0], [1.0])
    corrected = v3.CalibrationCase(
        "c",
        [1.0],
        [1.0],
        0,
        0.5,
        "a",
        adjusted.adjusted_q10,
        adjusted.adjusted_q50,
        adjusted.adjusted_q90,
    )
    monkeypatch.setattr(
        v3, "evaluate_candidate", lambda actual_spec, cases: {"detector": actual_spec.detector}
    )
    assert v5.evaluate_adjusted_candidate(spec, [corrected]) == {"detector": detector}


@pytest.mark.parametrize("detector", ["D0", "D1", "D5"])
def test_non_quantile_families_are_delegated_unchanged(
    monkeypatch: pytest.MonkeyPatch, detector: str
) -> None:
    cases: list[v3.CalibrationCase] = []
    spec = v3.CandidateSpec("x", detector, {}, None)
    monkeypatch.setattr(
        v3,
        "evaluate_candidate",
        lambda actual_spec, actual_cases: {"same_cases": actual_cases is cases},
    )
    assert v5.evaluate_adjusted_candidate(spec, cases) == {"same_cases": True}


def _candidate_rows() -> tuple[list[dict[str, object]], dict[str, object]]:
    protocol = dict(load_json(v5.PROTOCOL_PATH))
    program = v5.frozen_program(protocol)
    rows: list[dict[str, object]] = []
    configurations = {
        str(row["identity"]): row
        for row in v3.model_configurations({"corrected_candidate_program": program})
    }
    for spec in v3.enumerate_candidate_specs({"corrected_candidate_program": program}):
        row: dict[str, object] = {
            "identity": spec.identity,
            "detector": spec.detector,
            "parameters": dict(spec.parameters),
            "model_config_id": spec.model_config_id,
            "metrics": {
                "event_recall": 0.8,
                "events": 50,
                "false_alarms_per_campaign_day": 0.1,
                "mean_detection_delay_intervals": 40.0,
                "median_detection_delay_intervals": 40.0,
                "onset_absolute_error_intervals": 40.0,
                "p95_detector_latency_ms": 1.0,
            },
        }
        if spec.model_config_id is not None:
            row["model_configuration"] = configurations[spec.model_config_id]
        rows.append(row)
    return rows, protocol


def test_crossing_diagnostics_cannot_influence_selection() -> None:
    rows, protocol = _candidate_rows()
    baseline = v5.diagnostics_are_selection_inert(rows, protocol)
    decorated = [
        {**row, "crossing_diagnostics": {"any_crossing_rate": index / 704}}
        for index, row in enumerate(rows)
    ]
    assert v5.diagnostics_are_selection_inert(decorated, protocol) == baseline


def test_program_counts_and_frozen_identity_relationships() -> None:
    protocol = v5.load_protocol()
    program = v5.frozen_program(protocol)
    specs = v3.enumerate_candidate_specs({"corrected_candidate_program": program})
    counts = {family: sum(spec.detector == family for spec in specs) for family in v5.FAMILIES}
    identities = protocol["candidate_program"]["identities"]
    assert counts == v5.EXPECTED_COUNTS and len(specs) == 704
    assert (
        canonical_hash(v5.model_training_program(program))
        == identities["model_training_search_space_sha256"]
    )
    assert (
        canonical_hash(v5.detector_evaluation_program(program))
        == identities["detector_evaluation_program_sha256"]
    )
    assert identities["detector_evaluation_program_sha256"] != v4_program_hash()
    assert identities["complete_candidate_program_sha256"] != v4_program_hash()


def v4_program_hash() -> str:
    return "8c388ad0a15e0f2ef652954bb18e651554d5c12973527dc7015e33941d7897b8"


def _synthetic_bundle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, partial: bool = False
) -> tuple[dict[str, object], Path]:
    protocol = v5.load_protocol()
    configuration = v3.model_configurations(
        {"corrected_candidate_program": v5.frozen_program(protocol)}
    )[0]
    root = tmp_path / str(configuration["identity"])
    root.mkdir(parents=True)
    models: dict[str, str] = {}
    for quantile in v5.QUANTILES:
        path = root / f"q{quantile.replace('.', '_')}.txt"
        path.write_bytes(f"model-{quantile}".encode())
        models[quantile] = sha(path)
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "kind": "e1_v2_v4_model_bundle",
                "status": "RUNNING" if partial else "COMPLETE",
                "partial": partial,
                "identity": v5._v4_bundle_identity(configuration),
                "models": models,
            }
        )
    )
    monkeypatch.setattr(v5, "V4_MODEL_ROOT", tmp_path)
    monkeypatch.setattr(v5, "ROOT", tmp_path)
    return configuration, root


def test_valid_v4_bundle_requires_all_checks_and_deserialization(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configuration, _ = _synthetic_bundle(monkeypatch, tmp_path)
    loaded: list[Path] = []
    rows = v5.validate_v4_bundle(configuration, deserialize=lambda path: loaded.append(path))
    assert len(rows) == 3 and len(loaded) == 3
    assert {row["source_v4_run_identity"] for row in rows} == {v5.FAILED_V4_RUN_IDENTITY}


@pytest.mark.parametrize("failure", ["partial", "corrupt", "extra", "identity"])
def test_invalid_partial_corrupt_or_identity_mismatched_v4_bundle_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: str
) -> None:
    configuration, root = _synthetic_bundle(monkeypatch, tmp_path, partial=failure == "partial")
    if failure == "corrupt":
        (root / "q0_1.txt").write_text("corrupt")
    elif failure == "extra":
        (root / "stale.tmp").write_text("partial")
    elif failure == "identity":
        manifest = json.loads((root / "manifest.json").read_text())
        manifest["identity"] = "0" * 64
        (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        v5.validate_v4_bundle(configuration, deserialize=lambda path: path)


def test_configuration_outside_grid_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configuration, _ = _synthetic_bundle(monkeypatch, tmp_path)
    changed = {**configuration, "seed": 1}
    with pytest.raises(ValueError, match="outside"):
        v5.validate_v4_bundle(changed, deserialize=lambda path: path)


@pytest.mark.parametrize(
    "name",
    ["candidate_metrics.json", "candidate_case_evidence.json", "candidate_lock.json"],
)
def test_v4_evaluation_artifacts_cannot_be_reused(name: str) -> None:
    with pytest.raises(PermissionError, match="cannot be reused"):
        v5.reject_v4_evaluation_artifact(Path(name))


def test_interruption_before_validation_cannot_publish_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    target = tmp_path / "candidate_lock.json"
    monkeypatch.setattr(
        v5,
        "validate_lock_payload",
        lambda payload: (_ for _ in ()).throw(RuntimeError("interrupted")),
    )
    with pytest.raises(RuntimeError, match="interrupted"):
        v5.write_candidate_lock(target, {})
    assert not target.exists()


def test_strict_schema_closes_every_declared_object() -> None:
    schema = load_json(v5.SCHEMA_PATH)

    def visit(value: object) -> None:
        if isinstance(value, dict):
            if value.get("type") == "object":
                assert value.get("additionalProperties") is False
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(schema)


@pytest.mark.parametrize("role", ["validation", "final", "e10", "e11", "combined_cache"])
def test_protected_roles_remain_rejected_before_resolution(role: str) -> None:
    with pytest.raises(PermissionError):
        v3.historical.guard_role(role)


def test_failed_v5_run_remains_partial_without_completed_evidence() -> None:
    run = load_json(v5.RUN_PATH)
    assert run == {
        "identity": "f4c1d268c9ce98c3f1de76c3afe4ed33a03015ceae16faf12c8407666625a99e",
        "kind": "e1_v2_v5_candidate_run",
        "partial": True,
        "started_at": "2026-09-01T18:43:46.509660+00:00",
        "status": "RUNNING",
    }
    assert not any(
        path.exists()
        for path in (
            v5.LOCK_PATH,
            v5.METRICS_PATH,
            v5.CASE_EVIDENCE_PATH,
            v5.PREDICTION_EVIDENCE_PATH,
            v5.CROSSING_DIAGNOSTICS_PATH,
        )
    )
