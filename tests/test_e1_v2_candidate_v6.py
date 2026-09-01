from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest

from ad_diag import e1_v2_candidate_v3 as v3
from ad_diag import e1_v2_candidate_v5 as v5
from ad_diag import e1_v2_candidate_v6 as v6
from ad_diag import e1_v2_candidate_v6_runtime as runtime
from ad_diag.e1_v2 import canonical_hash
from ad_diag.util import load_json, sha


def _base(campaign: str = "campaign-a", length: int = 12) -> v3.CalibrationCase:
    actual = np.concatenate([np.full(length // 2, 100.0), np.full(length - length // 2, 40.0)])
    return v3.CalibrationCase(
        campaign,
        actual,
        np.full(length, 100.0),
        length // 2,
        0.6,
        "steady",
        features=np.ones((length, 2)),
    )


def _adjusted(campaign: str = "campaign-a", length: int = 12) -> v6.AdjustedCalibrationCase:
    return v6.build_adjusted_case(
        _base(campaign, length),
        "a" * 64,
        np.full(length, 50.0),
        np.full(length, 75.0),
        np.full(length, 125.0),
    )


def test_reproduces_exact_v5_ndarray_sequence_failure() -> None:
    base = _base(length=4)
    case = v3.CalibrationCase(
        base.campaign_id,
        base.actual,
        base.seasonal,
        base.onset,
        base.severity,
        base.archetype,
        np.asarray([1.0, 1.0, 1.0, 1.0]),
        np.asarray([2.0, 2.0, 2.0, 2.0]),
        np.asarray([3.0, 3.0, 3.0, 3.0]),
        base.features,
    )
    spec = v3.CandidateSpec("b" * 64, "D2", {"consecutive": 1}, "a" * 64)
    with pytest.raises(TypeError, match="adjusted q10 must be an array"):
        v5.evaluate_adjusted_candidate(spec, [case])


@pytest.mark.parametrize(
    ("detector", "parameters"),
    [
        ("D2", {"consecutive": 1}),
        ("D3", {"drift": 0.0, "threshold": 0.5}),
        ("D4", {"alpha": 0.2, "threshold": 0.5}),
    ],
)
def test_corrected_d2_d3_d4_contract_and_candidate_binding(
    detector: str, parameters: dict[str, object]
) -> None:
    case = _adjusted()
    spec = v3.CandidateSpec("b" * 64, detector, parameters, "a" * 64)
    result = v6.evaluate_adjusted_candidate(spec, [case])
    records = result["case_records"]
    assert isinstance(records, list) and len(records) == 1
    record = records[0]
    assert record["quantile_case_identity_sha256"] == case.quantiles.identity_sha256
    assert record["candidate_case_binding_sha256"] == canonical_hash(
        {
            "candidate_identity": spec.identity,
            "model_configuration_id": spec.model_config_id,
            "quantile_case_identity_sha256": case.quantiles.identity_sha256,
        }
    )


@pytest.mark.parametrize("bad", [1.0, np.asarray(1.0)])
def test_scalar_quantile_trajectory_is_rejected(bad: object) -> None:
    with pytest.raises(TypeError, match="not a scalar"):
        v6.build_adjusted_case(_base(), "a" * 64, bad, [2.0] * 12, [3.0] * 12)


@pytest.mark.parametrize("bad", [[[1.0] * 12], np.ones((2, 6))])
def test_nested_or_multidimensional_trajectory_is_rejected(bad: object) -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        v6.build_adjusted_case(_base(), "a" * 64, bad, [2.0] * 12, [3.0] * 12)


def test_incorrect_lengths_are_rejected_without_singleton_wrapping() -> None:
    with pytest.raises(ValueError, match="identical lengths"):
        v6.build_adjusted_case(_base(), "a" * 64, [1.0], [2.0], [3.0])


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_nonfinite_trajectory_value_is_rejected(bad: float) -> None:
    values = [1.0] * 12
    values[3] = bad
    with pytest.raises(ValueError, match="finite"):
        v6.build_adjusted_case(_base(), "a" * 64, values, [2.0] * 12, [3.0] * 12)


def test_canonical_shape_hashes_monotonicity_and_multiset() -> None:
    raw_q10 = [3.0, 1.0] * 6
    raw_q50 = [2.0, 3.0] * 6
    raw_q90 = [1.0, 2.0] * 6
    case = v6.build_adjusted_case(_base(), "a" * 64, raw_q10, raw_q50, raw_q90)
    q = case.quantiles
    assert all(isinstance(values, tuple) for values in (q.raw_q10, q.adjusted_q10))
    assert q.trajectory_length == 12
    for raw, adjusted in zip(
        zip(q.raw_q10, q.raw_q50, q.raw_q90, strict=True),
        zip(q.adjusted_q10, q.adjusted_q50, q.adjusted_q90, strict=True),
        strict=True,
    ):
        assert sorted(raw) == list(adjusted)
        assert adjusted[0] <= adjusted[1] <= adjusted[2]
    values = v5.rearrange_quantiles(raw_q10, raw_q50, raw_q90)
    assert q.raw_prediction_sha256 == values.raw_sha256
    assert q.adjusted_prediction_sha256 == values.adjusted_sha256
    evidence = v6.prediction_evidence_record(case)
    assert set(evidence) == set(v6.PREDICTION_EVIDENCE_SCHEMA["required"])
    assert evidence["quantile_case_identity_sha256"] == q.identity_sha256


def test_identity_mutation_and_model_configuration_mismatch_are_rejected() -> None:
    case = _adjusted()
    tampered = dataclasses.replace(
        case,
        quantiles=dataclasses.replace(case.quantiles, identity_sha256="0" * 64),
    )
    spec = v3.CandidateSpec("b" * 64, "D2", {"consecutive": 1}, "a" * 64)
    with pytest.raises(ValueError, match="identity mismatch"):
        v6.evaluate_adjusted_candidate(spec, [tampered])
    wrong = dataclasses.replace(spec, model_config_id="c" * 64)
    with pytest.raises(ValueError, match="configuration identities differ"):
        v6.evaluate_adjusted_candidate(wrong, [case])


@pytest.mark.parametrize("detector", ["D0", "D1", "D5"])
def test_nonquantile_families_reject_adjusted_wrapper_and_use_original_cases(
    monkeypatch: pytest.MonkeyPatch, detector: str
) -> None:
    base = _base()
    spec = v3.CandidateSpec("b" * 64, detector, {}, None)
    monkeypatch.setattr(
        v3,
        "evaluate_candidate",
        lambda actual_spec, cases: {"detector": actual_spec.detector, "same": cases[0] is base},
    )
    assert v6.evaluate_adjusted_candidate(spec, [base]) == {"detector": detector, "same": True}
    with pytest.raises(TypeError, match="unmodified"):
        v6.evaluate_adjusted_candidate(spec, [_adjusted()])


class _FakePredictor:
    def __init__(self, values: list[float]) -> None:
        self.values = values

    def predict(self, data: object) -> object:
        assert data is not None
        return np.asarray(self.values)


def test_miniature_quantile_program_end_to_end_and_cardinalities() -> None:
    cases = [_base("a", 8), _base("b", 8)]
    boosters: Mapping[str, v3.Predictor] = {
        "0.1": _FakePredictor([60.0] * 8),
        "0.5": _FakePredictor([80.0] * 8),
        "0.9": _FakePredictor([120.0] * 8),
    }
    adjusted, prediction_rows, diagnostics = runtime._adjusted_cases(cases, boosters, "a" * 64)
    assert len(adjusted) == len(prediction_rows) == len(diagnostics) == 2
    evidence_count = 0
    for detector, parameters in (
        ("D2", {"consecutive": 1}),
        ("D3", {"drift": 0.0, "threshold": 0.5}),
        ("D4", {"alpha": 0.2, "threshold": 0.5}),
    ):
        spec = v3.CandidateSpec(detector.lower().ljust(64, "0"), detector, parameters, "a" * 64)
        result = v6.evaluate_adjusted_candidate(spec, adjusted)
        assert set(result) >= {"event_recall", "case_records"}
        evidence_count += len(result["case_records"])
    assert evidence_count == 6


def _candidate_rows() -> tuple[list[dict[str, object]], dict[str, object]]:
    protocol = dict(load_json(v6.PROTOCOL_PATH))
    program = v6.frozen_program(protocol)
    configurations = {
        str(row["identity"]): row
        for row in v3.model_configurations({"corrected_candidate_program": program})
    }
    rows: list[dict[str, object]] = []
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


def test_crossing_diagnostics_are_selection_inert() -> None:
    rows, protocol = _candidate_rows()
    baseline = v6.diagnostics_are_selection_inert(rows, protocol)
    decorated = [
        {**row, "crossing_diagnostics": {"any_crossing_rate": index / 704}}
        for index, row in enumerate(rows)
    ]
    assert v6.diagnostics_are_selection_inert(decorated, protocol) == baseline


def test_frozen_program_and_evidence_cardinalities() -> None:
    protocol = v6.load_protocol()
    program = v6.frozen_program(protocol)
    specs = v3.enumerate_candidate_specs({"corrected_candidate_program": program})
    counts = {family: sum(spec.detector == family for spec in specs) for family in v6.FAMILIES}
    assert len(specs) == 704 and counts == v6.EXPECTED_COUNTS
    assert 704 * 50 == 35_200
    assert 12 * 50 == 600
    identities = protocol["candidate_program"]["identities"]
    assert (
        identities["model_training_search_space_sha256"]
        == v5.load_protocol()["candidate_program"]["identities"][
            "model_training_search_space_sha256"
        ]
    )
    assert (
        identities["detector_evaluation_program_sha256"]
        != v5.load_protocol()["candidate_program"]["identities"][
            "detector_evaluation_program_sha256"
        ]
    )


def test_failed_v5_partial_cannot_be_completed_v6_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run = tmp_path / "candidate_run.json"
    run.write_text(
        f'{{"identity":"{v6.FAILED_V5_RUN_IDENTITY}","status":"RUNNING","partial":true}}'
    )
    log = tmp_path / "executor.log"
    log.write_text("TypeError: adjusted q10 must be an array")
    monkeypatch.setattr(v6, "FAILED_V5_CACHE_ROOT", tmp_path)
    monkeypatch.setattr(v6, "FAILED_V5_RUN_SHA256", sha(run))
    monkeypatch.setattr(v6, "FAILED_V5_LOG_SHA256", sha(log))
    monkeypatch.setattr(
        v6, "FAILED_V5_INVENTORY_SHA256", v6.failed_v5_partial_cache_inventory_sha256()
    )
    v6.validate_failed_v5_provenance()
    (tmp_path / "candidate_lock.json").write_text("{}")
    monkeypatch.setattr(
        v6, "FAILED_V5_INVENTORY_SHA256", v6.failed_v5_partial_cache_inventory_sha256()
    )
    with pytest.raises(ValueError, match="forbidden completed evidence"):
        v6.validate_failed_v5_provenance()


def test_v6_model_import_is_atomic_hash_validated_and_restart_safe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source_root = tmp_path / "v4"
    source_root.mkdir()
    configuration = {"identity": "a" * 64}
    source_rows: list[dict[str, object]] = []
    for quantile in v6.QUANTILES:
        source = source_root / f"q{quantile.replace('.', '_')}.txt"
        source.write_bytes(f"synthetic-{quantile}".encode())
        source_rows.append(
            {
                "model_configuration_id": configuration["identity"],
                "quantile": quantile,
                "source_v4_path": str(source.relative_to(tmp_path)),
                "source_v4_sha256": sha(source),
                "source_v4_bundle_identity": "b" * 64,
                "source_v4_run_identity": v5.FAILED_V4_RUN_IDENTITY,
            }
        )
    monkeypatch.setattr(v6, "ROOT", tmp_path)
    monkeypatch.setattr(v6, "MODEL_ROOT", tmp_path / "v6")
    monkeypatch.setattr(
        v5,
        "validate_v4_bundle",
        lambda actual, deserialize: source_rows if actual == configuration else [],
    )
    imported = v6.import_v4_bundle(configuration, deserialize=lambda path: path)
    assert len(imported) == 3
    assert all(row["source_v4_sha256"] == row["v6_sha256"] for row in imported)
    assert not list((tmp_path / "v6").rglob("*.tmp"))
    manifest = load_json(tmp_path / "v6" / str(configuration["identity"]) / "manifest.json")
    assert manifest["status"] == "COMPLETE" and manifest["partial"] is False
    with pytest.raises(RuntimeError, match="already exists"):
        v6.import_v4_bundle(configuration, deserialize=lambda path: path)


def test_interruption_cannot_publish_complete_v6_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    target = tmp_path / "candidate_lock.json"
    monkeypatch.setattr(
        v6,
        "validate_lock_payload",
        lambda payload: (_ for _ in ()).throw(RuntimeError("interrupted")),
    )
    with pytest.raises(RuntimeError, match="interrupted"):
        v6.write_candidate_lock(target, {})
    assert not target.exists()


def test_strict_v6_schema_closes_every_object() -> None:
    schema = load_json(v6.SCHEMA_PATH)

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
def test_protected_roles_are_rejected_before_resolution(role: str) -> None:
    with pytest.raises(PermissionError):
        v3.historical.guard_role(role)


def test_v6_failed_run_is_preserved_without_completed_lock() -> None:
    run = load_json(v6.CACHE_ROOT / "candidate_run.json")
    assert run["identity"] == "892742200615d6eed50fe9515cd554ced7eaadf3595afb63f29f270b0e327eab"
    assert run["status"] == "RUNNING" and run["partial"] is True
    assert not (v6.CACHE_ROOT / "candidate_lock.json").exists()
