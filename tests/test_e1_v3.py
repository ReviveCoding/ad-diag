from __future__ import annotations

import copy
import inspect
import json
import random
from pathlib import Path
from types import ModuleType

import pytest
from jsonschema import Draft202012Validator, ValidationError

from ad_diag import e1_v3
from ad_diag.e1_v2 import canonical_hash
from ad_diag.util import load_json, sha


def _metrics(recall: float, false_alarms: float, delay: float) -> dict[str, object]:
    return {
        "event_recall": recall,
        "false_alarms_per_campaign_day": false_alarms,
        "median_detection_delay_intervals": delay,
        "mean_detection_delay_intervals": delay,
        "p95_detector_latency_ms": 1.0,
        "uncertainty": {
            "recall_wilson_lower_95": recall - 0.05,
            "false_alarm_rate_upper_95": false_alarms + 0.05,
            "minimum_severity_slice_recall": recall - 0.05,
        },
    }


def test_preregistration_and_lock_schemas_are_closed_draft_2020_12() -> None:
    protocol_schema = load_json(e1_v3.PROTOCOL_SCHEMA_PATH)
    lock_schema = load_json(e1_v3.LOCK_SCHEMA_PATH)
    payload = load_json(e1_v3.PROTOCOL_PATH)
    for schema in (protocol_schema, lock_schema):
        Draft202012Validator.check_schema(schema)
        assert schema["additionalProperties"] is False
    Draft202012Validator(protocol_schema).validate(payload)
    invalid = copy.deepcopy(payload)
    invalid["unregistered"] = True
    with pytest.raises(ValidationError):
        Draft202012Validator(protocol_schema).validate(invalid)


def test_protocol_binds_implementation_and_prohibits_prior_validation_design_evidence() -> None:
    payload = e1_v3.protocol()
    implementation = payload["implementation"]
    assert implementation["runner_sha256"] == sha(Path(e1_v3.__file__))
    assert implementation["lock_schema_sha256"] == sha(e1_v3.LOCK_SCHEMA_PATH)
    assert payload["access_attestations"] == {
        "e1_v2_validation_used_for_design": False,
        "e1_v3_validation_accessed": False,
        "E10_accessed": False,
        "E11_accessed": False,
    }
    assert len(payload["prohibited_design_inputs"]) == 7


def test_frozen_program_preserves_baselines_and_adds_variants() -> None:
    payload = e1_v3.protocol()
    families = payload["candidate_program"]["families"]
    assert all(families[f"D{index}"]["baseline"] for index in range(6))
    assert families["D6"]["name"] == "scaled_prediction_interval"
    assert families["D7"]["name"] == "calibrated_score_fusion"
    specs = e1_v3.enumerate_candidate_specs(payload)
    assert len(specs) == 20
    assert {spec.family for spec in specs} == {f"D{index}" for index in range(8)}
    assert len({spec.identity for spec in specs}) == len(specs)


@pytest.mark.parametrize(
    "role", ["dev", "challenge", "policy", "validation", "validation_v2", "final"]
)
def test_candidate_reader_rejects_non_train_calibration_roles_before_path_resolution(
    role: str,
) -> None:
    with pytest.raises(PermissionError, match="train/calibration only"):
        e1_v3.guard_role(role)


def test_candidate_source_has_one_role_guarded_data_reader() -> None:
    source = inspect.getsource(e1_v3.load_partition)
    assert source.count("historical.load_partition") == 1
    assert "guard_role(role)" in source
    module_source = Path(e1_v3.__file__).read_text(encoding="utf-8")
    assert "population.jsonl" not in module_source


def test_backend_inspection_fails_closed_on_wrong_native_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lightgbm = ModuleType("lightgbm")
    lightgbm.__file__ = str(Path(e1_v3.__file__))
    lightgbm.__version__ = "4.7.0"
    torch = ModuleType("torch")
    torch.__version__ = "2.7.1+cu128"
    torch.version = type("Version", (), {"cuda": "12.8"})()
    torch.cuda = type(
        "Cuda",
        (),
        {
            "is_available": staticmethod(lambda: True),
            "device_count": staticmethod(lambda: 1),
            "get_device_name": staticmethod(lambda _index: e1_v3.REQUIRED_GPU),
        },
    )()
    monkeypatch.setitem(__import__("sys").modules, "lightgbm", lightgbm)
    monkeypatch.setitem(__import__("sys").modules, "torch", torch)
    monkeypatch.setattr(e1_v3, "sha", lambda _path: "0" * 64)
    with pytest.raises(RuntimeError, match="identity mismatch"):
        e1_v3.inspect_backend()


def test_selection_is_deterministic_and_preserves_ineligible_families() -> None:
    payload = e1_v3.protocol()
    rows: list[dict[str, object]] = []
    for index in range(8):
        eligible = index != 5
        metrics = _metrics(0.95 if eligible else 0.4, 0.1, float(index + 1))
        rows.append(
            {
                "identity": canonical_hash({"family": f"D{index}"}),
                "family": f"D{index}",
                "status": "COMPLETE",
                "parameters": {"threshold": float(index + 1)},
                "model_configuration_id": None,
                "metrics": metrics,
            }
        )
    first_families, first_primary = e1_v3.select_representatives(rows, payload)
    shuffled = list(rows)
    random.Random(2026090601).shuffle(shuffled)
    second_families, second_primary = e1_v3.select_representatives(shuffled, payload)
    assert (first_families, first_primary) == (second_families, second_primary)
    assert first_families["D5"]["eligible"] is False
    assert first_families["D5"]["selection"] == "ineligible_safest_fallback"
    assert first_primary["family"] == "D0"


def test_candidate_checkpoint_is_reusable_and_corruption_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint_root = tmp_path / "candidates"
    monkeypatch.setattr(e1_v3, "CHECKPOINT_ROOT", checkpoint_root)
    spec = e1_v3.CandidateSpec("a" * 64, "D0", {"ratio": 0.6}, None)
    first = e1_v3._checkpoint(spec, {"status": "COMPLETE", "metrics": _metrics(0.95, 0.1, 1.0)})
    second = e1_v3._checkpoint(spec, {"status": "COMPLETE", "metrics": _metrics(0.95, 0.1, 1.0)})
    assert first == second
    path = checkpoint_root / f"{spec.identity}.json"
    corrupted = json.loads(path.read_text(encoding="utf-8"))
    corrupted["family"] = "D1"
    path.write_text(json.dumps(corrupted), encoding="utf-8")
    with pytest.raises(RuntimeError, match="checkpoint identity mismatch"):
        e1_v3._checkpoint(spec, {"status": "COMPLETE", "metrics": _metrics(0.95, 0.1, 1.0)})


def test_new_population_contract_is_disjoint_and_uses_a_new_namespace() -> None:
    population = e1_v3.protocol()["validation_population"]
    assert population["seed_namespace"] == "AD_DIAG_E1_V3_VALIDATION_20260906"
    assert population["e1_v2_reuse_prohibited"] is True
    assert population["campaigns"] == population["fault_campaigns"] + population["clean_campaigns"]
    assert len(population["fault_families"]) * len(population["severity_grid"]) == 180
