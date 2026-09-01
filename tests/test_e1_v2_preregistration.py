from __future__ import annotations

import json
from pathlib import Path

import pytest

from ad_diag import e1_v2


def test_preregistration_preserves_negative_result_and_fixed_gates() -> None:
    protocol = e1_v2.load_frozen_protocol()
    assert protocol["baseline_commit"] == "a6801ec76dfa896154ad0dfa464881b212f6158c"
    assert protocol["acceptance_gates"] == {
        "event_recall_min": 0.90,
        "false_alarms_per_campaign_day_max": 0.25,
        "median_detection_delay_intervals_max": 96,
    }
    previous = protocol["previous_e1_v5"]
    assert isinstance(previous, dict)
    assert previous["status"] == "ITERATE"
    assert previous["selected"] == "D0"
    assert previous["dev_metrics"]["event_recall"] == 0.86


def test_seed_derivation_and_campaign_namespace_are_frozen() -> None:
    master = 2026090101
    assert e1_v2.derive_seed(master, "validation-construction") == 3033218192
    assert e1_v2.derive_seed(master, "fault-assignment") == 795248930
    assert e1_v2.derive_seed(master, "bootstrap-ci") == 1892406952
    assert e1_v2.derive_seed(master, "campaign-order") == 97066502
    identifiers = [e1_v2.campaign_identifier(master, index) for index in range(120)]
    assert len(identifiers) == len(set(identifiers)) == 120
    assert all(value.startswith("e1v2-validation-") for value in identifiers)
    severities = [
        0.3,
        0.324,
        0.348,
        0.372,
        0.396,
        0.42,
        0.444,
        0.468,
        0.492,
        0.516,
        0.54,
        0.564,
        0.588,
        0.612,
        0.636,
        0.66,
        0.684,
        0.708,
        0.732,
        0.756,
    ]
    assert e1_v2.fault_assignment(master, 0, severities) == (1468, 6, 0.492)
    assert e1_v2.fault_assignment(master, 1, severities) == (1925, 4, 0.66)
    assert e1_v2.fault_assignment(master, 119, severities) == (1409, 0, 0.732)


@pytest.mark.parametrize(
    "purpose",
    ["training", "calibration", "tuning", "model_selection", "development_reporting"],
)
def test_validation_path_is_inaccessible_to_development_phases(
    purpose: str, tmp_path: Path
) -> None:
    with pytest.raises(PermissionError, match="sealed"):
        e1_v2.validation_bundle_path(purpose, tmp_path)


def test_forbidden_authorization_fails_before_any_artifact_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads: list[Path] = []

    def forbidden_read(path: Path, default: object = None) -> object:
        reads.append(path)
        raise AssertionError("artifact read occurred")

    monkeypatch.setattr(e1_v2, "load_json", forbidden_read)
    with pytest.raises(PermissionError, match="sealed"):
        e1_v2._authorization(
            "model_selection",
            tmp_path / "receipt.json",
            tmp_path / "candidate.json",
            "frozen",
            tmp_path / "protocol.json",
        )
    assert reads == []


def test_missing_authorization_stops_before_validation_path_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reached_validation = False

    def forbidden_validation(*_args: object, **_kwargs: object) -> Path:
        nonlocal reached_validation
        reached_validation = True
        raise AssertionError("validation path was resolved")

    monkeypatch.setattr(e1_v2, "validation_bundle_path", forbidden_validation)
    with pytest.raises(TypeError, match="candidate lock"):
        e1_v2.evaluate_once(
            receipt_path=tmp_path / "missing-receipt.json",
            candidate_lock_path=tmp_path / "missing-candidate.json",
            frozen_commit="not-authorized",
            protocol_path=e1_v2.PROTOCOL_PATH,
            validation_root=tmp_path / "validation",
            result_path=tmp_path / "result.json",
            ledger_path=tmp_path / "ledger.json",
        )
    assert reached_validation is False


def test_constructor_missing_authorization_stops_before_validation_path_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reached_validation = False

    def forbidden_validation(*_args: object, **_kwargs: object) -> Path:
        nonlocal reached_validation
        reached_validation = True
        raise AssertionError("validation path was resolved")

    monkeypatch.setattr(e1_v2, "validation_bundle_path", forbidden_validation)
    with pytest.raises(TypeError, match="candidate lock"):
        e1_v2.construct_validation(
            receipt_path=tmp_path / "missing-receipt.json",
            candidate_lock_path=tmp_path / "missing-candidate.json",
            frozen_commit="not-authorized",
            protocol_path=e1_v2.PROTOCOL_PATH,
            validation_root=tmp_path / "validation",
        )
    assert reached_validation is False


def test_candidate_authorization_requires_calibration_only_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    protocol_path = e1_v2.PROTOCOL_PATH
    protocol_sha = e1_v2.sha(protocol_path)
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(
        json.dumps(
            {
                "kind": "e1_v2_candidate_lock",
                "status": "FROZEN",
                "protocol_sha256": protocol_sha,
                "preregistration_commit": "frozen-commit",
                "selection_split": "dev",
                "validation_accessed": False,
                "dev_metrics_used_for_selection": False,
            }
        ),
        encoding="utf-8",
    )
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(
        json.dumps(
            {
                "kind": "e1_v2_validation_authorization",
                "status": "APPROVED",
                "protocol_sha256": protocol_sha,
                "candidate_lock_sha256": e1_v2.sha(candidate_path),
                "frozen_commit": "frozen-commit",
                "purposes": ["one_shot_evaluation"],
                "approved_by": "test-approver",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(e1_v2, "_git_state", lambda: {"head": "frozen-commit", "clean": True})
    with pytest.raises(ValueError, match="validation-isolated"):
        e1_v2._authorization(
            "one_shot_evaluation",
            receipt_path,
            candidate_path,
            "frozen-commit",
            protocol_path,
        )


def _candidate(detector: str, parameters: dict[str, object]) -> dict[str, object]:
    protocol = e1_v2.load_frozen_protocol()
    program = protocol["candidate_program"]
    assert isinstance(program, dict)
    return {
        "kind": "e1_v2_candidate_lock",
        "status": "FROZEN",
        "selected_detector": detector,
        "parameters": parameters,
        "search_space_sha256": e1_v2.canonical_hash(program["allowed_families"]),
        "fit_split": "train",
        "selection_split": "calibration",
        "selection_rule": "preregistered_calibration_only",
        "campaign_overlap": 0,
        "train_campaign_ids_sha256": "a" * 64,
        "calibration_campaign_ids_sha256": "b" * 64,
    }


def test_candidate_lock_rejects_values_outside_frozen_search_space() -> None:
    protocol = e1_v2.load_frozen_protocol()
    valid = _candidate("D0", {"ratio": 0.7, "window": 16, "consecutive": 2})
    e1_v2.validate_candidate_lock(valid, protocol)
    invalid = _candidate("D0", {"ratio": 0.71, "window": 16, "consecutive": 2})
    with pytest.raises(ValueError, match="outside the preregistered grid"):
        e1_v2.validate_candidate_lock(invalid, protocol)


def test_candidate_lock_rejects_opencl_or_wrong_cuda_device() -> None:
    protocol = e1_v2.load_frozen_protocol()
    candidate = _candidate("D2", {"lower_quantile": 0.1, "consecutive": 1})
    candidate["lightgbm"] = {
        "device_type": "gpu",
        "gpu_device_id": 0,
        "num_gpu": 1,
        "num_threads": 4,
        "max_bin": 63,
        "learning_rate": 0.06,
        "num_leaves": 31,
        "boosting_rounds": 90,
        "seed": 2026090111,
    }
    with pytest.raises(ValueError, match="CUDA lock"):
        e1_v2.validate_candidate_lock(candidate, protocol)


def test_atomic_result_preserves_failed_gate_without_relaxation(tmp_path: Path) -> None:
    result_path = tmp_path / "result.json"
    payload = e1_v2.publish_atomic_result(
        result_path,
        metrics={
            "event_recall": 0.89,
            "false_alarms_per_campaign_day": 0.20,
            "median_detection_delay_intervals": 40.0,
        },
        identity={"protocol_sha256": "protocol", "candidate_lock_sha256": "candidate"},
    )
    assert payload["overall"] == "ITERATE"
    assert payload["acceptance"] == {
        "event_recall": False,
        "false_alarms": True,
        "median_detection_delay": True,
    }
    assert json.loads(result_path.read_text(encoding="utf-8"))["status"] == "COMPLETE"
    assert list(tmp_path.glob(".tmp-*.json")) == []


def test_checkpoint_publisher_requires_identity_bound_running_ledger(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(
        json.dumps(
            {
                "kind": "e1_v2_evaluation_checkpoint",
                "status": "COMPLETE",
                "identity": {"protocol_sha256": "p"},
                "metrics": {
                    "event_recall": 0.91,
                    "false_alarms_per_campaign_day": 0.2,
                    "median_detection_delay_intervals": 30,
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(TypeError, match="one-shot ledger"):
        e1_v2.publish_checkpoint(
            checkpoint_path=checkpoint,
            result_path=tmp_path / "result.json",
            ledger_path=tmp_path / "missing-ledger.json",
            expected_identity_sha256="not-authorized",
        )


def test_protocol_freezes_all_six_families_and_primary_only_validation() -> None:
    protocol = e1_v2.load_frozen_protocol()
    candidates = protocol["candidate_program"]
    assert isinstance(candidates, dict)
    assert set(candidates["allowed_families"]) == {"D0", "D1", "D2", "D3", "D4", "D5"}
    one_shot = protocol["one_shot"]
    assert isinstance(one_shot, dict)
    assert one_shot["evaluation_scope"].startswith("the single calibration-selected primary")
    validation = protocol["validation"]
    assert isinstance(validation, dict)
    assert validation["generated"] is False
    assert validation["evaluated"] is False


def test_commands_parse_without_running_construction_or_evaluation(tmp_path: Path) -> None:
    construction = e1_v2._parser().parse_args(
        [
            "construct-validation",
            "--authorization-receipt",
            str(tmp_path / "receipt.json"),
            "--frozen-commit",
            "future-frozen-commit",
        ]
    )
    evaluation = e1_v2._parser().parse_args(
        [
            "evaluate-once",
            "--authorization-receipt",
            str(tmp_path / "receipt.json"),
            "--frozen-commit",
            "future-frozen-commit",
        ]
    )
    assert construction.command == "construct-validation"
    assert evaluation.command == "evaluate-once"
