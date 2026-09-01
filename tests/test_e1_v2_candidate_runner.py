from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ad_diag import e1_v2
from ad_diag import e1_v2_candidate as runner


def _metrics(
    recall: float, false_alarms: float, median_delay: float, identity: str
) -> dict[str, object]:
    return {
        "identity": identity,
        "detector": "D0",
        "parameters": {"ratio": 0.7, "window": 16, "consecutive": 2},
        "model_config_id": None,
        "metrics": {
            "event_recall": recall,
            "false_alarms_per_campaign_day": false_alarms,
            "mean_detection_delay_intervals": median_delay,
            "median_detection_delay_intervals": median_delay,
            "p95_detector_latency_ms": 1.0,
            "events": 10,
        },
    }


def _lock(protocol: dict[str, object], root: Path) -> dict[str, object]:
    parameters = {"ratio": 0.7, "window": 16, "consecutive": 2}
    candidate_identity = runner.canonical_hash(
        {"detector": "D0", "parameters": parameters, "model_config_id": None}
    )
    program = runner._candidate_program()
    models: dict[str, str] = {}
    for configuration in runner.model_configurations(protocol):
        for quantile in (0.05, 0.1, 0.15, 0.5):
            relative = (
                Path(f"artifacts/cache/e1_v2/models/{configuration['identity']}")
                / f"q{str(quantile).replace('.', '_')}.txt"
            )
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(configuration["identity"]) + str(quantile), encoding="utf-8")
            models[relative.as_posix()] = runner.sha(target)
    metrics_path = root / "artifacts/cache/e1_v2/candidate_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text('{"status":"COMPLETE"}', encoding="utf-8")
    return {
        "kind": "e1_v2_candidate_lock",
        "status": "COMPLETE",
        "partial": False,
        "successful_completion": True,
        "created_at": "2026-09-01T00:00:00+00:00",
        "freeze_commit": "1" * 40,
        "protocol_identifier": protocol["protocol_identifier"],
        "protocol_version": runner.PROTOCOL_VERSION,
        "protocol_sha256": runner.sha(runner.PROTOCOL_PATH),
        "runner_source_sha256": runner.sha(Path(runner.__file__)),
        "candidate_lock_schema_sha256": runner.sha(runner.LOCK_SCHEMA_PATH),
        "search_space_sha256": runner.canonical_hash(program["allowed_families"]),
        "train_input": {
            "role": "train",
            "source_sha256": "6caf05354f62df4f203f8e2d92f7f03f981af73cc8485720b2cc7eb94147b1be",
            "campaigns": 300,
            "campaign_ids_sha256": "2cba9600ec78405095811b09910b7613342b0ca04d11f1ff58d0c028e10b2f47",
            "partition_sha256": "a" * 64,
        },
        "calibration_input": {
            "role": "calibration",
            "source_sha256": "6caf05354f62df4f203f8e2d92f7f03f981af73cc8485720b2cc7eb94147b1be",
            "campaigns": 50,
            "campaign_ids_sha256": "f9d9ff21f5a5912315cdd797a548a77b1fb97d9d10f7777aba136582bf3dad3f",
            "partition_sha256": "b" * 64,
        },
        "campaign_isolation": {"overlap": 0, "campaign_disjoint": True},
        "selected_candidate_identity": candidate_identity,
        "selected_detector": "D0",
        "selected_model_configuration": None,
        "parameters": parameters,
        "model_seeds": [2026090111, 2026090112, 2026090113],
        "feature_schema_sha256": runner.canonical_hash(program["features"]),
        "fitted_model_artifact_hashes": models,
        "calibration_metrics": {
            "event_recall": 0.9,
            "false_alarms_per_campaign_day": 0.2,
            "median_detection_delay_intervals": 20,
        },
        "complete_candidate_metrics": {
            "path": "artifacts/cache/e1_v2/candidate_metrics.json",
            "sha256": runner.sha(metrics_path),
            "candidate_count": 908,
        },
        "selection_rule_identity": runner.canonical_hash(program["model_selection"]),
        "cuda": {
            "available": True,
            "device": "cuda:0",
            "name": runner.REQUIRED_GPU,
        },
        "lightgbm": {
            "version": runner.EXPECTED_LIGHTGBM_VERSION,
            "device_type": "cuda",
            "gpu_device_id": 0,
            "num_gpu": 1,
            "num_threads": 4,
            "library_sha256": runner.EXPECTED_LIGHTGBM_LIBRARY_SHA256,
        },
        "compute_budget": {
            "candidate_count": 908,
            "model_job_count": 12,
            "model_job_limit": 24,
            "gpu_heavy_processes": 1,
        },
        "access_attestations": {
            "validation_accessed": False,
            "dev_accessed": False,
            "E10_accessed": False,
            "E11_accessed": False,
        },
    }


def test_amendment_preserves_historical_protocol_and_scientific_hashes() -> None:
    protocol = runner.load_amended_protocol()
    superseded = protocol["superseded"]
    assert isinstance(superseded, dict)
    assert superseded["freeze_commit"] == "264735d9e2da7eaf98bf94afee1c3f1f4df2e0a8"
    assert superseded["protocol_sha256"] == (
        "a311bee4f10c45685dde9989a4386fee0d49ce5726b914b581226a77b748ab23"
    )
    assert runner.sha(runner.V1_PROTOCOL_PATH) == superseded["protocol_sha256"]


@pytest.mark.parametrize(
    "role",
    [
        "dev",
        "validation",
        "final",
        "e10",
        "e11",
        "combined",
        "combined_cache",
        "unscoped",
        "unknown",
    ],
)
def test_forbidden_roles_fail_before_path_resolution(
    role: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    touched = False

    def forbidden_exists(_path: Path) -> bool:
        nonlocal touched
        touched = True
        raise AssertionError("filesystem resolution occurred")

    monkeypatch.setattr(Path, "exists", forbidden_exists)
    with pytest.raises(PermissionError, match="before path resolution"):
        runner.partition_source(role)
    assert touched is False


def test_only_train_and_calibration_roles_are_accepted() -> None:
    assert runner.partition_source("train")[1] == "train"
    assert runner.partition_source("calibration")[1] == "calibration"
    with pytest.raises(PermissionError, match="combined"):
        runner.partition_source("train", source_kind="combined_cache")


def test_all_frozen_families_and_grids_are_enumerated_once() -> None:
    specs = runner.enumerate_candidate_specs({})
    counts = {
        detector: sum(spec.detector == detector for spec in specs)
        for detector in ("D0", "D1", "D2", "D3", "D4", "D5")
    }
    assert counts == {"D0": 98, "D1": 54, "D2": 108, "D3": 144, "D4": 360, "D5": 144}
    assert len(specs) == len({spec.identity for spec in specs}) == 908
    assert len(runner.model_configurations({})) == 12


def test_all_six_families_execute_on_synthetic_calibration_case() -> None:
    actual = np.concatenate([np.full(100, 100.0), np.full(100, 40.0)])
    seasonal = np.full(200, 100.0)
    case = runner.CalibrationCase(
        "calibration-campaign",
        actual,
        seasonal,
        100,
        0.6,
        {"0.05": np.full(200, 70.0), "0.1": np.full(200, 75.0), "0.15": np.full(200, 80.0)},
        np.full(200, 100.0),
        None,
    )
    parameters = {
        "D0": {"ratio": 0.8, "window": 4, "consecutive": 1},
        "D1": {"multiplier": 2.5, "window": 48, "consecutive": 1},
        "D2": {"lower_quantile": 0.1, "consecutive": 1},
        "D3": {"drift": 0.1, "threshold": 1.0},
        "D4": {"alpha": 0.5, "threshold": 0.5},
        "D5": {"penalty": 1.0, "min_size": 3},
    }
    for detector, values in parameters.items():
        spec = runner.CandidateSpec(detector, detector, values, None)
        result = runner.evaluate_candidate(spec, [case])
        assert result["events"] == 1
        assert "event_recall" in result


def test_fit_and_calibration_wrappers_enforce_roles_before_backend_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trained = False
    calibrated = False

    def fake_train(_frame: object, _seed: int) -> tuple[object, object]:
        nonlocal trained
        trained = True
        return object(), object()

    def fake_calibration(_frame: object) -> list[runner.CalibrationCase]:
        nonlocal calibrated
        calibrated = True
        return []

    monkeypatch.setattr(runner, "_train_matrix", fake_train)
    monkeypatch.setattr(runner, "_base_cases", fake_calibration)
    with pytest.raises(PermissionError, match="train"):
        runner.training_matrix("calibration", object(), 1)
    with pytest.raises(PermissionError, match="calibration"):
        runner.calibration_cases("train", object())
    assert trained is False
    assert calibrated is False
    runner.training_matrix("train", object(), 1)
    runner.calibration_cases("calibration", object())
    assert trained is True
    assert calibrated is True


def test_selection_is_calibration_only_deterministic_and_single() -> None:
    rows = [_metrics(0.91, 0.2, 20, "b"), _metrics(0.91, 0.2, 20, "a")]
    first = runner.select_candidate(rows, {})
    second = runner.select_candidate(list(reversed(rows)), {})
    assert first["identity"] == second["identity"] == "a"


def test_zero_false_alarm_candidate_is_not_misranked_as_infinity() -> None:
    selected = runner.select_candidate(
        [_metrics(0.85, 0.0, 30, "zero-fa"), _metrics(0.80, 0.1, 20, "lower-recall")], {}
    )
    assert selected["identity"] == "zero-fa"


def test_lock_schema_rejects_out_of_grid_hash_cuda_and_access_mismatches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    protocol = dict(runner.load_amended_protocol())
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    valid = _lock(protocol, tmp_path)
    runner.validate_lock_payload(valid, protocol)
    outside = copy.deepcopy(valid)
    outside["parameters"]["ratio"] = 0.71
    with pytest.raises(ValueError, match="outside the grid"):
        runner.validate_lock_payload(outside, protocol)
    wrong_identity = copy.deepcopy(valid)
    wrong_identity["selected_candidate_identity"] = "0" * 64
    with pytest.raises(ValueError, match="candidate identity"):
        runner.validate_lock_payload(wrong_identity, protocol)
    fallback = copy.deepcopy(valid)
    fallback["lightgbm"]["device_type"] = "gpu"
    with pytest.raises(ValueError, match="LightGBM identity"):
        runner.validate_lock_payload(fallback, protocol)
    accessed = copy.deepcopy(valid)
    accessed["access_attestations"]["validation_accessed"] = True
    with pytest.raises(PermissionError, match="prohibited access"):
        runner.validate_lock_payload(accessed, protocol)


def test_model_hash_mismatch_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    protocol = dict(runner.load_amended_protocol())
    payload = _lock(protocol, tmp_path)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    models = payload["fitted_model_artifact_hashes"]
    assert isinstance(models, dict)
    models[next(iter(models))] = "0" * 64
    with pytest.raises(ValueError, match="model hash mismatch"):
        runner.validate_lock_payload(payload, protocol)


def test_input_identity_mismatch_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    protocol = dict(runner.load_amended_protocol())
    payload = _lock(protocol, tmp_path)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    train_input = payload["train_input"]
    assert isinstance(train_input, dict)
    train_input["campaign_ids_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="train input identity"):
        runner.validate_lock_payload(payload, protocol)


def test_atomic_lock_writer_never_publishes_invalid_or_interrupted_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    protocol = dict(runner.load_amended_protocol())
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    path = tmp_path / "candidate_lock.json"
    with pytest.raises(ValueError, match="missing fields"):
        runner.write_candidate_lock(path, {"status": "RUNNING"}, protocol)
    assert path.exists() is False
    payload = _lock(protocol, tmp_path)

    def interrupted_atomic(target: Path, _payload: object) -> None:
        (target.parent / ".candidate-lock.tmp").write_text('{"status":"RUNNING"')
        raise RuntimeError("interrupted")

    monkeypatch.setattr(runner, "atomic_json", interrupted_atomic)
    with pytest.raises(RuntimeError, match="interrupted"):
        runner.write_candidate_lock(path, payload, protocol)
    assert path.exists() is False


def test_atomic_lock_writer_publishes_exactly_one_complete_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    protocol = dict(runner.load_amended_protocol())
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    path = tmp_path / "candidate_lock.json"
    payload = _lock(protocol, tmp_path)
    runner.write_candidate_lock(path, payload, protocol)
    assert path.is_file()
    published = runner.load_json(path)
    assert isinstance(published, dict)
    assert published["status"] == "COMPLETE"
    assert published["selected_candidate_identity"] == payload["selected_candidate_identity"]
    with pytest.raises(RuntimeError, match="immutable"):
        runner.write_candidate_lock(path, payload, protocol)


def test_amended_lock_is_authorizable_by_separate_validation_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    protocol = dict(runner.load_amended_protocol())
    payload = _lock(protocol, tmp_path)
    candidate_path = tmp_path / "candidate-lock.json"
    candidate_path.write_text(runner.json.dumps(payload), encoding="utf-8")
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(
        runner.json.dumps(
            {
                "kind": "e1_v2_validation_authorization",
                "status": "APPROVED",
                "protocol_sha256": runner.sha(runner.PROTOCOL_PATH),
                "candidate_lock_sha256": runner.sha(candidate_path),
                "frozen_commit": "1" * 40,
                "purposes": ["one_shot_evaluation"],
                "approved_by": "synthetic-test-approver",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(e1_v2, "_git_state", lambda: {"head": "1" * 40, "clean": True})
    _, candidate, _, _ = e1_v2._authorization(
        "one_shot_evaluation",
        receipt_path,
        candidate_path,
        "1" * 40,
    )
    assert candidate["status"] == "COMPLETE"
    assert candidate["access_attestations"] == {
        "validation_accessed": False,
        "dev_accessed": False,
        "E10_accessed": False,
        "E11_accessed": False,
    }


def test_resume_policy_reuses_only_matching_complete_identity() -> None:
    assert runner.resume_decision(None, "identity", []) == "NEW"
    assert (
        runner.resume_decision({"status": "RUNNING", "identity": "identity"}, "identity", [])
        == "RESUME"
    )
    assert (
        runner.resume_decision({"status": "COMPLETE", "identity": "identity"}, "identity", [])
        == "REUSE"
    )
    with pytest.raises(RuntimeError, match="unmanifested"):
        runner.resume_decision(None, "identity", ["stale.tmp"])
    with pytest.raises(RuntimeError, match="incompatible"):
        runner.resume_decision({"status": "RUNNING", "identity": "old"}, "identity", [])


@pytest.mark.parametrize(
    ("state", "commit", "protocol_hash", "message"),
    [
        ({"head": "a" * 40, "clean": False}, "a" * 40, "unused", "clean"),
        ({"head": "b" * 40, "clean": True}, "a" * 40, "unused", "clean"),
        ({"head": "a" * 40, "clean": True}, "a" * 40, "0" * 64, "protocol"),
    ],
)
def test_wrong_commit_tracked_changes_or_protocol_hash_block_execution(
    state: runner.GitState,
    commit: str,
    protocol_hash: str,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "_git_state", lambda: state)
    with pytest.raises(PermissionError, match=message):
        runner.authorize_freeze(commit, protocol_hash)


def test_dry_run_uses_only_injected_train_and_calibration_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_ids = ["train-a", "train-b"]
    calibration_ids = ["cal-a"]

    def frame(role: str, ids: list[str]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "timestamp": [0] * len(ids),
                "campaign_id": ids,
                "split": [role] * len(ids),
                "campaign_archetype": [0] * len(ids),
                "impressions": [1] * len(ids),
                "ctr": [0.1] * len(ids),
                "cvr": [0.01] * len(ids),
                "remaining_budget": [1.0] * len(ids),
            }
        )

    frames = {
        "train": frame("train", train_ids),
        "calibration": frame("calibration", calibration_ids),
    }
    protocol = {
        "candidate_runner": {
            "inputs": {
                "twin_sha256": "twin",
                "train": {"campaign_ids_sha256": runner.canonical_hash(train_ids), "campaigns": 2},
                "calibration": {
                    "campaign_ids_sha256": runner.canonical_hash(calibration_ids),
                    "campaigns": 1,
                },
            }
        }
    }
    monkeypatch.setattr(runner, "authorize_freeze", lambda *_args: protocol)
    original_load_json = runner.load_json
    monkeypatch.setattr(
        runner,
        "load_json",
        lambda path: (
            {"status": "COMPLETE"}
            if path == runner.TWIN_MANIFEST_PATH
            else original_load_json(path)
        ),
    )
    monkeypatch.setattr(runner, "sha", lambda _path: "twin")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "TWIN_PATH", tmp_path / "normal_twin.parquet")
    result = runner.dry_run("a" * 40, "p" * 64, partition_loader=lambda role: frames[role])
    assert result["candidate_count"] == 908
    assert result["campaign_overlap"] == 0
    assert result["validation_accessed"] is False
    assert result["dev_accessed"] is False
    assert list(tmp_path.rglob("*")) == []


def test_dry_run_rejects_campaign_overlap(monkeypatch: pytest.MonkeyPatch) -> None:
    def frame(role: str) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "timestamp": [0],
                "campaign_id": ["shared"],
                "split": [role],
                "campaign_archetype": [0],
                "impressions": [1],
                "ctr": [0.1],
                "cvr": [0.01],
                "remaining_budget": [1.0],
            }
        )

    frames = {"train": frame("train"), "calibration": frame("calibration")}
    protocol = {
        "candidate_runner": {
            "inputs": {
                "twin_sha256": "twin",
                "train": {
                    "campaign_ids_sha256": runner.canonical_hash(["shared"]),
                    "campaigns": 1,
                },
                "calibration": {
                    "campaign_ids_sha256": runner.canonical_hash(["shared"]),
                    "campaigns": 1,
                },
            }
        }
    }
    monkeypatch.setattr(runner, "authorize_freeze", lambda *_args: protocol)
    monkeypatch.setattr(runner, "load_json", lambda _path: {"status": "COMPLETE"})
    monkeypatch.setattr(runner, "sha", lambda _path: "twin")
    with pytest.raises(ValueError, match="overlap"):
        runner.dry_run("a" * 40, "p" * 64, partition_loader=lambda role: frames[role])


def test_cli_separates_candidate_commands_from_validation() -> None:
    parser = runner._parser()
    assert parser.parse_args(["verify-amended-protocol"]).command == "verify-amended-protocol"
    for command in ("dry-run", "execute", "verify-lock"):
        parsed = parser.parse_args(
            [command, "--frozen-commit", "a" * 40, "--protocol-sha256", "b" * 64]
        )
        assert parsed.command == command
    help_text = parser.format_help().lower()
    assert "construct-validation" not in help_text
    assert "evaluate-once" not in help_text
