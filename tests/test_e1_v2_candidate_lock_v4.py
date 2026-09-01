from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from ad_diag import e1_v2_candidate_v4 as runner
from ad_diag.e1_v2 import canonical_hash


def protocol() -> dict[str, object]:
    value = runner.load_json(runner.PROTOCOL_PATH)
    assert isinstance(value, dict)
    return value


def object_dict(value: object) -> dict[str, object]:
    assert isinstance(value, dict)
    return value


def metrics(
    recall: float, false_alarms: float = 0.1, delay: float | None = 20
) -> dict[str, object]:
    return {
        "event_recall": recall,
        "events": 50,
        "false_alarms_per_campaign_day": false_alarms,
        "mean_detection_delay_intervals": delay,
        "median_detection_delay_intervals": delay,
        "onset_absolute_error_intervals": delay,
        "p95_detector_latency_ms": 1.0,
    }


def rows(*, all_ineligible: bool = False) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    program = protocol()
    specs = runner.v3.enumerate_candidate_specs(program)
    configs = {str(item["identity"]): item for item in runner.v3.model_configurations(program)}
    for index, spec in enumerate(specs):
        recall = (
            0.2
            if all_ineligible
            else (0.95 if index % runner.EXPECTED_COUNTS[spec.detector] == 0 else 0.2)
        )
        row: dict[str, object] = {
            "identity": spec.identity,
            "detector": spec.detector,
            "parameters": dict(spec.parameters),
            "model_config_id": spec.model_config_id,
            "metrics": metrics(recall),
        }
        if spec.model_config_id is not None:
            row["model_configuration"] = dict(configs[spec.model_config_id])
        result.append(row)
    return result


def test_v4_program_is_canonically_identical_to_v3() -> None:
    amended = protocol()
    parent = runner.load_json(runner.V3_PROTOCOL_PATH)
    assert isinstance(parent, dict)
    assert (
        canonical_hash(amended["corrected_candidate_program"])
        == canonical_hash(parent["corrected_candidate_program"])
        == "8c388ad0a15e0f2ef652954bb18e651554d5c12973527dc7015e33941d7897b8"
    )
    assert (
        canonical_hash(runner.feature_schema(runner.candidate_program(amended)))
        == "7315f55af1d8d4cd8bd0af4836565c54e01f53a2d7442a1f8ab26813b1d3d6c4"
    )


def test_exact_candidate_counts_and_family_coverage() -> None:
    specs = runner.v3.enumerate_candidate_specs(protocol())
    assert len(specs) == 704
    assert {
        family: sum(spec.detector == family for spec in specs) for family in runner.FAMILIES
    } == runner.EXPECTED_COUNTS


def test_family_representatives_cover_exactly_d0_d5() -> None:
    selected = runner.select_family_representatives(rows(), protocol())
    assert set(selected) == set(runner.FAMILIES)
    assert all(
        value["selection_status"] == "eligible_family_champion" for value in selected.values()
    )
    assert all(value["eligible"] is True for value in selected.values())


def test_ineligible_family_representatives_are_preserved_without_gate_relaxation() -> None:
    selected = runner.select_family_representatives(rows(all_ineligible=True), protocol())
    assert all(
        value["selection_status"] == "best_observed_ineligible" for value in selected.values()
    )
    assert all(value["eligible"] is False for value in selected.values())
    assert all(value["failed_gates"] == ["event_recall"] for value in selected.values())


def test_global_primary_uses_only_eligible_family_champions() -> None:
    selected = runner.select_family_representatives(rows(), protocol())
    selected["D0"]["eligible"] = False
    selected["D0"]["selection_status"] = "best_observed_ineligible"
    primary = runner.select_global_primary(selected)
    assert primary["primary_selection_status"] == "eligible_primary_selected"
    choice = primary["selection"]
    assert isinstance(choice, dict)
    assert choice["detector_family"] != "D0"


def test_no_eligible_primary_is_a_completed_explicit_state() -> None:
    selected = runner.select_family_representatives(rows(all_ineligible=True), protocol())
    assert runner.select_global_primary(selected) == {
        "primary_selection_status": "no_eligible_primary",
        "selection": None,
    }


def test_family_and_global_selection_are_order_independent() -> None:
    candidates = rows()
    first = runner.select_family_representatives(candidates, protocol())
    second = runner.select_family_representatives(list(reversed(candidates)), protocol())
    assert first == second
    assert runner.select_global_primary(first) == runner.select_global_primary(second)


def test_schema_rejects_missing_extra_family_and_unknown_root_field() -> None:
    schema = runner.load_json(runner.SCHEMA_PATH)
    assert isinstance(schema, dict)
    fixture = schema_fixture()
    runner.validate_contract_keys(fixture, schema)
    missing = copy.deepcopy(fixture)
    del object_dict(missing["family_selections"])["D5"]
    with pytest.raises(ValueError, match="exactly D0-D5"):
        runner.validate_contract_keys(missing, schema)
    extra = copy.deepcopy(fixture)
    extra_selections = object_dict(extra["family_selections"])
    extra_selections["D6"] = copy.deepcopy(extra_selections["D5"])
    with pytest.raises(ValueError, match="exactly D0-D5"):
        runner.validate_contract_keys(extra, schema)
    unknown = copy.deepcopy(fixture)
    unknown["unknown"] = True
    with pytest.raises(ValueError, match="strict schema"):
        runner.validate_contract_keys(unknown, schema)


def schema_fixture() -> dict[str, object]:
    selected = runner.select_family_representatives(rows(), protocol())
    parent = protocol()["parent_v3"]
    input_value = {
        "role": "train",
        "source": "source.parquet",
        "source_sha256": "1" * 64,
        "rows": 1,
        "campaigns": 1,
        "campaign_ids_sha256": "2" * 64,
        "partition_sha256": "3" * 64,
        "columns": ["campaign_id"],
    }
    binding = {"identity_sha256": "4" * 64, "contract": {}}
    return {
        "kind": "e1_v2_v4_candidate_lock",
        "schema_version": "e1-v2-candidate-lock-v4",
        "lock_identity": "5" * 64,
        "status": "COMPLETE",
        "partial": False,
        "successful_completion": True,
        "created_at": "2026-09-01T00:00:00+00:00",
        "freeze_commit": "a" * 40,
        "parent_v3": parent,
        "protocol_identifier": runner.PROTOCOL_IDENTIFIER,
        "protocol_sha256": "6" * 64,
        "runner_source_sha256": "7" * 64,
        "candidate_lock_schema_sha256": "8" * 64,
        "candidate_program_sha256": "9" * 64,
        "search_space_sha256": "a" * 64,
        "feature_schema_sha256": "b" * 64,
        "train_input": input_value,
        "calibration_input": {**input_value, "role": "calibration"},
        "campaign_isolation": {"campaign_disjoint": True, "overlap": 0},
        "candidate_counts": {"total": 704, "per_family": runner.EXPECTED_COUNTS},
        "compute_budget": binding,
        "acceptance_gates": binding,
        "family_selection_rule": binding,
        "global_selection_rule": binding,
        "family_selections": selected,
        "primary_selection": runner.select_global_primary(selected),
        "fitted_model_artifact_hashes": [
            {
                "path": f"model-{index}",
                "sha256": "c" * 64,
                "model_configuration_id": f"{index:064x}",
                "quantile": ("q10", "q50", "q90")[index % 3],
            }
            for index in range(36)
        ],
        "candidate_metrics_artifact": {
            "kind": "candidate_metrics",
            "path": "metrics.json",
            "sha256": "d" * 64,
            "schema_sha256": None,
            "total_count": 704,
            "per_family_counts": runner.EXPECTED_COUNTS,
        },
        "per_case_evidence_artifact": {
            "kind": "per_case",
            "path": "cases.json",
            "sha256": "e" * 64,
            "schema_sha256": canonical_hash(runner.CASE_EVIDENCE_SCHEMA),
            "total_count": 35200,
            "per_family_counts": {
                family: count * 50 for family, count in runner.EXPECTED_COUNTS.items()
            },
        },
        "cuda": {
            "available": True,
            "device": "cuda:0",
            "name": runner.v3.historical.REQUIRED_GPU,
            "torch": "2.7.1+cu128",
            "cuda": "12.8",
        },
        "lightgbm": {
            "version": "4.7.0",
            "device_type": "cuda",
            "gpu_device_id": 0,
            "num_gpu": 1,
            "num_threads": 4,
            "library_path": "lib_lightgbm.so",
            "library_sha256": runner.v3.historical.EXPECTED_LIGHTGBM_LIBRARY_SHA256,
        },
        "access_attestations": {
            "dev_accessed": False,
            "validation_accessed": False,
            "E10_accessed": False,
            "E11_accessed": False,
        },
        "atomic_completion": {
            "final_lock_published_last": True,
            "all_referenced_artifacts_validated_before_publish": True,
        },
    }


def test_schema_accepts_no_eligible_primary_and_rejects_partial_lock() -> None:
    schema = runner.load_json(runner.SCHEMA_PATH)
    assert isinstance(schema, dict)
    fixture = schema_fixture()
    fixture["family_selections"] = runner.select_family_representatives(
        rows(all_ineligible=True), protocol()
    )
    fixture["primary_selection"] = {
        "primary_selection_status": "no_eligible_primary",
        "selection": None,
    }
    runner.validate_contract_keys(fixture, schema)
    fixture["partial"] = True
    with pytest.raises(ValueError, match="not COMPLETE"):
        runner.validate_lock_payload(fixture, protocol())


def test_hash_bindings_and_d5_non_lightgbm_identity() -> None:
    selected = runner.select_family_representatives(rows(), protocol())
    assert selected["D5"]["model_configuration"] is None
    assert selected["D5"]["seeds"] == []
    for family in runner.GPU_FAMILIES:
        assert selected[family]["model_configuration"] is not None
        seeds = selected[family]["seeds"]
        assert isinstance(seeds, list) and len(seeds) == 1
    manifest = protocol()
    equivalence = object_dict(manifest["program_equivalence"])
    hashes = object_dict(manifest["selection_rule_hashes"])
    rules = object_dict(manifest["selection_rules"])
    assert equivalence["canonical_sha256"] == canonical_hash(
        manifest["corrected_candidate_program"]
    )
    assert hashes["acceptance_gates"] == canonical_hash(manifest["acceptance_gates"])
    assert hashes["family"] == canonical_hash(rules["family"])
    assert hashes["global"] == canonical_hash(rules["global"])


def test_atomic_writer_does_not_publish_on_validation_or_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "candidate_lock.json"
    with pytest.raises(ValueError):
        runner.write_candidate_lock(path, {"status": "RUNNING"}, protocol())
    assert not path.exists()

    monkeypatch.setattr(runner, "validate_lock_payload", lambda *_args: None)

    def interrupted(target: Path, _payload: object) -> None:
        (target.parent / ".partial.json").write_text("partial", encoding="utf-8")
        raise RuntimeError("interrupted")

    monkeypatch.setattr(runner, "atomic_json", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        runner.write_candidate_lock(path, schema_fixture(), protocol())
    assert not path.exists()


def test_restart_reuse_requires_exact_identity_and_hash(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.json"
    artifact.write_text("evidence", encoding="utf-8")
    digest = runner.sha(artifact)
    manifest = {"identity": "run", "status": "COMPLETE", "partial": False}
    assert runner.resume_artifact(manifest, "run", artifact, digest) == "REUSE"
    with pytest.raises(RuntimeError, match="identity"):
        runner.resume_artifact(manifest, "other", artifact, digest)
    with pytest.raises(RuntimeError, match="hash"):
        runner.resume_artifact(manifest, "run", artifact, "0" * 64)
    with pytest.raises(RuntimeError, match="partial"):
        runner.resume_artifact(
            {"identity": "run", "status": "RUNNING", "partial": True},
            "run",
            artifact,
            None,
        )


def test_historical_evidence_and_parent_files_are_preserved() -> None:
    expected = {
        runner.V3_PROTOCOL_PATH: runner.PARENT_PROTOCOL_SHA256,
        runner.V3_RUNNER_PATH: runner.PARENT_RUNNER_SHA256,
        runner.V3_SCHEMA_PATH: runner.PARENT_SCHEMA_SHA256,
        runner.ROOT
        / "artifacts/cache/e1_v2/candidate_lock.json": "33237e8c70e8c367465fb6a39da0a7e128528392c4c13b7286e1f3f24e2cde4e",
        runner.ROOT
        / "artifacts/cache/e1_v2/candidate_metrics.json": "70d7bbdfd27f4dc739b1fb0172b01f4a55e43ab0a64e1cec21c4eff4e54c84a0",
    }
    assert {path: runner.sha(path) for path in expected} == expected


def test_v4_cli_contains_no_validation_command_and_execute_is_not_invoked() -> None:
    help_text = runner._parser().format_help().lower()
    assert "construct-validation" not in help_text
    assert "evaluate-once" not in help_text
    assert not runner.LOCK_PATH.exists()
    assert not runner.METRICS_PATH.exists()
    assert not runner.CASE_EVIDENCE_PATH.exists()


def test_schema_is_json_round_trip_stable() -> None:
    schema = runner.load_json(runner.SCHEMA_PATH)
    assert json.loads(json.dumps(schema, sort_keys=True)) == schema


def test_every_json_schema_object_is_closed() -> None:
    schema = runner.load_json(runner.SCHEMA_PATH)

    def audit(value: object) -> None:
        if isinstance(value, dict):
            if value.get("type") == "object":
                assert value.get("additionalProperties") is False
            for child in value.values():
                audit(child)
        elif isinstance(value, list):
            for child in value:
                audit(child)

    audit(schema)


def complete_lock_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    candidates = rows()
    metrics_path = tmp_path / "metrics.json"
    case_path = tmp_path / "cases.json"
    runner.atomic_json(
        metrics_path,
        {
            "kind": "e1_v2_v4_candidate_metrics",
            "status": "COMPLETE",
            "partial": False,
            "identity": "run",
            "candidates": candidates,
        },
    )
    case_records: list[dict[str, object]] = []
    for candidate in candidates:
        for case_index in range(50):
            case_records.append(
                {
                    "candidate_identity": candidate["identity"],
                    "detector": candidate["detector"],
                    "campaign_id": f"calibration-{case_index:02d}",
                    "fault_family": "UNDERDELIVERY_CALIBRATION",
                    "severity": 0.3,
                    "campaign_archetype": "synthetic",
                    "detected": True,
                    "delay": 20,
                    "onset_absolute_error_intervals": 20,
                    "pre_false_alarms": 0,
                    "pre_days": 7.0,
                    "latency_ms": 1.0,
                }
            )
    runner.atomic_json(
        case_path,
        {
            "kind": "e1_v2_v4_per_case_evidence",
            "status": "COMPLETE",
            "partial": False,
            "identity": "run",
            "schema_sha256": canonical_hash(runner.CASE_EVIDENCE_SCHEMA),
            "records": case_records,
        },
    )
    model_hashes: dict[str, str] = {}
    for configuration in runner.v3.model_configurations(protocol()):
        for quantile in (0.1, 0.5, 0.9):
            relative = (
                Path("models")
                / str(configuration["identity"])
                / f"q{str(quantile).replace('.', '_')}.txt"
            )
            path = tmp_path / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{configuration['identity']}:{quantile}", encoding="utf-8")
            model_hashes[relative.as_posix()] = runner.sha(path)
    parent_protocol = runner.load_json(runner.V3_PROTOCOL_PATH)
    assert isinstance(parent_protocol, dict)
    inputs = object_dict(object_dict(parent_protocol["candidate_runner"])["inputs"])

    def input_identity(role: str) -> dict[str, object]:
        expected = object_dict(inputs[role])
        return {
            "role": role,
            "source": "artifacts/telemetry/normal_twin.parquet",
            "source_sha256": inputs["twin_sha256"],
            "rows": 1,
            "campaigns": expected["campaigns"],
            "campaign_ids_sha256": expected["campaign_ids_sha256"],
            "partition_sha256": "f" * 64,
            "columns": ["campaign_id"],
        }

    amended = protocol()
    return runner.build_lock_payload(
        freeze_commit="a" * 40,
        protocol_sha256=runner.sha(runner.PROTOCOL_PATH),
        protocol=amended,
        rows=candidates,
        model_hashes=model_hashes,
        train_input=input_identity("train"),
        calibration_input=input_identity("calibration"),
        metrics_identity=runner._artifact_identity(
            metrics_path, "candidate_metrics", 704, runner.EXPECTED_COUNTS
        ),
        case_identity=runner._artifact_identity(
            case_path,
            "per_case",
            35_200,
            {family: count * 50 for family, count in runner.EXPECTED_COUNTS.items()},
        ),
        cuda={
            "available": True,
            "device": "cuda:0",
            "name": runner.v3.historical.REQUIRED_GPU,
            "torch": "2.7.1+cu128",
            "cuda": "12.8",
        },
        lightgbm={
            "version": "4.7.0",
            "device_type": "cuda",
            "gpu_device_id": 0,
            "num_gpu": 1,
            "num_threads": 4,
            "library_path": "lib_lightgbm.so",
            "library_sha256": runner.v3.historical.EXPECTED_LIGHTGBM_LIBRARY_SHA256,
        },
    )


def test_complete_lock_replays_metrics_cases_models_and_backend_identities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = complete_lock_fixture(tmp_path, monkeypatch)
    runner.validate_lock_payload(lock, protocol(), "a" * 40)
    wrong_case = copy.deepcopy(lock)
    object_dict(wrong_case["per_case_evidence_artifact"])["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="per_case_evidence_artifact hash"):
        runner.validate_lock_payload(wrong_case, protocol(), "a" * 40)
    wrong_model = copy.deepcopy(lock)
    models = wrong_model["fitted_model_artifact_hashes"]
    assert isinstance(models, list)
    object_dict(models[0])["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="model artifact hash"):
        runner.validate_lock_payload(wrong_model, protocol(), "a" * 40)
    fallback = copy.deepcopy(lock)
    object_dict(fallback["lightgbm"])["device_type"] = "gpu"
    with pytest.raises(ValueError, match="LightGBM identity"):
        runner.validate_lock_payload(fallback, protocol(), "a" * 40)
    overlap = copy.deepcopy(lock)
    object_dict(overlap["campaign_isolation"])["overlap"] = 1
    with pytest.raises(ValueError, match="campaign isolation"):
        runner.validate_lock_payload(overlap, protocol(), "a" * 40)
    accessed = copy.deepcopy(lock)
    object_dict(accessed["access_attestations"])["validation_accessed"] = True
    with pytest.raises(PermissionError, match="prohibited access"):
        runner.validate_lock_payload(accessed, protocol(), "a" * 40)
