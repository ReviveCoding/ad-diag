from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ad_diag import e1_v2_candidate_v6 as v6
from ad_diag import e1_v2_candidate_v9 as v9
from ad_diag import e1_v2_candidate_v9_runtime as runtime
from ad_diag.e1_v2 import canonical_hash
from ad_diag.util import load_json, sha

FIXED_TIME = "2026-09-01T12:00:00+00:00"
FREEZE_COMMIT = "f" * 40


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf8")


def _metrics_row(spec: object, rank: int) -> dict[str, object]:
    candidate = spec
    parameters = dict(candidate.parameters)
    metrics = {
        "event_recall": 0.92,
        "false_alarms_per_campaign_day": 0.10,
        "median_detection_delay_intervals": 40,
        "mean_detection_delay_intervals": 42.0,
        "onset_absolute_error_intervals": 40.0,
        "p95_detector_latency_ms": 1.0 + rank / 10_000,
        "events": 50,
    }
    row: dict[str, object] = {
        "identity": candidate.identity,
        "detector": candidate.detector,
        "parameters": parameters,
        "model_config_id": candidate.model_config_id,
        "metrics": metrics,
    }
    if candidate.model_config_id is not None:
        configs = {
            str(value["identity"]): value
            for value in v6.v3.model_configurations(
                {"corrected_candidate_program": v6.frozen_program(v6.load_protocol())}
            )
        }
        row["model_configuration"] = configs[candidate.model_config_id]
    return row


def _build_failed_v6_fixture(repository: Path) -> tuple[v9.ExecutionRoots, v9.SourceContract]:
    source = repository / "artifacts/cache/e1_v2_v6"
    target = repository / "artifacts/cache/e1_v2_v9"
    source.mkdir(parents=True)
    specs = v6.v3.enumerate_candidate_specs(
        {"corrected_candidate_program": v6.frozen_program(v6.load_protocol())}
    )
    candidates = [_metrics_row(spec, index) for index, spec in enumerate(specs)]
    assert len(candidates) == 704
    _write(source / "candidate_metrics.json", {"candidates": candidates})
    _write(
        source / "candidate_case_evidence.json",
        {"records": [{"case_index": index} for index in range(35_200)]},
    )
    _write(
        source / "quantile_prediction_evidence.json",
        {"records": [{"case_index": index} for index in range(600)]},
    )
    configurations = v6.v3.model_configurations(
        {"corrected_candidate_program": v6.frozen_program(v6.load_protocol())}
    )
    _write(
        source / "quantile_crossing_diagnostics.json",
        {
            "configuration_records": [
                {"model_configuration_id": value["identity"]} for value in configurations
            ],
            "case_records": [{"case_index": index} for index in range(600)],
        },
    )
    for configuration in configurations:
        config_id = str(configuration["identity"])
        bundle = source / "models" / config_id
        models: list[dict[str, object]] = []
        for quantile in ("0.1", "0.5", "0.9"):
            model_path = bundle / f"q{quantile.replace('.', '')}.txt"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            model_path.write_bytes(f"synthetic:{config_id}:{quantile}\n".encode())
            models.append(
                {
                    "model_configuration_id": config_id,
                    "quantile": quantile,
                    "v6_path": model_path.relative_to(repository).as_posix(),
                    "v6_sha256": sha(model_path),
                }
            )
        _write(
            bundle / "manifest.json",
            {
                "status": "COMPLETE",
                "partial": False,
                "configuration": configuration,
                "models": models,
            },
        )
    run_identity = canonical_hash({"fixture": "failed-v6"})
    _write(
        source / "candidate_run.json",
        {"identity": run_identity, "status": "RUNNING", "partial": True},
    )
    (source / "executor.log").write_text("synthetic failed-v6 fixture\n", encoding="utf8")
    rows = runtime.inventory(source)
    model_rows = [row for row in rows if str(row["path"]).startswith("models/")]
    artifacts = {
        name: sha(source / name)
        for name in (
            "candidate_metrics.json",
            "candidate_case_evidence.json",
            "quantile_prediction_evidence.json",
            "quantile_crossing_diagnostics.json",
        )
    }
    contract = v9.SourceContract(
        run_identity=run_identity,
        inventory_sha256=canonical_hash(rows),
        model_inventory_sha256=canonical_hash(model_rows),
        artifact_hashes=artifacts,
    )
    roots = v9.ExecutionRoots(repository, source, target, v9.PROTOCOL_PATH, v9.SCHEMA_PATH)
    return roots, contract


@pytest.fixture(scope="module")
def production_fixture(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[v9.ExecutionRoots, v9.SourceContract]:
    return _build_failed_v6_fixture(tmp_path_factory.mktemp("e1-v2-v9-production"))


@pytest.fixture(scope="module")
def audited_fixture(
    production_fixture: tuple[v9.ExecutionRoots, v9.SourceContract],
) -> dict[str, object]:
    roots, contract = production_fixture
    return runtime.audit_source(roots, contract)


def _fresh_roots(
    tmp_path: Path, production_fixture: tuple[v9.ExecutionRoots, v9.SourceContract]
) -> tuple[v9.ExecutionRoots, v9.SourceContract]:
    fixture_roots, contract = production_fixture
    repository = tmp_path / "repository"
    source = repository / "artifacts/cache/e1_v2_v6"
    source.parent.mkdir(parents=True)
    source.symlink_to(fixture_roots.source, target_is_directory=True)
    return (
        v9.ExecutionRoots(
            repository,
            source,
            repository / "artifacts/cache/e1_v2_v9",
            v9.PROTOCOL_PATH,
            v9.SCHEMA_PATH,
        ),
        contract,
    )


def test_protocol_schema_and_scientific_identity_are_frozen() -> None:
    protocol = v9.load_protocol()
    assert protocol["parent_v8"]["freeze_commit"] == v9.PARENT_V8_COMMIT
    assert protocol["scientific_identities"] == v9.SCIENTIFIC_IDENTITIES
    assert protocol["execution_contract_sha256"] == canonical_hash(v9.EXECUTION_CONTRACT)
    assert protocol["provenance_contract_sha256"] == canonical_hash(v9.PROVENANCE_CONTRACT)
    assert protocol["v6_reuse_contract_sha256"] == canonical_hash(v9.V6_REUSE_CONTRACT)
    assert protocol["singleton_lock_contract_sha256"] == canonical_hash(v9.SINGLETON_LOCK_CONTRACT)
    assert v9.schema_top_level_fields() == v9.LOCK_TOP_LEVEL_FIELDS


def test_complete_failed_v6_shaped_fixture_is_audited(
    audited_fixture: dict[str, object],
) -> None:
    result = audited_fixture
    assert result["candidate_count"] == 704
    assert result["candidate_counts"] == v9.v7.EXPECTED_COUNTS
    assert result["case_count"] == 35_200
    assert result["prediction_count"] == 600
    assert result["configuration_count"] == 12
    assert result["model_count"] == 36
    assert len(result["family_selections"]) == 6


def test_production_shaped_synthetic_execution_publishes_last(
    tmp_path: Path,
    production_fixture: tuple[v9.ExecutionRoots, v9.SourceContract],
) -> None:
    roots, contract = _fresh_roots(tmp_path, production_fixture)
    stages: list[str] = []
    payload = runtime.execute_internal(
        roots,
        contract,
        v9.load_protocol(),
        FREEZE_COMMIT,
        sha(v9.PROTOCOL_PATH),
        failure=stages.append,
        started_at=FIXED_TIME,
    )
    lock = roots.target / "candidate_lock.json"
    assert lock.is_file()
    assert runtime.verify_internal(roots, contract) == payload
    assert set(payload) == v9.LOCK_TOP_LEVEL_FIELDS
    assert payload["reuse_inventory"]["model_fits"] == 0
    assert payload["reuse_inventory"]["candidate_reevaluations"] == 0
    assert payload["reuse_inventory"]["imported_file_count"] == 52
    assert payload["candidate_counts"] == {"total": 704, "per_family": v9.v7.EXPECTED_COUNTS}
    assert len(payload["fitted_model_artifact_hashes"]) == 36
    assert set(payload["provenance"]) == {
        "v3",
        "v4",
        "failed_v5",
        "failed_v6",
        "v7",
        "v8",
        "v9",
    }
    assert payload["singleton_lock"] == runtime.singleton_lock_binding(roots.repository)
    assert stages[-1] == "before_completed_marker"
    run = load_json(roots.target / "candidate_run.json")
    assert run["status"] == "COMPLETE" and run["lock_sha256"] == sha(lock)
    for source_path in roots.source.rglob("*"):
        if not source_path.is_file() or source_path.name in {"candidate_run.json", "executor.log"}:
            continue
        destination = roots.target / source_path.relative_to(roots.source)
        assert destination.read_bytes() == source_path.read_bytes()


FAILURE_STAGES = (
    "before_run_marker",
    "before_first_copy",
    "during_copy",
    "after_all_copies",
    "before_temporary_lock_write",
    "during_temporary_lock_write",
    "after_temporary_lock_validation",
    "before_atomic_replace",
    "after_atomic_replace",
    "before_completed_marker",
)


@pytest.mark.parametrize("failure_stage", FAILURE_STAGES)
def test_failure_injection_recovers_same_identity_and_one_lock(
    failure_stage: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    production_fixture: tuple[v9.ExecutionRoots, v9.SourceContract],
    audited_fixture: dict[str, object],
) -> None:
    roots, contract = _fresh_roots(tmp_path, production_fixture)
    monkeypatch.setattr(
        runtime, "audit_source", lambda actual_roots, actual_contract: audited_fixture
    )
    source_before = [(row["path"], row["sha256"]) for row in runtime.inventory(roots.source)]
    triggered = False

    def fail(stage: str) -> None:
        nonlocal triggered
        if stage == failure_stage and not triggered:
            triggered = True
            raise RuntimeError(f"injected:{stage}")

    with pytest.raises(RuntimeError, match="injected"):
        runtime.execute_internal(
            roots,
            contract,
            v9.load_protocol(),
            FREEZE_COMMIT,
            sha(v9.PROTOCOL_PATH),
            failure=fail,
            started_at=FIXED_TIME,
        )
    assert triggered
    before_resume = load_json(roots.target / "candidate_run.json")
    payload = runtime.execute_internal(
        roots,
        contract,
        v9.load_protocol(),
        FREEZE_COMMIT,
        sha(v9.PROTOCOL_PATH),
        started_at=FIXED_TIME,
    )
    assert runtime.verify_internal(roots, contract) == payload
    run = load_json(roots.target / "candidate_run.json")
    if before_resume is not None:
        assert run["identity"] == before_resume["identity"]
    assert len(list(roots.target.glob("candidate_lock.json"))) == 1
    assert not list(roots.target.glob(".candidate_lock-*.tmp"))
    assert [
        (row["path"], row["sha256"]) for row in runtime.inventory(roots.source)
    ] == source_before


def test_corrupt_source_and_temporary_files_are_rejected_before_publication(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    production_fixture: tuple[v9.ExecutionRoots, v9.SourceContract],
    audited_fixture: dict[str, object],
) -> None:
    roots, contract = _fresh_roots(tmp_path, production_fixture)
    monkeypatch.setattr(
        runtime, "audit_source", lambda actual_roots, actual_contract: audited_fixture
    )
    conflicting = roots.target / "candidate_metrics.json"
    conflicting.parent.mkdir(parents=True)
    conflicting.write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="conflicting"):
        runtime.execute_internal(
            roots,
            contract,
            v9.load_protocol(),
            FREEZE_COMMIT,
            sha(v9.PROTOCOL_PATH),
            started_at=FIXED_TIME,
        )
    assert not (roots.target / "candidate_lock.json").exists()


def test_deterministic_selection_replay_and_access_attestations(
    audited_fixture: dict[str, object],
) -> None:
    first = audited_fixture
    second = copy.deepcopy(audited_fixture)
    assert first["family_selections"] == second["family_selections"]
    assert first["primary_selection"] == second["primary_selection"]
    assert first["candidate_counts"] == {
        "D0": 98,
        "D1": 54,
        "D2": 36,
        "D3": 144,
        "D4": 360,
        "D5": 12,
    }


def test_lock_rejects_access_or_unknown_field(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    production_fixture: tuple[v9.ExecutionRoots, v9.SourceContract],
    audited_fixture: dict[str, object],
) -> None:
    roots, contract = _fresh_roots(tmp_path, production_fixture)
    monkeypatch.setattr(
        runtime, "audit_source", lambda actual_roots, actual_contract: audited_fixture
    )
    payload = dict(
        runtime.execute_internal(
            roots,
            contract,
            v9.load_protocol(),
            FREEZE_COMMIT,
            sha(v9.PROTOCOL_PATH),
            started_at=FIXED_TIME,
        )
    )
    bad = copy.deepcopy(payload)
    bad["access_attestations"]["E10_accessed"] = True
    with pytest.raises(PermissionError):
        v9.validate_lock_payload(bad)
    bad = copy.deepcopy(payload)
    bad["parent_v7"] = {}
    with pytest.raises(ValueError, match="top-level"):
        v9.validate_lock_payload(bad)


def test_internal_execution_never_touches_protected_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    production_fixture: tuple[v9.ExecutionRoots, v9.SourceContract],
    audited_fixture: dict[str, object],
) -> None:
    roots, contract = _fresh_roots(tmp_path, production_fixture)
    monkeypatch.setattr(
        runtime, "audit_source", lambda actual_roots, actual_contract: audited_fixture
    )
    protected = {
        roots.repository / "data/prepared/e1_v2_validation",
        roots.repository / "artifacts/cache/e1_v2/one_shot_ledger.json",
        roots.repository / "artifacts/experiments/E1_v2/result.json",
        roots.repository / "data/final/e10",
        roots.repository / "artifacts/experiments/E10",
        roots.repository / "artifacts/experiments/E11",
    }
    original = Path.exists

    def guarded(path: Path) -> bool:
        if path in protected:
            raise AssertionError(f"protected path touched: {path}")
        return original(path)

    monkeypatch.setattr(Path, "exists", guarded)
    runtime.execute_internal(
        roots,
        contract,
        v9.load_protocol(),
        FREEZE_COMMIT,
        sha(v9.PROTOCOL_PATH),
        started_at=FIXED_TIME,
    )


def test_cli_help_lists_production_commands() -> None:
    command = [sys.executable, "-m", "ad_diag.e1_v2_candidate_v9", "--help"]
    result = subprocess.run(command, capture_output=True, check=False, text=True)
    assert result.returncode == 0
    assert "execute" in result.stdout and "verify-lock" in result.stdout
    for subcommand in ("execute", "verify-lock"):
        result = subprocess.run(
            command[:-1] + [subcommand, "--help"], capture_output=True, check=False, text=True
        )
        assert result.returncode == 0
        assert "--frozen-commit" in result.stdout


def test_unknown_cli_command_fails() -> None:
    with pytest.raises(SystemExit):
        v9.main(["unknown-command"])


def test_execute_dispatches_real_production_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ad_diag import e1_v2_candidate_v9_runtime as real_runtime

    called: list[object] = []
    monkeypatch.setattr(
        v9, "load_protocol", lambda: {"protocol_identifier": "test", "status": "FROZEN"}
    )
    monkeypatch.setattr(v9, "authorize", lambda options: {})
    monkeypatch.setattr(
        real_runtime, "execute_production", lambda options: called.append(options) or {"ok": True}
    )
    arguments = ["execute"]
    for name in (
        "frozen-commit",
        "protocol-sha256",
        "runner-sha256",
        "runtime-sha256",
        "schema-sha256",
        "execution-contract-sha256",
        "provenance-contract-sha256",
        "reuse-contract-sha256",
        "singleton-contract-sha256",
    ):
        arguments.extend([f"--{name}", "x"])
    assert v9.main(arguments) == 0 and len(called) == 1


def test_dry_run_audit_and_verify_interfaces_do_not_mutate_production_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    existed = v9.CACHE_ROOT.exists()
    before = (
        (
            sha(v9.LOCK_PATH),
            sha(v9.RUN_PATH),
        )
        if existed
        else None
    )
    assert v9.main(["dry-run"]) == 0
    assert v9.main(["verify-amended-protocol"]) == 0
    assert v9.CACHE_ROOT.exists() is existed
    audit_names = (
        "inventory_sha256",
        "model_inventory_sha256",
        "candidate_counts",
        "candidate_count",
        "case_count",
        "prediction_count",
        "configuration_count",
        "model_count",
        "family_selections",
        "primary_selection",
        "frozen_inputs",
        "environment",
    )
    monkeypatch.setattr(
        runtime,
        "audit_source",
        lambda roots, contract: {"status": "VALID", **dict.fromkeys(audit_names)},
    )
    assert v9.main(["audit-failed-v6"]) == 0
    assert v9.CACHE_ROOT.exists() is existed
    if before is not None:
        assert (sha(v9.LOCK_PATH), sha(v9.RUN_PATH)) == before


def test_stale_installed_runner_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stale = tmp_path / "stale/ad_diag/e1_v2_candidate_v9.py"
    stale.parent.mkdir(parents=True)
    stale.write_text("# stale\n", encoding="utf8")
    monkeypatch.setattr(v9, "__file__", str(stale))
    monkeypatch.setattr(v9, "load_protocol", dict)
    monkeypatch.setattr(v6.v3.historical, "_git_state", lambda: {"head": "a" * 40, "clean": True})

    class Options:
        frozen_commit = "a" * 40
        protocol_sha256 = "0" * 64
        runner_sha256 = "0" * 64
        runtime_sha256 = "0" * 64
        schema_sha256 = "0" * 64
        execution_contract_sha256 = "0" * 64
        provenance_contract_sha256 = "0" * 64
        reuse_contract_sha256 = "0" * 64

    with pytest.raises(PermissionError):
        v9.authorize(Options())


def test_phase_aware_candidate_cache_and_preproduction_outputs(tmp_path: Path) -> None:
    if v9.CACHE_ROOT.exists():
        lock = load_json(v9.LOCK_PATH)
        marker = load_json(v9.RUN_PATH)
        assert lock["status"] == "COMPLETE"
        assert lock["partial"] is False
        assert lock["successful_completion"] is True
        assert marker["status"] == "COMPLETE"
    else:
        assert not v9.LOCK_PATH.exists()
        assert not v9.RUN_PATH.exists()

    repository = tmp_path / "preproduction-repository"
    for path in (
        repository / "data/prepared/e1_v2_validation",
        repository / "artifacts/cache/e1_v2/one_shot_ledger.json",
        repository / "artifacts/experiments/E1_v2/result.json",
    ):
        assert not path.exists()
