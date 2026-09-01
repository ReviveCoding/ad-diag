from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from ad_diag import e1_v2_candidate_v6 as v6
from ad_diag import e1_v2_candidate_v8 as v8
from ad_diag.e1_v2 import canonical_hash
from ad_diag.util import atomic_json, load_json, now, sha

FailureHook = Callable[[str], None]


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be an object")
    return value


def _sequence(value: object, name: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be an array")
    return value


def inventory(root: Path) -> list[dict[str, object]]:
    return [
        {
            "path": path.relative_to(root).as_posix(),
            "sha256": sha(path),
            "size": path.stat().st_size,
        }
        for path in sorted(root.rglob("*"))
        if path.is_file()
    ]


def _artifact(root: Path, name: str) -> Mapping[str, object]:
    return _mapping(load_json(root / name), name)


def audit_source(roots: v8.ExecutionRoots, contract: v8.SourceContract) -> dict[str, object]:
    rows = inventory(roots.source)
    if len(rows) != contract.file_count or canonical_hash(rows) != contract.inventory_sha256:
        raise ValueError("failed-v6 complete inventory mismatch")
    if any(str(row["path"]).endswith(".tmp") for row in rows):
        raise ValueError("failed-v6 source contains a temporary file")
    if (roots.source / "candidate_lock.json").exists():
        raise ValueError("failed-v6 source unexpectedly contains a lock")
    run = _artifact(roots.source, "candidate_run.json")
    if (
        run.get("identity") != contract.run_identity
        or run.get("status") != "RUNNING"
        or run.get("partial") is not True
    ):
        raise ValueError("failed-v6 run identity/state mismatch")
    for name, digest in contract.artifact_hashes.items():
        path = roots.source / name
        if not path.is_file() or sha(path) != digest:
            raise ValueError(f"failed-v6 artifact mismatch: {name}")

    metrics = _artifact(roots.source, "candidate_metrics.json")
    candidates = [
        _mapping(value, "candidate") for value in _sequence(metrics["candidates"], "candidates")
    ]
    counts = Counter(str(row.get("detector")) for row in candidates)
    if len(candidates) != 704 or dict(counts) != v8.v7.EXPECTED_COUNTS:
        raise ValueError("failed-v6 candidate counts mismatch")
    expected_specs = {
        spec.identity: spec
        for spec in v6.v3.enumerate_candidate_specs(
            {"corrected_candidate_program": v6.frozen_program(v6.load_protocol())}
        )
    }
    for row in candidates:
        identity = str(row.get("identity"))
        spec = expected_specs.get(identity)
        if (
            spec is None
            or row.get("detector") != spec.detector
            or row.get("parameters") != dict(spec.parameters)
            or row.get("model_config_id") != spec.model_config_id
        ):
            raise ValueError("failed-v6 candidate specification mismatch")

    case_records = _sequence(
        _artifact(roots.source, "candidate_case_evidence.json")["records"], "case records"
    )
    prediction_records = _sequence(
        _artifact(roots.source, "quantile_prediction_evidence.json")["records"],
        "prediction records",
    )
    crossing = _artifact(roots.source, "quantile_crossing_diagnostics.json")
    if len(case_records) != 35_200 or len(prediction_records) != 600:
        raise ValueError("failed-v6 evidence count mismatch")
    if (
        len(_sequence(crossing["configuration_records"], "configuration records")) != 12
        or len(_sequence(crossing["case_records"], "crossing cases")) != 600
    ):
        raise ValueError("failed-v6 crossing evidence mismatch")

    model_rows = [row for row in rows if str(row["path"]).startswith("models/")]
    model_files = [row for row in model_rows if str(row["path"]).endswith(".txt")]
    manifests = [row for row in model_rows if str(row["path"]).endswith("manifest.json")]
    if (
        len(model_files) != contract.model_file_count
        or len(manifests) != 12
        or canonical_hash(model_rows) != contract.model_inventory_sha256
    ):
        raise ValueError("failed-v6 model inventory mismatch")
    configurations = {
        str(config["identity"]): config
        for config in v6.v3.model_configurations(
            {"corrected_candidate_program": v6.frozen_program(v6.load_protocol())}
        )
    }
    bindings: list[dict[str, object]] = []
    for manifest_row in manifests:
        manifest = _artifact(roots.source, str(manifest_row["path"]))
        configuration = _mapping(manifest["configuration"], "model configuration")
        config_id = str(configuration.get("identity"))
        if (
            configurations.get(config_id) != configuration
            or manifest.get("status") != "COMPLETE"
            or manifest.get("partial") is not False
        ):
            raise ValueError("failed-v6 model configuration mismatch")
        models = _sequence(manifest["models"], "models")
        if len(models) != 3:
            raise ValueError("failed-v6 model bundle cardinality mismatch")
        for item in models:
            model = _mapping(item, "model")
            source_path = roots.repository / str(model["v6_path"])
            if not source_path.is_file() or sha(source_path) != model.get("v6_sha256"):
                raise ValueError("failed-v6 individual model hash mismatch")
            bindings.append(dict(model))
    if len(bindings) != 36:
        raise ValueError("failed-v6 model binding count mismatch")

    v6_protocol = v6.load_protocol()
    family, primary = v6.diagnostics_are_selection_inert(candidates, v6_protocol)
    frozen = _mapping(v6_protocol["frozen_inputs"], "frozen inputs")
    if frozen != v6.EXPECTED_FROZEN_INPUTS or frozen.get("campaign_overlap") != 0:
        raise ValueError("failed-v6 train/calibration isolation mismatch")
    environment = _mapping(
        _mapping(v6_protocol["cache_reuse"], "cache reuse")["source_environment"], "environment"
    )
    expected_environment = {
        "gpu": "NVIDIA GeForce RTX 4090 Laptop GPU",
        "cuda": "12.8",
        "nccl": "2.26.2",
        "lightgbm_version": "4.7.0",
        "lightgbm_library_sha256": "301c2199de0bc2d5e40dfd45bcdeb0241ff3a7c32a26dccc8835d368b4e42cb9",
        "device_type": "cuda",
        "gpu_device_id": 0,
        "num_gpu": 1,
    }
    if dict(environment) != expected_environment:
        raise ValueError("failed-v6 CUDA/LightGBM provenance mismatch")
    return {
        "status": "VALID",
        "inventory": rows,
        "inventory_sha256": canonical_hash(rows),
        "model_inventory_sha256": canonical_hash(model_rows),
        "candidate_counts": dict(counts),
        "candidate_count": len(candidates),
        "case_count": len(case_records),
        "prediction_count": len(prediction_records),
        "configuration_count": len(manifests),
        "model_count": len(bindings),
        "model_bindings": bindings,
        "family_selections": family,
        "primary_selection": primary,
        "frozen_inputs": dict(frozen),
        "environment": dict(environment),
        "candidates": candidates,
    }


def _relative(path: Path, repository: Path) -> str:
    return path.relative_to(repository).as_posix()


def _copy_one(source: Path, destination: Path, expected: str) -> str:
    if destination.exists():
        if destination.is_file() and sha(destination) == expected:
            return "REUSED_VALIDATED_V8_COPY"
        raise RuntimeError("conflicting v8 imported artifact")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.import.tmp")
    if temporary.exists():
        if not temporary.is_file() or sha(temporary) != expected:
            temporary.unlink()
        else:
            os.replace(temporary, destination)
            return "RECOVERED_VALIDATED_TEMPORARY_COPY"
    shutil.copyfile(source, temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    if sha(temporary) != expected:
        raise RuntimeError("v6-to-v8 copy hash mismatch")
    os.replace(temporary, destination)
    return "IMPORTED_V6_BYTE_COPY"


def _input_payloads(frozen: Mapping[str, object]) -> tuple[dict[str, object], dict[str, object]]:
    common = {
        "source": "artifacts/telemetry/normal_twin.parquet",
        "source_sha256": frozen["source_sha256"],
    }
    train = {
        **common,
        "role": "train",
        "rows": 806_400,
        "campaigns": 300,
        "partition_sha256": frozen["train_partition_sha256"],
        "campaign_ids_sha256": frozen["train_campaign_ids_sha256"],
    }
    calibration = {
        **common,
        "role": "calibration",
        "rows": 134_400,
        "campaigns": 50,
        "partition_sha256": frozen["calibration_partition_sha256"],
        "campaign_ids_sha256": frozen["calibration_campaign_ids_sha256"],
    }
    return train, calibration


def _artifact_binding(path: Path, roots: v8.ExecutionRoots, count: int) -> dict[str, object]:
    return {"path": _relative(path, roots.repository), "sha256": sha(path), "total_count": count}


def _provenance(
    protocol: Mapping[str, object],
    freeze_commit: str,
    run_identity: str,
    imported_inventory_sha256: str,
) -> dict[str, object]:
    nodes = _mapping(protocol["provenance_nodes"], "provenance nodes")
    result: dict[str, object] = {name: dict(_mapping(value, name)) for name, value in nodes.items()}
    result["v8"] = {
        "identity": "v8",
        "freeze_commit": freeze_commit,
        "protocol_sha256": sha(v8.PROTOCOL_PATH),
        "runner_sha256": sha(Path(v8.__file__)),
        "runtime_sha256": sha(Path(__file__)),
        "schema_sha256": sha(v8.SCHEMA_PATH),
        "run_identity": run_identity,
        "inventory_sha256": imported_inventory_sha256,
    }
    return result


def build_lock_payload(
    roots: v8.ExecutionRoots,
    protocol: Mapping[str, object],
    audit: Mapping[str, object],
    freeze_commit: str,
    protocol_sha256: str,
    run_identity: str,
    started_at: str,
    imported: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    v6_protocol = v6.load_protocol()
    frozen = _mapping(audit["frozen_inputs"], "frozen inputs")
    train, calibration = _input_payloads(frozen)
    model_bindings = []
    for item in _sequence(audit["model_bindings"], "model bindings"):
        source = _mapping(item, "model binding")
        source_rel = str(source["v6_path"])
        destination = roots.target / Path(source_rel).relative_to("artifacts/cache/e1_v2_v6")
        model_bindings.append(
            {
                "model_configuration_id": source["model_configuration_id"],
                "quantile": source["quantile"],
                "path": _relative(destination, roots.repository),
                "sha256": sha(destination),
                "v6_source_path": source_rel,
                "v6_source_sha256": source["v6_sha256"],
                "reuse_status": "VALIDATED_V6_BYTE_COPY",
            }
        )
    artifacts = {
        "candidate_metrics_artifact": _artifact_binding(
            roots.target / "candidate_metrics.json", roots, 704
        ),
        "per_case_evidence_artifact": _artifact_binding(
            roots.target / "candidate_case_evidence.json", roots, 35_200
        ),
        "quantile_prediction_evidence_artifact": _artifact_binding(
            roots.target / "quantile_prediction_evidence.json", roots, 600
        ),
        "crossing_diagnostics_artifact": _artifact_binding(
            roots.target / "quantile_crossing_diagnostics.json", roots, 612
        ),
    }
    environment = _mapping(audit["environment"], "environment")
    payload: dict[str, object] = {
        "kind": "e1_v2_v8_candidate_lock",
        "schema_version": "e1-v2-candidate-lock-v8",
        "lock_identity": canonical_hash(
            {
                "run_identity": run_identity,
                "family": audit["family_selections"],
                "primary": audit["primary_selection"],
            }
        ),
        "status": "COMPLETE",
        "partial": False,
        "successful_completion": True,
        "created_at": started_at,
        "freeze_commit": freeze_commit,
        "protocol_identifier": v8.PROTOCOL_IDENTIFIER,
        "protocol_sha256": protocol_sha256,
        "runner_source_sha256": sha(Path(v8.__file__)),
        "runtime_source_sha256": sha(Path(__file__)),
        "candidate_lock_schema_sha256": sha(roots.schema),
        "execution_contract_sha256": canonical_hash(v8.EXECUTION_CONTRACT),
        "provenance_contract_sha256": canonical_hash(v8.PROVENANCE_CONTRACT),
        "v6_reuse_contract_sha256": canonical_hash(v8.V6_REUSE_CONTRACT),
        "provenance": _provenance(protocol, freeze_commit, run_identity, canonical_hash(imported)),
        "train_input": train,
        "calibration_input": calibration,
        "campaign_isolation": {"campaign_disjoint": True, "overlap": 0},
        "candidate_counts": {
            "total": 704,
            "per_family": dict(_mapping(audit["candidate_counts"], "candidate counts")),
        },
        "compute_budget": v6.frozen_program(v6_protocol)["compute_budget"],
        "acceptance_gates": v6_protocol["acceptance_gates"],
        "family_selection_rule": _mapping(v6_protocol["selection_rules"], "rules")["family"],
        "global_selection_rule": _mapping(v6_protocol["selection_rules"], "rules")["global"],
        "family_selections": audit["family_selections"],
        "primary_selection": audit["primary_selection"],
        "model_training_search_space_sha256": v8.SCIENTIFIC_IDENTITIES[
            "model_training_search_space_sha256"
        ],
        "detector_evaluation_program_sha256": v8.SCIENTIFIC_IDENTITIES[
            "detector_evaluation_program_sha256"
        ],
        "candidate_program_sha256": v8.SCIENTIFIC_IDENTITIES["candidate_program_sha256"],
        "feature_schema_sha256": v8.SCIENTIFIC_IDENTITIES["feature_schema_sha256"],
        "quantile_crossing_policy": v6.QUANTILE_CROSSING_POLICY,
        "quantile_trajectory_contract": v6.QUANTILE_TRAJECTORY_CONTRACT,
        "fitted_model_artifact_hashes": model_bindings,
        **artifacts,
        "reuse_inventory": {
            "source_inventory_sha256": audit["inventory_sha256"],
            "source_model_inventory_sha256": audit["model_inventory_sha256"],
            "imported_file_count": len(imported),
            "import_records_sha256": canonical_hash(imported),
            "model_fits": 0,
            "candidate_reevaluations": 0,
        },
        "cuda": {
            "available": True,
            "device": "cuda:0",
            "name": environment["gpu"],
            "runtime": environment["cuda"],
            "nccl": environment["nccl"],
        },
        "lightgbm": {
            "version": environment["lightgbm_version"],
            "device_type": environment["device_type"],
            "gpu_device_id": environment["gpu_device_id"],
            "num_gpu": environment["num_gpu"],
            "library_sha256": environment["lightgbm_library_sha256"],
        },
        "access_attestations": {
            "dev_accessed": False,
            "validation_accessed": False,
            "E10_accessed": False,
            "E11_accessed": False,
        },
        "atomic_completion": {
            "lock_published_last": True,
            "temporary_lock_validated": True,
            "referenced_artifacts_validated": True,
        },
    }
    return payload


def _write_temp_lock(path: Path, payload: Mapping[str, object], failure: FailureHook) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".candidate_lock-", suffix=".tmp")
    temporary = Path(name)
    content = json.dumps(payload, indent=2, sort_keys=True).encode()
    midpoint = len(content) // 2
    with os.fdopen(fd, "wb") as handle:
        handle.write(content[:midpoint])
        handle.flush()
        os.fsync(handle.fileno())
        failure("during_temporary_lock_write")
        handle.write(content[midpoint:])
        handle.flush()
        os.fsync(handle.fileno())
    return temporary


def execute_internal(
    roots: v8.ExecutionRoots,
    contract: v8.SourceContract,
    protocol: Mapping[str, object],
    freeze_commit: str,
    protocol_sha256: str,
    *,
    failure: FailureHook | None = None,
    started_at: str | None = None,
) -> Mapping[str, object]:
    fail = failure or (lambda stage: None)
    audit = audit_source(roots, contract)
    run_identity = canonical_hash(
        {
            "freeze_commit": freeze_commit,
            "protocol_sha256": protocol_sha256,
            "source_inventory_sha256": audit["inventory_sha256"],
            "execution_contract_sha256": canonical_hash(v8.EXECUTION_CONTRACT),
        }
    )
    source_rows = _sequence(audit["inventory"], "inventory")
    permitted = [
        row
        for row in source_rows
        if str(_mapping(row, "inventory row")["path"]) not in {"candidate_run.json", "executor.log"}
    ]
    permitted_paths = {str(_mapping(row, "inventory row")["path"]) for row in permitted}
    import_temporaries = {
        (Path(relative).parent / f".{Path(relative).name}.import.tmp").as_posix()
        for relative in permitted_paths
    }
    existing_target_paths = {str(row["path"]) for row in inventory(roots.target)}
    unexpected = (
        existing_target_paths
        - permitted_paths
        - import_temporaries
        - {
            "candidate_run.json",
            "candidate_lock.json",
        }
    )
    unexpected = {
        path
        for path in unexpected
        if not (path.startswith(".candidate_lock-") and path.endswith(".tmp"))
    }
    if unexpected:
        raise RuntimeError(f"conflicting v8 cache files: {sorted(unexpected)}")
    fail("before_run_marker")
    run_path = roots.target / "candidate_run.json"
    existing_run = load_json(run_path)
    if existing_run is None:
        atomic_json(
            run_path,
            {
                "kind": "e1_v2_v8_candidate_run",
                "status": "RUNNING",
                "partial": True,
                "identity": run_identity,
                "started_at": started_at or now(),
            },
        )
        run = _mapping(load_json(run_path), "run marker")
    else:
        run = _mapping(existing_run, "run marker")
        if run.get("identity") != run_identity or run.get("status") not in {"RUNNING", "COMPLETE"}:
            raise RuntimeError("conflicting v8 run identity")
        if run.get("status") == "COMPLETE" and not (roots.target / "candidate_lock.json").is_file():
            raise RuntimeError("completed v8 run marker has no immutable lock")
    imported: list[dict[str, object]] = []
    fail("before_first_copy")
    for index, item in enumerate(permitted):
        row = _mapping(item, "inventory row")
        relative = Path(str(row["path"]))
        source = roots.source / relative
        destination = roots.target / relative
        _copy_one(source, destination, str(row["sha256"]))
        imported.append(
            {
                "path": relative.as_posix(),
                "sha256": row["sha256"],
                "size": row["size"],
                "status": "VALIDATED_V6_BYTE_COPY",
            }
        )
        if index == 0:
            fail("during_copy")
    fail("after_all_copies")
    imported_artifacts_valid = True
    for item in permitted:
        row = _mapping(item, "permitted inventory row")
        if sha(roots.target / str(row["path"])) != row["sha256"]:
            imported_artifacts_valid = False
            break
    if not imported_artifacts_valid:
        raise RuntimeError("v8 imported artifact validation failed")

    expected = build_lock_payload(
        roots,
        protocol,
        audit,
        freeze_commit,
        protocol_sha256,
        run_identity,
        str(run["started_at"]),
        imported,
    )
    v8.validate_lock_payload(expected, roots.schema)
    lock_path = roots.target / "candidate_lock.json"
    if lock_path.exists():
        actual = _mapping(load_json(lock_path), "existing v8 lock")
        if actual != expected:
            raise RuntimeError("existing v8 lock differs from deterministic expected lock")
    else:
        fail("before_temporary_lock_write")
        temporary_candidates = sorted(roots.target.glob(".candidate_lock-*.tmp"))
        if len(temporary_candidates) > 1:
            raise RuntimeError("multiple interrupted v8 lock temporaries")
        if temporary_candidates:
            temporary = temporary_candidates[0]
            try:
                recovered = _mapping(load_json(temporary), "interrupted temporary v8 lock")
                v8.validate_lock_payload(recovered, roots.schema)
                if recovered != expected:
                    raise RuntimeError("interrupted v8 lock differs from expected lock")
            except Exception:
                temporary.unlink()
                temporary = _write_temp_lock(lock_path, expected, fail)
        else:
            temporary = _write_temp_lock(lock_path, expected, fail)
        actual_temp = _mapping(load_json(temporary), "temporary v8 lock")
        v8.validate_lock_payload(actual_temp, roots.schema)
        if actual_temp != expected:
            raise RuntimeError("temporary v8 lock is not deterministic")
        fail("after_temporary_lock_validation")
        fail("before_atomic_replace")
        os.replace(temporary, lock_path)
        fail("after_atomic_replace")
    final = _mapping(load_json(lock_path), "published v8 lock")
    v8.validate_lock_payload(final, roots.schema)
    if final != expected:
        raise RuntimeError("published v8 lock differs from deterministic expected lock")
    fail("before_completed_marker")
    atomic_json(
        run_path,
        {
            "kind": "e1_v2_v8_candidate_run",
            "status": "COMPLETE",
            "partial": False,
            "identity": run_identity,
            "started_at": run["started_at"],
            "completed_at": now(),
            "lock_sha256": sha(lock_path),
        },
    )
    return final


def _production_protected_guard(roots: v8.ExecutionRoots) -> None:
    exact_forbidden_outputs = (
        roots.repository / "data/prepared/e1_v2_validation",
        roots.repository / "artifacts/cache/e1_v2/one_shot_ledger.json",
        roots.repository / "artifacts/experiments/E1_v2/result.json",
        roots.repository / "data/final/e10",
        roots.repository / "artifacts/experiments/E10",
        roots.repository / "artifacts/experiments/E11",
    )
    if any(path.exists() for path in exact_forbidden_outputs):
        raise PermissionError("protected or one-shot output exists; v8 execution refused")


def _no_duplicate_production_executor() -> None:
    import psutil

    current = os.getpid()
    for process in psutil.process_iter(["pid", "cmdline", "cwd"]):
        try:
            if process.info["pid"] == current:
                continue
            command = " ".join(process.info.get("cmdline") or [])
            if (
                "ad_diag.e1_v2_candidate_v8" in command
                and "execute" in command
                and process.info.get("cwd") == str(v8.ROOT)
            ):
                raise RuntimeError("another repository-owned v8 executor is active")
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue


def execute_production(options: argparse.Namespace) -> Mapping[str, object]:
    _production_protected_guard(v8.PRODUCTION_ROOTS)
    _no_duplicate_production_executor()
    return execute_internal(
        v8.PRODUCTION_ROOTS,
        v8.production_source_contract(),
        v8.load_protocol(),
        str(options.frozen_commit),
        str(options.protocol_sha256),
    )


def verify_internal(roots: v8.ExecutionRoots, contract: v8.SourceContract) -> Mapping[str, object]:
    audit = audit_source(roots, contract)
    lock = _mapping(load_json(roots.target / "candidate_lock.json"), "v8 lock")
    v8.validate_lock_payload(lock, roots.schema)
    reuse = _mapping(lock["reuse_inventory"], "reuse inventory")
    if reuse.get("imported_file_count") != 52:
        raise ValueError("v8 imported-file count mismatch")
    for item in _sequence(audit["inventory"], "inventory"):
        row = _mapping(item, "inventory row")
        if str(row["path"]) in {"candidate_run.json", "executor.log"}:
            continue
        destination = roots.target / str(row["path"])
        if not destination.is_file() or sha(destination) != row["sha256"]:
            raise ValueError("v8 imported artifact mismatch")
    run = _mapping(load_json(roots.target / "candidate_run.json"), "v8 run marker")
    if (
        run.get("status") != "COMPLETE"
        or run.get("partial") is not False
        or run.get("lock_sha256") != sha(roots.target / "candidate_lock.json")
    ):
        raise ValueError("v8 completed run marker mismatch")
    return lock


def verify_production_lock(options: argparse.Namespace) -> Mapping[str, object]:
    return verify_internal(v8.PRODUCTION_ROOTS, v8.production_source_contract())
