from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ad_diag import e1_v2_candidate_v6 as v6
from ad_diag import e1_v2_candidate_v7 as v7
from ad_diag.e1_v2 import canonical_hash
from ad_diag.util import load_json, sha

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = ROOT / "artifacts/manifests/e1_v2_preregistration_v9.json"
SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_candidate_lock_schema_v9.json"
CACHE_ROOT = ROOT / "artifacts/cache/e1_v2_v9"
SOURCE_ROOT = ROOT / "artifacts/cache/e1_v2_v6"
LOCK_PATH = CACHE_ROOT / "candidate_lock.json"
RUN_PATH = CACHE_ROOT / "candidate_run.json"

PROTOCOL_IDENTIFIER = "ad-diag-e1-v2-v9-advisory-singleton-amendment"
PROTOCOL_VERSION = "e1-v2-preregistration-v9"
PARENT_V8_COMMIT = "54c255d81c795ca6877c4c85ee121371d0b891af"
PARENT_V8_IDENTITIES = {
    "protocol_sha256": "49291ef6119b3806df3984e63d7a01e6646954667d9dc4001eb65b31be349283",
    "runner_sha256": "c44199d1d8ee04df29872e49714127f8b1db6ea75bf8c527e950e68413e04cb1",
    "runtime_sha256": "edc469e06afb68f60fd4a779043de8f1505362eb45dbba5d0cadea99781b4ace",
    "schema_sha256": "1357864c5979077deea5359c1e13419a309c70e29f0b0663b4950b7090c30ecf",
    "execution_contract_sha256": "17a57b4fc9ac239276236632a7d10443bc1c74ec95c9eda26fac11095a018161",
    "provenance_contract_sha256": "a2c9406a96bb7178b3d4b2ee35487ff41578ccd222db1e260ff0fe05327dce56",
}

SCIENTIFIC_IDENTITIES = {
    "model_training_search_space_sha256": "7388a95ce3e4ce11e65e72e07a0c72b933d6e3b50f13978b111082ac808951c9",
    "detector_evaluation_program_sha256": "d4489525da789db1e0806a88679c2f2e3cda504511a16077812fbd2379e3e08f",
    "candidate_program_sha256": "069cd1cde41523ab70e16ceaf4ecb228067b381bfad2b20d0e9c4e7a1aa0450b",
    "feature_schema_sha256": "7315f55af1d8d4cd8bd0af4836565c54e01f53a2d7442a1f8ab26813b1d3d6c4",
    "acceptance_gate_sha256": "3d77b122ec526e40f5a31f15af201a48f13f9010b0a37c9264260945dfa654b6",
    "family_selection_rule_sha256": "a5f510217874b9c82f49a2e0683ae6d22bf2d707ffb77d9628770757e9301837",
    "global_selection_rule_sha256": "faed4b04985d68396a237f0aca3c8867c60b641cddd3ad17ac2357ab7a3b0435",
}

EXECUTION_CONTRACT = {
    "identifier": "e1-v2-v9-atomic-import-publication-with-flock-v1",
    "source": "failed-v6 validated non-lock evidence",
    "copy_policy": "same-filesystem temporary copy, fsync, SHA-256 validation, atomic replace",
    "selection_policy": "deterministic replay only; no scientific metric recomputation",
    "publication_order": ["run_running", "imports", "lock_temp", "lock_replace", "run_complete"],
    "resume": "same deterministic run identity; validate or reject every cached byte",
    "fitting_permitted_when_source_valid": False,
    "reevaluation_permitted_when_source_valid": False,
    "singleton": "nonblocking WSL/Linux fcntl.flock held across all production mutation",
}

LOCK_LOCATION_DERIVATION = {
    "identifier": "e1-v2-v9-linux-tmp-lock-location-v1",
    "directory": "/tmp",
    "digest": "sha256 canonical JSON of canonical repository path and executor identity",
    "filename": "ad-diag-e1-v2-v9-<first-32-hex>.lock",
}

SINGLETON_LOCK_CONTRACT = {
    "identifier": "e1-v2-v9-fcntl-singleton-v1",
    "platform": "WSL/Linux",
    "primitive": "fcntl.flock(LOCK_EX|LOCK_NB)",
    "authority": "OS advisory lock; command-line scanning is not authoritative and is unused",
    "lifetime": "acquired before production mutation and held through success/failure cleanup",
    "abrupt_exit": "kernel releases lock when the process file descriptor closes",
    "stale_path": "regular stale pathname without an active advisory lock is reusable",
    "open_policy": "O_RDWR|O_CREAT|O_CLOEXEC|O_NONBLOCK|O_NOFOLLOW when available",
    "object_policy": "regular file owned by current uid with link count one; otherwise fail closed",
    "metadata": ["pid", "process_start_identity", "repository_identity", "runner_identity"],
    "signals": "no signals are used to probe ownership",
    "location_derivation_sha256": canonical_hash(LOCK_LOCATION_DERIVATION),
}

PROTECTED_OUTPUT_POLICY = {
    "identifier": "e1-v2-v9-protected-output-policy-v1",
    "predicate": "Path.exists on exact repository-relative paths only",
    "paths": [
        "data/prepared/e1_v2_validation",
        "artifacts/cache/e1_v2/one_shot_ledger.json",
        "artifacts/experiments/E1_v2/result.json",
        "data/final/e10",
        "artifacts/experiments/E10",
        "artifacts/experiments/E11",
    ],
    "action": "fail before artifact import or publication when any path exists",
}

PROVENANCE_CONTRACT = {
    "identifier": "e1-v2-v9-explicit-provenance-v1",
    "nodes": ["v3", "v4", "failed_v5", "failed_v6", "v7", "v8", "v9"],
    "top_level_parent_aliases_permitted": False,
}

V6_REUSE_CONTRACT = {
    **v7.V6_REUSE_CONTRACT,
    "source_inventory_sha256": v7.FAILED_V6_INVENTORY_SHA256,
    "permitted_import_file_count": 52,
}

LOCK_TOP_LEVEL_FIELDS = frozenset(
    {
        "kind",
        "schema_version",
        "lock_identity",
        "status",
        "partial",
        "successful_completion",
        "created_at",
        "freeze_commit",
        "protocol_identifier",
        "protocol_sha256",
        "runner_source_sha256",
        "runtime_source_sha256",
        "candidate_lock_schema_sha256",
        "execution_contract_sha256",
        "provenance_contract_sha256",
        "v6_reuse_contract_sha256",
        "singleton_lock_contract_sha256",
        "singleton_lock",
        "provenance",
        "train_input",
        "calibration_input",
        "campaign_isolation",
        "candidate_counts",
        "compute_budget",
        "acceptance_gates",
        "family_selection_rule",
        "global_selection_rule",
        "family_selections",
        "primary_selection",
        "model_training_search_space_sha256",
        "detector_evaluation_program_sha256",
        "candidate_program_sha256",
        "feature_schema_sha256",
        "quantile_crossing_policy",
        "quantile_trajectory_contract",
        "fitted_model_artifact_hashes",
        "candidate_metrics_artifact",
        "per_case_evidence_artifact",
        "quantile_prediction_evidence_artifact",
        "crossing_diagnostics_artifact",
        "reuse_inventory",
        "cuda",
        "lightgbm",
        "access_attestations",
        "atomic_completion",
    }
)


@dataclass(frozen=True)
class ExecutionRoots:
    repository: Path
    source: Path
    target: Path
    protocol: Path
    schema: Path


PRODUCTION_ROOTS = ExecutionRoots(ROOT, SOURCE_ROOT, CACHE_ROOT, PROTOCOL_PATH, SCHEMA_PATH)


@dataclass(frozen=True)
class SourceContract:
    run_identity: str
    inventory_sha256: str
    model_inventory_sha256: str
    artifact_hashes: Mapping[str, str]
    file_count: int = 54
    model_file_count: int = 36


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be an object")
    return value


def _sequence(value: object, name: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be an array")
    return value


def production_source_contract() -> SourceContract:
    manifest = _mapping(load_json(v7.V6_INVENTORY_PATH), "failed v6 inventory manifest")
    artifacts = _mapping(manifest["artifacts"], "failed v6 artifacts")
    return SourceContract(
        run_identity=v7.FAILED_V6_RUN_IDENTITY,
        inventory_sha256=v7.FAILED_V6_INVENTORY_SHA256,
        model_inventory_sha256=str(manifest["model_inventory_sha256"]),
        artifact_hashes={
            "candidate_metrics.json": str(artifacts["candidate_metrics"]),
            "candidate_case_evidence.json": str(artifacts["per_case_evidence"]),
            "quantile_prediction_evidence.json": str(artifacts["quantile_prediction_evidence"]),
            "quantile_crossing_diagnostics.json": str(artifacts["crossing_diagnostics"]),
        },
    )


def schema_top_level_fields(schema_path: Path = SCHEMA_PATH) -> frozenset[str]:
    schema = _mapping(load_json(schema_path), "v9 lock schema")
    properties = set(_mapping(schema["properties"], "schema properties"))
    required = {str(value) for value in _sequence(schema["required"], "schema required")}
    if schema.get("additionalProperties") is not False or properties != required:
        raise ValueError("v9 schema is not a closed exact-key contract")
    return frozenset(required)


def validate_lock_payload(payload: Mapping[str, object], schema_path: Path = SCHEMA_PATH) -> None:
    if (
        set(payload) != LOCK_TOP_LEVEL_FIELDS
        or schema_top_level_fields(schema_path) != LOCK_TOP_LEVEL_FIELDS
    ):
        raise ValueError("v9 runtime/schema top-level key mismatch")
    if (
        payload.get("kind") != "e1_v2_v9_candidate_lock"
        or payload.get("schema_version") != "e1-v2-candidate-lock-v9"
    ):
        raise ValueError("v9 lock identity mismatch")
    if (
        payload.get("status") != "COMPLETE"
        or payload.get("partial") is not False
        or payload.get("successful_completion") is not True
    ):
        raise ValueError("v9 lock completion state mismatch")
    provenance = _mapping(payload["provenance"], "provenance")
    nodes = _sequence(PROVENANCE_CONTRACT["nodes"], "provenance contract nodes")
    if set(provenance) != {str(node) for node in nodes}:
        raise ValueError("v9 provenance graph mismatch")
    if any(name.startswith("parent_v") for name in payload):
        raise ValueError("ambiguous parent alias in v9 lock")
    access = _mapping(payload["access_attestations"], "access attestations")
    if any(
        access.get(name) is not False
        for name in ("dev_accessed", "validation_accessed", "E10_accessed", "E11_accessed")
    ):
        raise PermissionError("v9 lock reports protected access")
    from jsonschema import Draft202012Validator

    schema = load_json(schema_path)
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(dict(payload))


def load_protocol(path: Path = PROTOCOL_PATH) -> Mapping[str, object]:
    protocol = _mapping(load_json(path), "v9 protocol")
    if (
        protocol.get("protocol_identifier") != PROTOCOL_IDENTIFIER
        or protocol.get("protocol_version") != PROTOCOL_VERSION
        or protocol.get("status") != "FROZEN"
    ):
        raise ValueError("v9 protocol identity/state mismatch")
    if _mapping(protocol["execution_contract"], "execution contract") != EXECUTION_CONTRACT:
        raise ValueError("v9 execution contract mismatch")
    if _mapping(protocol["provenance_contract"], "provenance contract") != PROVENANCE_CONTRACT:
        raise ValueError("v9 provenance contract mismatch")
    if _mapping(protocol["v6_reuse_contract"], "reuse contract") != V6_REUSE_CONTRACT:
        raise ValueError("v9 reuse contract mismatch")
    if (
        _mapping(protocol["singleton_lock_contract"], "singleton lock contract")
        != SINGLETON_LOCK_CONTRACT
    ):
        raise ValueError("v9 singleton lock contract mismatch")
    if (
        _mapping(protocol["lock_location_derivation"], "lock derivation")
        != LOCK_LOCATION_DERIVATION
    ):
        raise ValueError("v9 lock location derivation mismatch")
    if _mapping(protocol["protected_output_policy"], "protected policy") != PROTECTED_OUTPUT_POLICY:
        raise ValueError("v9 protected-output policy mismatch")
    if _mapping(protocol["parent_v8"], "parent v8") != {
        "freeze_commit": PARENT_V8_COMMIT,
        **PARENT_V8_IDENTITIES,
        "defect": "command-line substring scan matched the bash -lc parent invocation",
    }:
        raise ValueError("v9 parent v8 identity mismatch")
    if (
        _mapping(protocol["scientific_identities"], "scientific identities")
        != SCIENTIFIC_IDENTITIES
    ):
        raise ValueError("v9 scientific identity mismatch")
    expected_contract_hashes = {
        "execution_contract_sha256": canonical_hash(EXECUTION_CONTRACT),
        "provenance_contract_sha256": canonical_hash(PROVENANCE_CONTRACT),
        "v6_reuse_contract_sha256": canonical_hash(V6_REUSE_CONTRACT),
        "singleton_lock_contract_sha256": canonical_hash(SINGLETON_LOCK_CONTRACT),
    }
    if any(protocol.get(name) != digest for name, digest in expected_contract_hashes.items()):
        raise ValueError("v9 canonical contract hash mismatch")
    runner = _mapping(protocol["runner"], "runner")
    if runner.get("source_sha256") != sha(Path(__file__)):
        raise ValueError("v9 runner source mismatch")
    runtime_path = ROOT / "src/ad_diag/e1_v2_candidate_v9_runtime.py"
    if runner.get("runtime_sha256") != sha(runtime_path):
        raise ValueError("v9 runtime source mismatch")
    if _mapping(protocol["lock_schema"], "lock schema").get("sha256") != sha(SCHEMA_PATH):
        raise ValueError("v9 schema source mismatch")
    if schema_top_level_fields() != LOCK_TOP_LEVEL_FIELDS:
        raise ValueError("v9 schema key contract mismatch")
    return protocol


def authorize(options: argparse.Namespace) -> Mapping[str, object]:
    protocol = load_protocol()
    state = v6.v3.historical._git_state()
    expected = {
        "frozen_commit": state["head"],
        "protocol_sha256": sha(PROTOCOL_PATH),
        "runner_sha256": sha(Path(__file__)),
        "runtime_sha256": sha(ROOT / "src/ad_diag/e1_v2_candidate_v9_runtime.py"),
        "schema_sha256": sha(SCHEMA_PATH),
        "execution_contract_sha256": canonical_hash(EXECUTION_CONTRACT),
        "provenance_contract_sha256": canonical_hash(PROVENANCE_CONTRACT),
        "reuse_contract_sha256": canonical_hash(V6_REUSE_CONTRACT),
        "singleton_contract_sha256": canonical_hash(SINGLETON_LOCK_CONTRACT),
    }
    if not state["clean"] or any(
        getattr(options, name) != value for name, value in expected.items()
    ):
        raise PermissionError("v9 execution requires the exact clean authorized freeze")
    expected_source = ROOT / "src/ad_diag/e1_v2_candidate_v9.py"
    if Path(__file__).resolve() != expected_source.resolve():
        raise PermissionError("stale installed v9 runner rejected")
    return protocol


def _identity_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--frozen-commit", required=True, help="exact authorized v9 Git commit")
    parser.add_argument("--protocol-sha256", required=True, help="exact frozen v9 protocol SHA-256")
    parser.add_argument(
        "--runner-sha256", required=True, help="exact source-tree v9 runner SHA-256"
    )
    parser.add_argument("--runtime-sha256", required=True, help="exact v9 runtime SHA-256")
    parser.add_argument("--schema-sha256", required=True, help="exact v9 lock-schema SHA-256")
    parser.add_argument(
        "--execution-contract-sha256", required=True, help="exact execution-contract SHA-256"
    )
    parser.add_argument(
        "--provenance-contract-sha256", required=True, help="exact provenance-contract SHA-256"
    )
    parser.add_argument(
        "--reuse-contract-sha256", required=True, help="exact failed-v6 reuse-contract SHA-256"
    )
    parser.add_argument(
        "--singleton-contract-sha256", required=True, help="exact v9 advisory-lock contract SHA-256"
    )


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="E1-v2 v9 production execution-interface amendment")
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("verify-amended-protocol")
    commands.add_parser("audit-failed-v6")
    commands.add_parser("dry-run")
    execute = commands.add_parser(
        "execute", help="atomically reuse frozen v6 evidence and publish v9 lock"
    )
    verify = commands.add_parser(
        "verify-lock", help="non-mutating verification of the immutable v9 lock"
    )
    _identity_arguments(execute)
    _identity_arguments(verify)
    return root


def main(argv: Sequence[str] | None = None) -> int:
    options = parser().parse_args(argv)
    protocol = load_protocol()
    if options.command in {"execute", "verify-lock"}:
        authorize(options)
        from ad_diag import e1_v2_candidate_v9_runtime as runtime

        result = (
            runtime.execute_production(options)
            if options.command == "execute"
            else runtime.verify_production_lock(options)
        )
    elif options.command == "audit-failed-v6":
        from ad_diag import e1_v2_candidate_v9_runtime as runtime

        audit = runtime.audit_source(PRODUCTION_ROOTS, production_source_contract())
        result = {
            name: audit[name]
            for name in (
                "status",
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
        }
    else:
        result = {
            "protocol": protocol["protocol_identifier"],
            "status": protocol["status"],
            "candidate_execution_occurred": False,
            "artifact_import_occurred": False,
            "validation_accessed": False,
            "E10_accessed": False,
            "E11_accessed": False,
        }
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
