"""Leakage-safe terminal archive and source-contract audit for evaluated E1-v2."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

from ad_diag.util import ROOT, load_json, sha

PROTOCOL_IDENTIFIER = "ad-diag-e1-v2-terminal-archive-v17"
PARENT_V16_COMMIT = "96faff6bd0b9f787f0128d7383fe4aa0b8488218"
MANIFEST_PATH = ROOT / "artifacts/manifests/e1_v2_terminal_archive_v17.json"
SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_terminal_archive_schema_v17.json"
RESULT_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_validation_result_schema_v15.json"
LEDGER_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_validation_one_shot_ledger_schema_v15.json"
CANDIDATE_LOCK_PATH = ROOT / "artifacts/cache/e1_v2_v9/candidate_lock.json"
POPULATION_MANIFEST_PATH = ROOT / "data/prepared/e1_v2_validation_manifest.json"
LEDGER_PATH = ROOT / "artifacts/cache/e1_v2/one_shot_ledger.json"
RESULT_PATH = ROOT / "artifacts/experiments/E1_v2/result.json"

EXPECTED = {
    "complete_ledger_sha256": "451c3547559187ffa0b643ac269151ef342912b009a672cb71410b46eddae3f5",
    "result_sha256": "8f402554db1ab1a5230f6754a6a6fc1acd253f0cbfc8dc8d4dada5d17fc7151f",
    "population_manifest_sha256": "7cf355c278b05c74a5e2223e3900e8c6d041275cc0e132f8f709e5d49a44f89f",
    "candidate_lock_sha256": "5e02396ed44760212a474807626bc3acb01eb2fe58e2d9f101519da77a0c350a",
    "family_results_sha256": "4bdd4c05eaa406df61e01721cec5ec83834f62937df33b24343773394c49b0f8",
}
FAMILIES = ("D0", "D1", "D2", "D3", "D4", "D5")


@dataclass(frozen=True)
class TerminalPaths:
    ledger: Path
    accessed: Path
    complete: Path
    result: Path
    candidate_lock: Path
    population_manifest: Path


def production_paths(root: Path = ROOT) -> TerminalPaths:
    ledger = root / "artifacts/cache/e1_v2/one_shot_ledger.json"
    return TerminalPaths(
        ledger=ledger,
        accessed=ledger.with_name(f"{ledger.name}.accessed.json"),
        complete=ledger.with_name(f"{ledger.name}.complete.json"),
        result=root / "artifacts/experiments/E1_v2/result.json",
        candidate_lock=root / "artifacts/cache/e1_v2_v9/candidate_lock.json",
        population_manifest=root / "data/prepared/e1_v2_validation_manifest.json",
    )


def canonical_json(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def canonical_hash(value: object) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be an object")
    return value


def _schema(path: Path) -> Draft202012Validator:
    schema = _mapping(load_json(path), f"schema {path.name}")
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def load_archive_contract() -> Mapping[str, object]:
    payload = _mapping(load_json(MANIFEST_PATH), "v17 terminal archive")
    _schema(SCHEMA_PATH).validate(dict(payload))
    if payload.get("protocol_identifier") != PROTOCOL_IDENTIFIER:
        raise ValueError("v17 terminal protocol identity mismatch")
    if payload.get("parent_v16_commit") != PARENT_V16_COMMIT:
        raise ValueError("v17 parent identity mismatch")
    return payload


def terminal_phase_state(paths: TerminalPaths) -> dict[str, bool]:
    """Report actual immutable path state; never substitute phase-era constants."""
    return {
        "claim_exists": paths.ledger.is_file(),
        "accessed_exists": paths.accessed.is_file(),
        "complete_exists": paths.complete.is_file(),
        "result_exists": paths.result.is_file(),
    }


def validate_ledger_chain(
    claim: Mapping[str, object],
    accessed: Mapping[str, object],
    complete: Mapping[str, object],
    result: Mapping[str, object],
    *,
    result_sha256: str,
) -> None:
    """Validate the append-only one-shot chain beyond individual schema validity."""
    expected_states = (
        (claim, "IN_PROGRESS", False, 0),
        (accessed, "ACCESS_CLAIMED", True, 1),
        (complete, "COMPLETE", True, 1),
    )
    for payload, state, touched, count in expected_states:
        if (
            payload.get("state") != state
            or payload.get("validation_accessed") is not touched
            or payload.get("validation_access_count") != count
        ):
            raise ValueError(f"invalid one-shot ledger transition {state}")
    bound_fields = (
        "run_identity",
        "claimed_at",
        "evaluator",
        "inputs",
        "locked_representatives",
        "backend",
        "production_model_fits",
        "production_tuning_operations",
        "production_recalibrations",
        "production_candidate_reselections",
        "E10_accessed",
        "E11_accessed",
    )
    for field in bound_fields:
        if accessed.get(field) != claim.get(field) or complete.get(field) != claim.get(field):
            raise ValueError(f"ledger chain changed immutable field {field}")
    if result.get("run_identity") != claim.get("run_identity"):
        raise ValueError("result run identity differs from one-shot claim")
    if result.get("evaluator") != claim.get("evaluator"):
        raise ValueError("result evaluator identity differs from one-shot claim")
    if result.get("inputs") != claim.get("inputs"):
        raise ValueError("result input identity differs from one-shot claim")
    if complete.get("result_sha256") != result_sha256:
        raise ValueError("complete ledger does not bind the result bytes")


def verify_terminal(paths: TerminalPaths | None = None) -> dict[str, object]:
    """Verify immutable terminal artifacts without opening validation records."""
    paths = production_paths() if paths is None else paths
    contract = load_archive_contract()
    expected = _mapping(contract["immutable_terminal"], "immutable terminal")
    actual_hashes = {
        "claim_sha256": sha(paths.ledger),
        "accessed_sha256": sha(paths.accessed),
        "complete_sha256": sha(paths.complete),
        "result_sha256": sha(paths.result),
        "candidate_lock_sha256": sha(paths.candidate_lock),
        "population_manifest_sha256": sha(paths.population_manifest),
    }
    for key, actual in actual_hashes.items():
        if expected.get(key) != actual:
            raise ValueError(f"terminal artifact identity mismatch: {key}")
    claim = _mapping(load_json(paths.ledger), "initial ledger")
    accessed = _mapping(load_json(paths.accessed), "accessed ledger")
    complete = _mapping(load_json(paths.complete), "complete ledger")
    result = _mapping(load_json(paths.result), "result")
    ledger_validator = _schema(LEDGER_SCHEMA_PATH)
    for payload in (claim, accessed, complete):
        ledger_validator.validate(dict(payload))
    _schema(RESULT_SCHEMA_PATH).validate(dict(result))
    validate_ledger_chain(
        claim, accessed, complete, result, result_sha256=actual_hashes["result_sha256"]
    )
    if result.get("status") != "COMPLETE" or result.get("disposition") != "ITERATE":
        raise ValueError("terminal disposition/state mismatch")
    counters = _mapping(result["counters"], "result counters")
    if counters.get("validation_access_count") != 1:
        raise ValueError("terminal result must bind exactly one validation access")
    family_results = _mapping(result["family_results"], "family results")
    if tuple(family_results) != FAMILIES:
        raise ValueError("terminal result does not bind ordered D0-D5 families")
    metric_archive = _mapping(contract["metric_archive"], "metric archive")
    if canonical_hash(family_results) != metric_archive.get("family_results_sha256"):
        raise ValueError("terminal family-result projection identity mismatch")
    per_family = _mapping(metric_archive["per_family_sha256"], "per-family metric hashes")
    if {family: canonical_hash(family_results[family]) for family in FAMILIES} != dict(per_family):
        raise ValueError("terminal per-family metric identity mismatch")
    return {
        "status": "VERIFIED",
        "disposition": "ITERATE",
        "run_identity": result["run_identity"],
        "validation_access_count": 1,
        "ledger_chain": ["IN_PROGRESS", "ACCESS_CLAIMED", "COMPLETE"],
        "family_results_sha256": canonical_hash(family_results),
        "implementation_defect_count": len(
            tuple(contract["confirmed_implementation_defects"])  # type: ignore[arg-type]
        ),
        "validation_records_opened_by_audit": False,
        "E10_accessed": False,
        "E11_accessed": False,
    }


def classify_transfer(
    calibration_selection: Mapping[str, object], validation_result: Mapping[str, object]
) -> str:
    calibration_eligible = calibration_selection.get("eligible") is True
    gates = _mapping(validation_result["acceptance_gates"], "validation gates")
    validation_pass = gates.get("all_pass") is True
    if calibration_eligible and not validation_pass:
        return "calibration_transfer_failure"
    if not calibration_eligible and not validation_pass:
        return "detector_family_scientific_failure"
    if calibration_eligible and validation_pass:
        return "confirmed_transfer"
    return "insufficient_evidence"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E1-v2 immutable terminal archive verifier")
    parser.add_subparsers(dest="command", required=True).add_parser("verify-terminal")
    options = parser.parse_args(argv)
    if options.command == "verify-terminal":
        print(json.dumps(verify_terminal(), sort_keys=True))
        return 0
    raise AssertionError("unreachable")


if __name__ == "__main__":
    raise SystemExit(main())
