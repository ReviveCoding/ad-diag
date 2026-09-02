"""Versioned v12 validation integrity interface.

`verify-population` has no production defaults: callers must deliberately name
both artifacts, and the code path is read-only.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

from ad_diag import e1_v2_validation_v12_runtime as runtime
from ad_diag.util import ROOT, load_json, sha

EXECUTION_PATH = ROOT / "artifacts/manifests/e1_v2_validation_execution_v12.json"
EXECUTION_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_validation_execution_schema_v12.json"
RECORD_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_validation_record_schema_v12.json"
POPULATION_SCHEMA_PATH = (
    ROOT / "artifacts/manifests/e1_v2_validation_population_manifest_schema_v12.json"
)
PROTOCOL = "ad-diag-e1-v2-validation-execution-v12"


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be an object")
    return value


def load_execution(
    path: Path = EXECUTION_PATH, schema_path: Path = EXECUTION_SCHEMA_PATH
) -> Mapping[str, object]:
    payload = _mapping(load_json(path), "v12 execution manifest")
    schema = _mapping(load_json(schema_path), "v12 execution schema")
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(payload)
    if payload.get("protocol_identifier") != PROTOCOL or payload.get("status") != "FROZEN":
        raise ValueError("v12 execution manifest identity/state mismatch")
    return payload


def verify_execution() -> Mapping[str, object]:
    """Verify only committed contract identities; no population path is opened."""
    payload = load_execution()
    bindings = _mapping(payload["frozen_bindings"], "v12 frozen bindings")
    required = {
        "v9_candidate_lock_sha256": "5e02396ed44760212a474807626bc3acb01eb2fe58e2d9f101519da77a0c350a",
        "v9_completion_marker_sha256": "f77d486941f93a57f5427705527043ab084d2183d8880497c8c6d4d48b73bdd6",
        "v10_manifest_sha256": "20b99afb8ae4b940cd0c6c04f9e004c7f3b703e238b6ad252f1c3a4fe6db697c",
        "v10_1_manifest_sha256": "be5986eced86f5710362432f671c452750a62bf31e49324da393b96a8e5060a6",
        "v11_execution_manifest_sha256": "9b74f496a41f7a9357c487acea4cafbb4a64c7b34144958b462d43957f79351d",
    }
    if {key: bindings.get(key) for key in required} != required:
        raise ValueError("v12 frozen parent bindings mismatch")
    return payload


def verify_population(population_root: Path, manifest: Path) -> Mapping[str, object]:
    execution = verify_execution()
    return runtime.verify_population(
        population_root,
        manifest,
        record_schema=RECORD_SCHEMA_PATH,
        manifest_schema=POPULATION_SCHEMA_PATH,
        execution_manifest=execution,
    )


def construct_production() -> Mapping[str, object]:
    """Future-only v12 constructor. CLI acknowledgement is required separately."""
    execution = verify_execution()
    from ad_diag import e1_v2_validation_v11 as v11

    roots = v11.runtime.production_roots(ROOT)
    v11.runtime.validation_outputs_absent(roots)
    v11.runtime.protected_paths_absent(ROOT)
    with v11.runtime.production_singleton(ROOT):
        profiles = v11._anchors(ROOT)
        allocations = v11.runtime.frozen_allocations(
            lambda campaign, cause, severity: v11._candidate_eligible(
                profiles[campaign], cause, severity
            )
        )
        commit = subprocess.check_output(
            ["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT, text=True
        ).strip()
        completion = {
            "kind": "e1_v2_validation_population_v12",
            "schema_version": "v12",
            "constructor_commit": commit,
            "protocol_identifier": PROTOCOL,
            "implementation_identities": {
                "runner_sha256": sha(Path(__file__)),
                "runtime_sha256": sha(ROOT / "src/ad_diag/e1_v2_validation_v12_runtime.py"),
                "execution_manifest_sha256": sha(EXECUTION_PATH),
                "record_schema_sha256": sha(RECORD_SCHEMA_PATH),
                "population_manifest_schema_sha256": sha(POPULATION_SCHEMA_PATH),
            },
            "frozen_bindings": dict(_mapping(execution["frozen_bindings"], "frozen bindings")),
            "construction_seed": 2026090101,
            "population_sha256_algorithm": "ad-diag-e1-v2-canonical-jsonl-v11",
            "start": v11._validation_start_from_source(
                ROOT / "artifacts/telemetry/normal_twin.parquet"
            ).isoformat(),
        }
        return runtime.publish_v12_population(
            ROOT,
            allocations,
            profiles,
            v11._validation_start_from_source(ROOT / "artifacts/telemetry/normal_twin.parquet"),
            completion_manifest=completion,
            record_schema=RECORD_SCHEMA_PATH,
            manifest_schema=POPULATION_SCHEMA_PATH,
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="E1-v2 v12 population integrity interface")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify-execution", help="read-only verify v12 contract identities")
    verifier = commands.add_parser(
        "verify-population", help="read-only verify an explicit population"
    )
    verifier.add_argument("--population-root", required=True, type=Path)
    verifier.add_argument("--manifest", required=True, type=Path)
    constructor = commands.add_parser(
        "construct", help="future production constructor; separately authorize"
    )
    constructor.add_argument("--execute", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    options = _parser().parse_args(argv)
    if options.command == "verify-execution":
        payload = verify_execution()
        print(
            json.dumps(
                {
                    "status": "FROZEN",
                    "protocol": payload["protocol_identifier"],
                    "execution_sha256": sha(EXECUTION_PATH),
                    "validation_accessed": False,
                    "E10_accessed": False,
                    "E11_accessed": False,
                },
                sort_keys=True,
            )
        )
        return 0
    if options.command == "construct":
        if not options.execute:
            raise PermissionError(
                "production v12 construction requires separate explicit authorization"
            )
        print(json.dumps(construct_production(), sort_keys=True))
        return 0
    print(json.dumps(verify_population(options.population_root, options.manifest), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
