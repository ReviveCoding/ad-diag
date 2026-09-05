"""Versioned E1-v2 v14 all-family allocation control-flow amendment."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pandas as pd
from jsonschema import Draft202012Validator, FormatChecker

from ad_diag import e1_v2_validation_determinism_v10_1 as deterministic
from ad_diag import e1_v2_validation_v11 as v11
from ad_diag import e1_v2_validation_v14_runtime as runtime
from ad_diag.util import ROOT, load_json, sha

EXECUTION_PATH = ROOT / "artifacts/manifests/e1_v2_validation_execution_v14.json"
EXECUTION_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_validation_execution_schema_v14.json"
RECORD_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_validation_record_schema_v12.json"
POPULATION_SCHEMA_PATH = (
    ROOT / "artifacts/manifests/e1_v2_validation_population_manifest_schema_v14.json"
)
PROTOCOL = runtime.V14_PROTOCOL


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be an object")
    return value


def load_execution(
    path: Path = EXECUTION_PATH, schema_path: Path = EXECUTION_SCHEMA_PATH
) -> Mapping[str, object]:
    payload = _mapping(load_json(path), "v14 execution manifest")
    schema = _mapping(load_json(schema_path), "v14 execution schema")
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(payload)
    if payload.get("protocol_identifier") != PROTOCOL or payload.get("status") != "FROZEN":
        raise ValueError("v14 execution manifest identity/state mismatch")
    return payload


def verify_execution() -> Mapping[str, object]:
    """Verify committed identities without opening validation or quarantine paths."""
    payload = load_execution()
    bindings = _mapping(payload["frozen_bindings"], "v14 frozen bindings")
    required = {
        "v9_candidate_lock_sha256": "5e02396ed44760212a474807626bc3acb01eb2fe58e2d9f101519da77a0c350a",
        "v9_completion_marker_sha256": "f77d486941f93a57f5427705527043ab084d2183d8880497c8c6d4d48b73bdd6",
        "v10_manifest_sha256": "20b99afb8ae4b940cd0c6c04f9e004c7f3b703e238b6ad252f1c3a4fe6db697c",
        "v10_1_manifest_sha256": "be5986eced86f5710362432f671c452750a62bf31e49324da393b96a8e5060a6",
        "v10_1_allocation_sha256": "451285766f652e33682049eb8187e2e4e3f91d550fe73e6ab6713a15f016b92b",
        "v10_1_budget_semantics_sha256": "f167c6520f19a778290c06576022d217cf3d64d6dc95c9be35f862f744e03862",
        "v10_1_no_op_contract_sha256": "455b100ebf079b9840fd745e143e09d8aa028b2b586367eeb3136f6d2ac40d12",
        "v11_execution_manifest_sha256": "9b74f496a41f7a9357c487acea4cafbb4a64c7b34144958b462d43957f79351d",
        "v12_execution_manifest_sha256": "ced486c685ec98861aaa142ab4870a02bf155f8746d1a6a05f3f40e89d6eec1e",
        "v12_record_schema_sha256": "042fbb5c08bbee8a2809973bae2996766ab548d83367171d839dbcd66fe77a91",
        "v13_commit": "b22e95cf82071e755b6a75b2b2eb98df8065a692",
        "v13_runner_sha256": "d8536b4c904162f6131db452931d7eb98f05038be960c80d4bc04311276853c3",
        "v13_runtime_sha256": "06298518efed1630b093f8fed1c3189e5931e2c0683ae8a18cdfbacb0bc9073e",
        "v13_execution_manifest_sha256": "5a7326ab7261bbc170ab0f7d3d3508dc7a4896bd88bd47d39825635f75125030",
        "v13_execution_schema_sha256": "03bfadce11d195996a3949929763ea9828df2be6c1da585494a944a0ec0e5e9e",
        "v13_population_schema_sha256": "303ada23cb2ccc17a8056eec2409d9b2fa0e8108586a95d6bb31c41b9c456176",
    }
    if {key: bindings.get(key) for key in required} != required:
        raise ValueError("v14 frozen parent bindings mismatch")
    return payload


def _anchor_factory(repository: Path) -> Callable[[str], v11.runtime.AnchorProfile]:
    """Return the unchanged v11 public-anchor mapping for any frozen ordinal."""
    criteo = pd.read_parquet(
        repository / "artifacts/anchors/criteo_campaign_anchors.parquet"
    ).sort_values("campaign")
    bat = (
        pd.read_parquet(repository / "artifacts/anchors/fpa_campaign_profiles.parquet")
        .dropna()
        .reset_index(drop=True)
    )
    if criteo.empty or bat.empty:
        raise ValueError("public anchor tables are empty")

    def profile(campaign_id: str) -> v11.runtime.AnchorProfile:
        ordinal = runtime.candidate_ordinal(campaign_id)
        generator = deterministic.philox_generator(2026090101, campaign_id, 0, "allocation")
        c = criteo.iloc[int(generator.integers(0, len(criteo)))]
        b = bat.iloc[int(generator.integers(0, len(bat)))]
        return v11.runtime.AnchorProfile(
            supply_expected=max(float(c["impressions"]) / (28 * 96), 1e-4),
            ctr=min(0.4, max(1e-5, float(c["ctr"]))),
            cvr=min(
                0.8,
                max(1e-5, float(c["cvr_per_impression"]) / max(float(c["ctr"]), 1e-5)),
            ),
            initial_budget=max(float(b["auction_budget"]), 1.0),
            duration_days=min(90.0, max(0.25, float(b["duration_days"]))),
            market_price=max(float(b["price_q50"]), 1e-4),
            archetype=ordinal % 6,
        )

    return profile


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
    """Future-only v14 constructor; never called by amendment verification."""
    execution = verify_execution()
    roots = v11.runtime.production_roots(ROOT)
    v11.runtime.validation_outputs_absent(roots)
    v11.runtime.protected_paths_absent(ROOT)
    with v11.runtime.production_singleton(ROOT):
        runtime.enable_semantics_preserving_metadata_cache()
        allocations, profiles = runtime.allocate_frozen_profiles(_anchor_factory(ROOT))
        start = v11._validation_start_from_source(ROOT / "artifacts/telemetry/normal_twin.parquet")
        commit = subprocess.check_output(
            ["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT, text=True
        ).strip()
        completion = {
            "kind": "e1_v2_validation_population_v14",
            "schema_version": "v14",
            "constructor_commit": commit,
            "protocol_identifier": PROTOCOL,
            "implementation_identities": {
                "runner_sha256": sha(Path(__file__)),
                "runtime_sha256": sha(ROOT / "src/ad_diag/e1_v2_validation_v14_runtime.py"),
                "execution_manifest_sha256": sha(EXECUTION_PATH),
                "record_schema_sha256": sha(RECORD_SCHEMA_PATH),
                "population_manifest_schema_sha256": sha(POPULATION_SCHEMA_PATH),
            },
            "frozen_bindings": dict(_mapping(execution["frozen_bindings"], "frozen bindings")),
            "failed_v13_provenance": dict(
                _mapping(execution["failed_v13_provenance"], "failed v13 provenance")
            ),
            "construction_seed": 2026090101,
            "population_sha256_algorithm": "ad-diag-e1-v2-canonical-jsonl-v11",
            "start": start.isoformat(),
        }
        return runtime.publish_v14_population(
            ROOT,
            allocations,
            profiles,
            start,
            completion_manifest=completion,
            record_schema=RECORD_SCHEMA_PATH,
            manifest_schema=POPULATION_SCHEMA_PATH,
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="E1-v2 v14 all-family allocation amendment")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify-execution", help="read-only verify v14 contract identities")
    verifier = commands.add_parser("verify-population", help="read-only verify explicit v14 output")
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
                    "production_validation_generated": False,
                    "validation_records_inspected": False,
                    "validation_evaluated": False,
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
                "production v14 construction requires separate explicit authorization"
            )
        print(json.dumps(construct_production(), sort_keys=True))
        return 0
    print(json.dumps(verify_population(options.population_root, options.manifest), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
