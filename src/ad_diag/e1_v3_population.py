"""Construct and verify the fresh E1-v3 one-shot population.

The verifier reads only the completion manifest and file bytes for hashing. It
does not parse validation records. Construction reuses the committed causal
mechanisms, but derives fresh effective Philox streams from E1-v3 campaign IDs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from jsonschema import Draft202012Validator

from ad_diag import e1_v2_validation_determinism_v10_1 as deterministic
from ad_diag import e1_v2_validation_v11_runtime as causal
from ad_diag.e1_v2 import canonical_hash
from ad_diag.util import ROOT, atomic_json, load_json, now, sha

CONTRACT_PATH = ROOT / "artifacts/manifests/e1_v3_population_contract.json"
CONTRACT_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v3_population_contract_schema.json"
RECORD_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v3_population_record_schema.json"
MANIFEST_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v3_population_manifest_schema.json"
POPULATION_ROOT = ROOT / "data/prepared/e1_v3_validation"
MANIFEST_PATH = POPULATION_ROOT / "completion_manifest.json"
CANDIDATE_LOCK_PATH = ROOT / "artifacts/cache/e1_v3/candidate_lock.json"
ANCHOR_CRITEO = ROOT / "artifacts/anchors/criteo_campaign_anchors.parquet"
ANCHOR_BAT = ROOT / "artifacts/anchors/fpa_campaign_profiles.parquet"
NEW_MASTER_SEED = 2026090603
INTERVALS = 2_688
FAULT_INTERVALS = 96


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be an object")
    return value


def _sequence(value: object, name: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be an array")
    return value


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return value


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    return float(value)


def contract() -> Mapping[str, object]:
    payload = _mapping(load_json(CONTRACT_PATH), "E1-v3 population contract")
    schema = _mapping(load_json(CONTRACT_SCHEMA_PATH), "population contract schema")
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(dict(payload))
    if payload["candidate_lock_sha256"] != sha(CANDIDATE_LOCK_PATH):
        raise ValueError("E1-v3 population contract candidate-lock mismatch")
    implementation = _mapping(payload["implementation"], "implementation")
    if implementation["source_sha256"] != sha(Path(__file__)):
        raise ValueError("E1-v3 population constructor source mismatch")
    if implementation["record_schema_sha256"] != sha(RECORD_SCHEMA_PATH):
        raise ValueError("E1-v3 population record schema mismatch")
    if implementation["manifest_schema_sha256"] != sha(MANIFEST_SCHEMA_PATH):
        raise ValueError("E1-v3 population manifest schema mismatch")
    return payload


def _git_state() -> tuple[str, list[str]]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.splitlines()
    return head, status


def authorize(freeze_commit: str, contract_sha256: str) -> Mapping[str, object]:
    payload = contract()
    head, status = _git_state()
    if head != freeze_commit or status:
        raise PermissionError(
            "E1-v3 construction requires the exact clean population-contract commit"
        )
    if sha(CONTRACT_PATH) != contract_sha256:
        raise PermissionError("E1-v3 population contract hash mismatch")
    return payload


def allocations(payload: Mapping[str, object] | None = None) -> list[dict[str, object]]:
    payload = contract() if payload is None else payload
    population = _mapping(payload["population"], "population")
    families = [str(value) for value in _sequence(population["fault_families"], "families")]
    severities = [
        _number(value, "severity") for value in _sequence(population["severity_grid"], "severities")
    ]
    result: list[dict[str, object]] = []
    ordinal = 0
    for family in families:
        for severity in severities:
            campaign = f"E1V3VAL_{ordinal:06d}_{canonical_hash([population['seed_namespace'], ordinal])[:12]}"
            generator = deterministic.philox_generator(
                NEW_MASTER_SEED, campaign, ordinal, "allocation"
            )
            result.append(
                {
                    "ordinal": ordinal,
                    "campaign_id": campaign,
                    "cause": family,
                    "severity": severity,
                    "onset": 1_344 + int(generator.integers(0, 96)),
                    "clean": False,
                }
            )
            ordinal += 1
    for _ in range(_integer(population["clean_campaigns"], "clean campaigns")):
        campaign = (
            f"E1V3VAL_{ordinal:06d}_{canonical_hash([population['seed_namespace'], ordinal])[:12]}"
        )
        result.append(
            {
                "ordinal": ordinal,
                "campaign_id": campaign,
                "cause": "CLEAN",
                "severity": 0.0,
                "onset": INTERVALS,
                "clean": True,
            }
        )
        ordinal += 1
    if len(result) != _integer(population["campaigns"], "campaigns"):
        raise ValueError("E1-v3 allocation count mismatch")
    return result


def _anchors(entries: Sequence[Mapping[str, object]]) -> dict[str, causal.AnchorProfile]:
    criteo = pd.read_parquet(ANCHOR_CRITEO).sort_values("campaign").reset_index(drop=True)
    bat = pd.read_parquet(ANCHOR_BAT).dropna().reset_index(drop=True)
    if criteo.empty or bat.empty:
        raise ValueError("public anchor table is empty")
    result: dict[str, causal.AnchorProfile] = {}
    for entry in entries:
        campaign = str(entry["campaign_id"])
        ordinal = _integer(entry["ordinal"], "ordinal")
        generator = deterministic.philox_generator(NEW_MASTER_SEED, campaign, ordinal, "bootstrap")
        c = criteo.iloc[int(generator.integers(0, len(criteo)))]
        b = bat.iloc[int(generator.integers(0, len(bat)))]
        result[campaign] = causal.AnchorProfile(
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
    return result


def _public_record(row: Mapping[str, object], entry: Mapping[str, object]) -> dict[str, object]:
    clean = bool(entry["clean"])
    return {
        "timestamp": row["timestamp"],
        "campaign_id": entry["campaign_id"],
        "campaign_archetype": row["campaign_archetype"],
        "impressions": row["impressions"],
        "ctr": row["ctr"],
        "cvr": row["cvr"],
        "remaining_budget": row["remaining_budget"],
        "cause": "CLEAN" if clean else entry["cause"],
        "severity": 0.0 if clean else entry["severity"],
        "fault_onset": None if clean else entry["onset"],
        "fault_end_exclusive": (
            None if clean else _integer(entry["onset"], "onset") + FAULT_INTERVALS
        ),
    }


def _json_line(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _fresh_campaign_records(
    anchor: causal.AnchorProfile, allocation: causal.Allocation, start: datetime
) -> list[dict[str, object]]:
    """Run the committed mechanism with the prospectively frozen new master seed."""
    original = deterministic.philox_generator
    original_hidden_fields = causal._detector_hidden_fields
    hidden_fields = original_hidden_fields()

    def fresh_generator(
        _historical_seed: int, campaign_id: str, interval: int, stream: str
    ) -> object:
        return original(NEW_MASTER_SEED, campaign_id, interval, stream)

    deterministic.philox_generator = fresh_generator  # type: ignore[assignment]
    causal._detector_hidden_fields = lambda: hidden_fields
    try:
        return list(causal.campaign_records(anchor, allocation, start))
    finally:
        deterministic.philox_generator = original
        causal._detector_hidden_fields = original_hidden_fields


def _write_shard(
    path: Path,
    entry: Mapping[str, object],
    anchor: causal.AnchorProfile,
    validator: Draft202012Validator,
) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    allocation = causal.Allocation(
        campaign_id=str(entry["campaign_id"]),
        cause="BUDGET_EXHAUSTION" if bool(entry["clean"]) else str(entry["cause"]),
        severity=0.0 if bool(entry["clean"]) else _number(entry["severity"], "severity"),
        onset=_integer(entry["onset"], "onset"),
        seed_namespace="AD_DIAG_E1_V3_VALIDATION_20260906",
    )
    start = datetime(2036, 1, 7, tzinfo=timezone.utc)
    generated = _fresh_campaign_records(anchor, allocation, start)
    if not bool(entry["clean"]):
        causal.validate_no_op(generated, allocation)
    temporary = path.with_suffix(path.suffix + ".tmp")
    digest = hashlib.sha256()
    with temporary.open("wb") as handle:
        for row in generated:
            public = _public_record(row, entry)
            validator.validate(public)
            encoded = _json_line(public)
            handle.write(encoded)
            digest.update(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    if len(generated) != INTERVALS:
        raise ValueError("E1-v3 campaign shard row count mismatch")
    os.replace(temporary, path)
    return {
        "path": path.name,
        "size": path.stat().st_size,
        "sha256": digest.hexdigest(),
        "rows": INTERVALS,
    }


def construct(freeze_commit: str, contract_sha256: str) -> Mapping[str, object]:
    payload = authorize(freeze_commit, contract_sha256)
    if POPULATION_ROOT.exists():
        return verify_population()
    entries = allocations(payload)
    anchors = _anchors(entries)
    staging = POPULATION_ROOT.with_name(
        f".{POPULATION_ROOT.name}.staging-{sha(CANDIDATE_LOCK_PATH)[:16]}"
    )
    staging.mkdir(parents=True, exist_ok=True)
    state_path = staging / "constructor_state.json"
    state = load_json(state_path, {"status": "RUNNING", "partial": True, "completed": {}})
    completed = dict(_mapping(state["completed"], "completed shard checkpoints"))
    validator = Draft202012Validator(_mapping(load_json(RECORD_SCHEMA_PATH), "record schema"))
    for entry in entries:
        name = f"campaign-{_integer(entry['ordinal'], 'ordinal'):06d}.jsonl"
        path = staging / name
        checkpoint = completed.get(name)
        if checkpoint is not None:
            checkpoint = _mapping(checkpoint, "shard checkpoint")
            if path.stat().st_size != checkpoint["size"] or sha(path) != checkpoint["sha256"]:
                raise RuntimeError("E1-v3 staged shard checkpoint mismatch")
            continue
        completed[name] = _write_shard(path, entry, anchors[str(entry["campaign_id"])], validator)
        atomic_json(
            state_path,
            {"status": "RUNNING", "partial": True, "completed": completed, "updated_at": now()},
        )
    inventory = [dict(_mapping(completed[name], "inventory entry")) for name in sorted(completed)]
    if (
        len(inventory) != 270
        or sum(_integer(item["rows"], "inventory rows") for item in inventory) != 725_760
    ):
        raise ValueError("E1-v3 completed inventory cardinality mismatch")
    counts = Counter(str(entry["cause"]) for entry in entries)
    severity_counts = Counter(str(entry["severity"]) for entry in entries if not entry["clean"])
    population_identity = canonical_hash(
        {
            "contract_sha256": contract_sha256,
            "candidate_lock_sha256": sha(CANDIDATE_LOCK_PATH),
            "allocations": entries,
            "inventory": inventory,
        }
    )
    atomic_json(
        state_path,
        {"status": "COMPLETE", "partial": False, "completed": completed, "updated_at": now()},
    )
    manifest = {
        "kind": "e1_v3_validation_population",
        "schema_version": "e1-v3-population-v1",
        "status": "COMPLETE",
        "partial": False,
        "successful_completion": True,
        "created_at": now(),
        "construction_commit": freeze_commit,
        "contract_sha256": contract_sha256,
        "candidate_lock_sha256": sha(CANDIDATE_LOCK_PATH),
        "record_schema_sha256": sha(RECORD_SCHEMA_PATH),
        "population_identity": population_identity,
        "seed_namespace": "AD_DIAG_E1_V3_VALIDATION_20260906",
        "master_seed": NEW_MASTER_SEED,
        "rows": 725_760,
        "campaigns": 270,
        "fault_campaigns": 180,
        "clean_campaigns": 90,
        "family_counts": dict(sorted(counts.items())),
        "severity_counts": dict(sorted(severity_counts.items(), key=lambda item: float(item[0]))),
        "inventory": inventory,
        "aggregate_inventory_sha256": canonical_hash(inventory),
        "campaign_ids_sha256": canonical_hash(sorted(str(item["campaign_id"]) for item in entries)),
        "validation_accessed": False,
        "E10_accessed": False,
        "E11_accessed": False,
    }
    Draft202012Validator(_mapping(load_json(MANIFEST_SCHEMA_PATH), "manifest schema")).validate(
        manifest
    )
    atomic_json(staging / "completion_manifest.json", manifest)
    os.replace(staging, POPULATION_ROOT)
    return verify_population()


def verify_population() -> Mapping[str, object]:
    payload = _mapping(load_json(MANIFEST_PATH), "E1-v3 population manifest")
    schema = _mapping(load_json(MANIFEST_SCHEMA_PATH), "population manifest schema")
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(dict(payload))
    inventory = [
        dict(_mapping(item, "inventory entry"))
        for item in _sequence(payload["inventory"], "inventory")
    ]
    if canonical_hash(inventory) != payload["aggregate_inventory_sha256"]:
        raise ValueError("E1-v3 population inventory hash mismatch")
    for item in inventory:
        path = POPULATION_ROOT / str(item["path"])
        if path.stat().st_size != item["size"] or sha(path) != item["sha256"]:
            raise ValueError("E1-v3 population shard identity mismatch")
    return {
        "status": "VERIFIED",
        "population_manifest_sha256": sha(MANIFEST_PATH),
        "population_identity": payload["population_identity"],
        "rows": payload["rows"],
        "campaigns": payload["campaigns"],
        "validation_records_opened_by_verifier": False,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="E1-v3 population constructor/verifier")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify-contract")
    construct_parser = commands.add_parser("construct")
    construct_parser.add_argument("--freeze-commit", required=True)
    construct_parser.add_argument("--contract-sha256", required=True)
    commands.add_parser("verify-population")
    return parser


def main() -> None:
    options = _parser().parse_args()
    if options.command == "verify-contract":
        contract()
        output: object = {"status": "FROZEN", "contract_sha256": sha(CONTRACT_PATH)}
    elif options.command == "construct":
        output = construct(options.freeze_commit, options.contract_sha256)
    else:
        output = verify_population()
    print(json.dumps(output, sort_keys=True))


if __name__ == "__main__":
    main()
