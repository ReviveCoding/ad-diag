"""Prospective E1-v3.1 validation-population allocation amendment.

V3 finalized the first public-anchor draw before applying the frozen causal
no-op predicate.  V3.1 keeps every frozen campaign/cell identity and advances
only the public-anchor draw until that predicate succeeds.  It never reads a
published validation record while selecting an anchor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from itertools import islice
from pathlib import Path

import pandas as pd
from jsonschema import Draft202012Validator, FormatChecker

from ad_diag import e1_v2_validation_determinism_v10_1 as deterministic
from ad_diag import e1_v2_validation_v11_runtime as causal
from ad_diag import e1_v3_population as v3
from ad_diag.e1_v2 import canonical_hash
from ad_diag.util import ROOT, atomic_json, load_json, now, sha

PROTOCOL_IDENTIFIER = "ad-diag-e1-v3-population-amendment-v3.1"
CONTRACT_PATH = ROOT / "artifacts/manifests/e1_v3_population_contract_v3_1.json"
CONTRACT_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v3_population_contract_schema_v3_1.json"
RECORD_SCHEMA_PATH = v3.RECORD_SCHEMA_PATH
MANIFEST_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v3_population_manifest_schema_v3_1.json"
POPULATION_ROOT = v3.POPULATION_ROOT
MANIFEST_PATH = POPULATION_ROOT / "completion_manifest.json"
CANDIDATE_LOCK_PATH = v3.CANDIDATE_LOCK_PATH
ANCHOR_CRITEO = v3.ANCHOR_CRITEO
ANCHOR_BAT = v3.ANCHOR_BAT
PARENT_CONTRACT_PATH = v3.CONTRACT_PATH
FAILURE_PATH = ROOT / "artifacts/manifests/e1_v3_population_failure.json"
LEDGER_PATH = ROOT / "artifacts/cache/e1_v3/one_shot_ledger.json"
RESULT_PATH = ROOT / "artifacts/experiments/E1_v3/result.json"
PROTECTED_RELATIVE_PATHS = causal.PROTECTED_RELATIVE_PATHS
NEW_MASTER_SEED = v3.NEW_MASTER_SEED
INTERVALS = v3.INTERVALS
FAULT_INTERVALS = v3.FAULT_INTERVALS
CAMPAIGNS = 270
ATTEMPT_LIMIT = 100_000
START = datetime(2036, 1, 7, tzinfo=timezone.utc)

FROZEN_INELIGIBILITY_EXCEPTIONS = frozenset(
    {
        "budget exhaustion did not become unavailable",
        "pacing fault exhausted its budget inside its scoring window",
        "telemetry corruption is a causal no-op",
        "delivery fault is a causal no-op",
        "performance fault is a causal no-op",
    }
)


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
    payload = _mapping(load_json(CONTRACT_PATH), "E1-v3.1 population contract")
    schema = _mapping(load_json(CONTRACT_SCHEMA_PATH), "E1-v3.1 contract schema")
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(dict(payload))
    identities = _mapping(payload["identities"], "contract identities")
    actual = {
        "parent_contract_sha256": sha(PARENT_CONTRACT_PATH),
        "failure_record_sha256": sha(FAILURE_PATH),
        "candidate_lock_sha256": sha(CANDIDATE_LOCK_PATH),
        "source_sha256": sha(Path(__file__)),
        "contract_schema_sha256": sha(CONTRACT_SCHEMA_PATH),
        "record_schema_sha256": sha(RECORD_SCHEMA_PATH),
        "manifest_schema_sha256": sha(MANIFEST_SCHEMA_PATH),
        "causal_source_sha256": sha(ROOT / "src/ad_diag/e1_v2_validation_v11_runtime.py"),
    }
    if dict(identities) != actual:
        raise ValueError("E1-v3.1 frozen identity mismatch")
    return payload


def _git_state() -> tuple[str, list[str]]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.splitlines()
    return head, status


def _path_exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def protected_paths_absent() -> None:
    for relative in PROTECTED_RELATIVE_PATHS:
        if _path_exists(ROOT / relative):
            raise PermissionError("protected E10/E11 path exists")


def output_state_absent() -> None:
    terminal_ledgers = (
        LEDGER_PATH,
        LEDGER_PATH.with_name(f"{LEDGER_PATH.name}.accessed.json"),
        LEDGER_PATH.with_name(f"{LEDGER_PATH.name}.complete.json"),
        LEDGER_PATH.with_name(f"{LEDGER_PATH.name}.failed.json"),
    )
    if any(_path_exists(path) for path in (*terminal_ledgers, RESULT_PATH)):
        raise FileExistsError("E1-v3 one-shot ledger or result already exists")


def authorize(freeze_commit: str, contract_sha256: str) -> Mapping[str, object]:
    payload = contract()
    head, status = _git_state()
    if head != freeze_commit or status:
        raise PermissionError("E1-v3.1 construction requires its exact clean freeze commit")
    if sha(CONTRACT_PATH) != contract_sha256:
        raise PermissionError("E1-v3.1 population contract hash mismatch")
    if _path_exists(POPULATION_ROOT):
        raise FileExistsError("E1-v3 population is already published")
    protected_paths_absent()
    output_state_absent()
    return payload


def allocations(payload: Mapping[str, object] | None = None) -> list[dict[str, object]]:
    selected = contract() if payload is None else payload
    return v3.allocations({"population": _mapping(selected["population"], "population")})


def _anchor_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    criteo = pd.read_parquet(ANCHOR_CRITEO).sort_values("campaign").reset_index(drop=True)
    bat = pd.read_parquet(ANCHOR_BAT).dropna().reset_index(drop=True)
    if criteo.empty or bat.empty:
        raise ValueError("public anchor table is empty")
    return criteo, bat


def _profile_for_attempt(
    entry: Mapping[str, object], attempt: int, criteo: pd.DataFrame, bat: pd.DataFrame
) -> causal.AnchorProfile:
    if attempt < 0 or attempt >= ATTEMPT_LIMIT:
        raise ValueError("anchor attempt is outside the frozen bound")
    campaign = str(entry["campaign_id"])
    ordinal = _integer(entry["ordinal"], "ordinal")
    # Attempt zero is byte-for-byte the v3 anchor draw.  Rejections advance a
    # disjoint deterministic ordinal while retaining the campaign identity.
    draw_ordinal = ordinal + attempt * CAMPAIGNS
    generator = deterministic.philox_generator(NEW_MASTER_SEED, campaign, draw_ordinal, "bootstrap")
    c = criteo.iloc[int(generator.integers(0, len(criteo)))]
    b = bat.iloc[int(generator.integers(0, len(bat)))]
    return causal.AnchorProfile(
        supply_expected=max(float(c["impressions"]) / (28 * 96), 1e-4),
        ctr=min(0.4, max(1e-5, float(c["ctr"]))),
        cvr=min(0.8, max(1e-5, float(c["cvr_per_impression"]) / max(float(c["ctr"]), 1e-5))),
        initial_budget=max(float(b["auction_budget"]), 1.0),
        duration_days=min(90.0, max(0.25, float(b["duration_days"]))),
        market_price=max(float(b["price_q50"]), 1e-4),
        archetype=ordinal % 6,
    )


def _allocation(entry: Mapping[str, object]) -> causal.Allocation:
    clean = bool(entry["clean"])
    return causal.Allocation(
        campaign_id=str(entry["campaign_id"]),
        cause="BUDGET_EXHAUSTION" if clean else str(entry["cause"]),
        severity=0.0 if clean else _number(entry["severity"], "severity"),
        onset=_integer(entry["onset"], "onset"),
        seed_namespace="AD_DIAG_E1_V3_VALIDATION_20260906",
    )


def _fresh_campaign_records(
    anchor: causal.AnchorProfile,
    allocation: causal.Allocation,
    start: datetime,
    *,
    stop: int | None = None,
) -> list[dict[str, object]]:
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
        records = causal.campaign_records(anchor, allocation, start)
        return list(records if stop is None else islice(records, stop))
    finally:
        deterministic.philox_generator = original
        causal._detector_hidden_fields = original_hidden_fields


def candidate_passes_frozen_eligibility(
    anchor: causal.AnchorProfile, entry: Mapping[str, object]
) -> bool:
    if bool(entry["clean"]):
        return True
    allocation = _allocation(entry)
    stop = allocation.onset + FAULT_INTERVALS
    records = _fresh_campaign_records(anchor, allocation, START, stop=stop)
    if len(records) != stop:
        raise ValueError("candidate trajectory ended before its frozen fault window")
    try:
        causal.validate_no_op(records, allocation)
    except ValueError as error:
        if str(error) in FROZEN_INELIGIBILITY_EXCEPTIONS:
            return False
        raise
    return True


def _profile_hash(profile: causal.AnchorProfile) -> str:
    return canonical_hash(asdict(profile))


def _staging_path(contract_sha256: str) -> Path:
    return POPULATION_ROOT.with_name(f".{POPULATION_ROOT.name}.staging-v3_1-{contract_sha256[:16]}")


def _load_state(staging: Path, contract_sha256: str) -> tuple[Path, dict[str, object]]:
    staging.mkdir(parents=True, exist_ok=True)
    state_path = staging / "constructor_state.json"
    default: dict[str, object] = {
        "protocol_identifier": PROTOCOL_IDENTIFIER,
        "contract_sha256": contract_sha256,
        "status": "RUNNING",
        "partial": True,
        "accepted_anchors": {},
        "completed": {},
    }
    state = dict(_mapping(load_json(state_path, default), "constructor state"))
    if (
        state.get("protocol_identifier") != PROTOCOL_IDENTIFIER
        or state.get("contract_sha256") != contract_sha256
        or state.get("status") != "RUNNING"
        or state.get("partial") is not True
    ):
        raise RuntimeError("E1-v3.1 staging state identity/status mismatch")
    return state_path, state


def _checkpoint(state_path: Path, state: Mapping[str, object]) -> None:
    atomic_json(state_path, {**state, "updated_at": now()})
    causal._fsync_directory(state_path.parent)


def _select_anchors(
    entries: Sequence[Mapping[str, object]],
    criteo: pd.DataFrame,
    bat: pd.DataFrame,
    state: dict[str, object],
    state_path: Path,
) -> tuple[dict[str, causal.AnchorProfile], list[dict[str, object]]]:
    accepted = dict(_mapping(state["accepted_anchors"], "accepted anchors"))
    profiles: dict[str, causal.AnchorProfile] = {}
    evidence: list[dict[str, object]] = []
    for entry in entries:
        campaign = str(entry["campaign_id"])
        checkpoint = accepted.get(campaign)
        if checkpoint is not None:
            item = _mapping(checkpoint, "accepted anchor checkpoint")
            attempt = _integer(item["attempt"], "anchor attempt")
            profile = _profile_for_attempt(entry, attempt, criteo, bat)
            if item.get("profile_sha256") != _profile_hash(profile):
                raise RuntimeError("E1-v3.1 accepted-anchor checkpoint mismatch")
            if not candidate_passes_frozen_eligibility(profile, entry):
                raise RuntimeError("E1-v3.1 checkpoint no longer passes frozen eligibility")
        else:
            for attempt in range(ATTEMPT_LIMIT):
                profile = _profile_for_attempt(entry, attempt, criteo, bat)
                if candidate_passes_frozen_eligibility(profile, entry):
                    checkpoint = {
                        "ordinal": entry["ordinal"],
                        "campaign_id": campaign,
                        "attempt": attempt,
                        "profile_sha256": _profile_hash(profile),
                    }
                    accepted[campaign] = checkpoint
                    state["accepted_anchors"] = accepted
                    _checkpoint(state_path, state)
                    break
            else:
                raise RuntimeError("E1-v3.1 anchor rejection sampler exhausted its bound")
        profiles[campaign] = profile
        evidence.append(dict(_mapping(checkpoint, "accepted anchor")))
    return profiles, evidence


def _write_shard(
    path: Path,
    entry: Mapping[str, object],
    anchor: causal.AnchorProfile,
    validator: Draft202012Validator,
) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    allocation = _allocation(entry)
    generated = _fresh_campaign_records(anchor, allocation, START)
    if not bool(entry["clean"]):
        causal.validate_no_op(generated, allocation)
    temporary = path.with_suffix(path.suffix + ".tmp")
    digest = hashlib.sha256()
    try:
        with temporary.open("xb") as handle:
            for row in generated:
                public = v3._public_record(row, entry)
                validator.validate(public)
                encoded = v3._json_line(public)
                handle.write(encoded)
                digest.update(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        if len(generated) != INTERVALS:
            raise ValueError("E1-v3.1 campaign shard row count mismatch")
        os.replace(temporary, path)
        causal._fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "path": path.name,
        "size": path.stat().st_size,
        "sha256": digest.hexdigest(),
        "rows": INTERVALS,
    }


def construct(freeze_commit: str, contract_sha256: str) -> Mapping[str, object]:
    payload = authorize(freeze_commit, contract_sha256)
    entries = allocations(payload)
    staging = _staging_path(contract_sha256)
    state_path, state = _load_state(staging, contract_sha256)
    with causal.production_singleton(ROOT):
        criteo, bat = _anchor_tables()
        profiles, anchor_evidence = _select_anchors(entries, criteo, bat, state, state_path)
        completed = dict(_mapping(state["completed"], "completed shard checkpoints"))
        validator = Draft202012Validator(
            _mapping(load_json(RECORD_SCHEMA_PATH), "record schema"),
            format_checker=FormatChecker(),
        )
        for entry in entries:
            name = f"campaign-{_integer(entry['ordinal'], 'ordinal'):06d}.jsonl"
            path = staging / name
            checkpoint = completed.get(name)
            if checkpoint is not None:
                item = _mapping(checkpoint, "shard checkpoint")
                if (
                    not path.is_file()
                    or path.stat().st_size != item["size"]
                    or sha(path) != item["sha256"]
                ):
                    raise RuntimeError("E1-v3.1 staged shard checkpoint mismatch")
                continue
            completed[name] = _write_shard(
                path, entry, profiles[str(entry["campaign_id"])], validator
            )
            state["completed"] = completed
            _checkpoint(state_path, state)

        inventory = [
            dict(_mapping(completed[name], "inventory entry")) for name in sorted(completed)
        ]
        if (
            len(inventory) != 270
            or sum(_integer(item["rows"], "inventory rows") for item in inventory) != 725_760
        ):
            raise ValueError("E1-v3.1 completed inventory cardinality mismatch")
        counts = Counter(str(entry["cause"]) for entry in entries)
        severity_counts = Counter(str(entry["severity"]) for entry in entries if not entry["clean"])
        allocation_identity = canonical_hash({"allocations": entries, "anchors": anchor_evidence})
        population_identity = canonical_hash(
            {
                "contract_sha256": contract_sha256,
                "candidate_lock_sha256": sha(CANDIDATE_LOCK_PATH),
                "allocation_identity": allocation_identity,
                "inventory": inventory,
            }
        )
        manifest = {
            "kind": "e1_v3_validation_population",
            "schema_version": "e1-v3-population-v3.1",
            "status": "COMPLETE",
            "partial": False,
            "successful_completion": True,
            "created_at": now(),
            "construction_commit": freeze_commit,
            "contract_sha256": contract_sha256,
            "candidate_lock_sha256": sha(CANDIDATE_LOCK_PATH),
            "record_schema_sha256": sha(RECORD_SCHEMA_PATH),
            "population_identity": population_identity,
            "allocation_identity": allocation_identity,
            "seed_namespace": "AD_DIAG_E1_V3_VALIDATION_20260906",
            "master_seed": NEW_MASTER_SEED,
            "rows": 725_760,
            "campaigns": 270,
            "fault_campaigns": 180,
            "clean_campaigns": 90,
            "family_counts": dict(sorted(counts.items())),
            "severity_counts": dict(
                sorted(severity_counts.items(), key=lambda item: float(item[0]))
            ),
            "anchor_attempts": anchor_evidence,
            "inventory": inventory,
            "aggregate_inventory_sha256": canonical_hash(inventory),
            "campaign_ids_sha256": canonical_hash(
                sorted(str(item["campaign_id"]) for item in entries)
            ),
            "validation_evaluated": False,
            "validation_access_count": 0,
            "E10_accessed": False,
            "E11_accessed": False,
        }
        schema = _mapping(load_json(MANIFEST_SCHEMA_PATH), "manifest schema")
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(manifest)
        atomic_json(staging / "completion_manifest.json", manifest)
        state["status"] = "COMPLETE"
        state["partial"] = False
        atomic_json(state_path, {**state, "updated_at": now()})
        causal._fsync_directory(staging)
        os.replace(staging, POPULATION_ROOT)
        causal._fsync_directory(POPULATION_ROOT.parent)
    return {
        "status": "PUBLISHED",
        "population_manifest_sha256": sha(MANIFEST_PATH),
        "population_identity": population_identity,
        "rows": 725_760,
        "campaigns": 270,
        "validation_evaluated": False,
        "validation_access_count": 0,
    }


def _verify_record_stream(
    entries: Sequence[Mapping[str, object]], inventory: Sequence[Mapping[str, object]]
) -> None:
    validator = Draft202012Validator(
        _mapping(load_json(RECORD_SCHEMA_PATH), "record schema"), format_checker=FormatChecker()
    )
    expected_names = {f"campaign-{index:06d}.jsonl" for index in range(CAMPAIGNS)}
    actual_names = {path.name for path in POPULATION_ROOT.iterdir()}
    if actual_names != expected_names | {"completion_manifest.json", "constructor_state.json"}:
        raise ValueError("E1-v3.1 population canonical inventory mismatch")
    for entry, item in zip(entries, inventory, strict=True):
        path = POPULATION_ROOT / str(item["path"])
        if not path.is_file() or path.stat().st_size != item["size"] or sha(path) != item["sha256"]:
            raise ValueError("E1-v3.1 population shard identity mismatch")
        rows = 0
        saw_budget_zero = False
        with path.open("r", encoding="utf8") as handle:
            for index, line in enumerate(handle):
                row = _mapping(json.loads(line), "population record")
                validator.validate(dict(row))
                if row["campaign_id"] != entry["campaign_id"]:
                    raise ValueError("E1-v3.1 campaign isolation mismatch")
                expected_time = START + timedelta(minutes=15 * index)
                if row["timestamp"] != expected_time.isoformat():
                    raise ValueError("E1-v3.1 temporal coverage mismatch")
                if row["cause"] != entry["cause"] or _number(
                    row["severity"], "record severity"
                ) != _number(entry["severity"], "allocation severity"):
                    raise ValueError("E1-v3.1 frozen cell mismatch")
                if (
                    entry["cause"] == "BUDGET_EXHAUSTION"
                    and _integer(entry["onset"], "onset")
                    <= index
                    < _integer(entry["onset"], "onset") + FAULT_INTERVALS
                    and _number(row["remaining_budget"], "remaining budget") == 0.0
                ):
                    saw_budget_zero = True
                rows += 1
        if rows != INTERVALS:
            raise ValueError("E1-v3.1 shard row count mismatch")
        if entry["cause"] == "BUDGET_EXHAUSTION" and not saw_budget_zero:
            raise ValueError("E1-v3.1 budget causal invariant mismatch")


def verify_population() -> Mapping[str, object]:
    payload = _mapping(load_json(MANIFEST_PATH), "E1-v3.1 population manifest")
    schema = _mapping(load_json(MANIFEST_SCHEMA_PATH), "population manifest schema")
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(dict(payload))
    frozen = contract()
    if payload["contract_sha256"] != sha(CONTRACT_PATH):
        raise ValueError("E1-v3.1 manifest contract mismatch")
    if payload["candidate_lock_sha256"] != sha(CANDIDATE_LOCK_PATH):
        raise ValueError("E1-v3.1 manifest candidate-lock mismatch")
    entries = allocations(frozen)
    inventory = [
        dict(_mapping(item, "inventory entry"))
        for item in _sequence(payload["inventory"], "inventory")
    ]
    anchors = [
        dict(_mapping(item, "anchor attempt"))
        for item in _sequence(payload["anchor_attempts"], "anchors")
    ]
    if canonical_hash(inventory) != payload["aggregate_inventory_sha256"]:
        raise ValueError("E1-v3.1 inventory hash mismatch")
    if (
        canonical_hash({"allocations": entries, "anchors": anchors})
        != payload["allocation_identity"]
    ):
        raise ValueError("E1-v3.1 allocation identity mismatch")
    criteo, bat = _anchor_tables()
    for entry, item in zip(entries, anchors, strict=True):
        if item["campaign_id"] != entry["campaign_id"] or item["ordinal"] != entry["ordinal"]:
            raise ValueError("E1-v3.1 anchor allocation order mismatch")
        profile = _profile_for_attempt(entry, _integer(item["attempt"], "attempt"), criteo, bat)
        if _profile_hash(profile) != item["profile_sha256"]:
            raise ValueError("E1-v3.1 anchor profile identity mismatch")
        if not candidate_passes_frozen_eligibility(profile, entry):
            raise ValueError("E1-v3.1 frozen eligibility verification failed")
    _verify_record_stream(entries, inventory)
    return {
        "status": "VERIFIED",
        "population_manifest_sha256": sha(MANIFEST_PATH),
        "population_identity": payload["population_identity"],
        "allocation_identity": payload["allocation_identity"],
        "rows": payload["rows"],
        "campaigns": payload["campaigns"],
        "validation_evaluated": False,
        "validation_access_count": 0,
        "detector_performance_computed": False,
        "E10_accessed": False,
        "E11_accessed": False,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="E1-v3.1 population constructor/verifier")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify-contract")
    constructor = commands.add_parser("construct")
    constructor.add_argument("--freeze-commit", required=True)
    constructor.add_argument("--contract-sha256", required=True)
    commands.add_parser("verify-population")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    options = _parser().parse_args(argv)
    if options.command == "verify-contract":
        contract()
        output: object = {"status": "FROZEN", "contract_sha256": sha(CONTRACT_PATH)}
    elif options.command == "construct":
        output = construct(options.freeze_commit, options.contract_sha256)
    else:
        output = verify_population()
    print(json.dumps(output, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
