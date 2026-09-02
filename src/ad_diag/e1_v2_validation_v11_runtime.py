"""Production-capable, but explicitly invoked, E1-v2 validation runtime.

The public functions operate on caller-supplied roots so tests can use only
temporary synthetic fixtures.  The CLI is the only code that supplies the
repository production roots, and it requires an explicit subcommand.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import stat
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

import numpy as np
from jsonschema import Draft202012Validator, FormatChecker

from ad_diag import e1_v2_validation_determinism_v10_1 as deterministic
from ad_diag import e1_v2_validation_science_v10 as science
from ad_diag.util import load_json

V11_PROTOCOL = "ad-diag-e1-v2-validation-execution-v11"
NUMPY_VERSION = "2.2.6"
REQUIRED_GPU = "NVIDIA GeForce RTX 4090 Laptop GPU"
REQUIRED_LIGHTGBM_SHA256 = "301c2199de0bc2d5e40dfd45bcdeb0241ff3a7c32a26dccc8835d368b4e42cb9"
POPULATION_ROWS = 322_560
CAMPAIGNS = 120
INTERVALS_PER_CAMPAIGN = 2_688
FAULT_INTERVALS = 96
FAMILIES = ("D0", "D1", "D2", "D3", "D4", "D5")
PROTECTED_RELATIVE_PATHS = (
    "artifacts/experiments/E10",
    "artifacts/experiments/E11",
    "data/final/e10",
)


@dataclass(frozen=True)
class ExecutionRoots:
    repository: Path
    population: Path
    population_manifest: Path
    ledger: Path
    result: Path
    staging_parent: Path


@dataclass(frozen=True)
class AnchorProfile:
    supply_expected: float
    ctr: float
    cvr: float
    initial_budget: float
    duration_days: float
    market_price: float
    archetype: int = 0


@dataclass(frozen=True)
class Allocation:
    campaign_id: str
    cause: str
    severity: float
    onset: int
    seed_namespace: str


def canonical_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf8")
    ).hexdigest()


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), default=str) + "\n").encode(
        "utf8"
    )


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_json_fsync(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(_json_bytes(value))
        handle.flush()
        os.fsync(handle.fileno())


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be an object")
    return value


def _record_number(record: Mapping[str, object], field: str) -> float:
    value = record[field]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"record field {field} must be a finite number")
    return float(value)


def _record_integer(record: Mapping[str, object], field: str) -> int:
    value = record[field]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"record field {field} must be an integer")
    return value


def _detector_visible_fields() -> tuple[str, ...]:
    manifest = science.validate_manifest()
    observability = _mapping(manifest["observability_contract"], "observability contract")
    return tuple(
        str(value)
        for value in _sequence(observability["detector_visible_fields"], "visible fields")
    )


def _detector_hidden_fields() -> tuple[str, ...]:
    manifest = science.validate_manifest()
    observability = _mapping(manifest["observability_contract"], "observability contract")
    return tuple(
        str(value)
        for value in _sequence(observability["detector_hidden_ground_truth"], "hidden fields")
    )


def _sequence(value: object, name: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be an array")
    return value


def production_roots(repository: Path) -> ExecutionRoots:
    cache = repository / "artifacts/cache/e1_v2"
    return ExecutionRoots(
        repository=repository,
        population=repository / "data/prepared/e1_v2_validation",
        population_manifest=repository / "data/prepared/e1_v2_validation_manifest.json",
        ledger=cache / "one_shot_ledger.json",
        result=repository / "artifacts/experiments/E1_v2/result.json",
        staging_parent=repository / "data/prepared",
    )


def protected_paths_absent(repository: Path) -> None:
    for relative in PROTECTED_RELATIVE_PATHS:
        if (repository / relative).exists():
            raise PermissionError("protected E10/E11 path exists")


def validation_outputs_absent(roots: ExecutionRoots) -> None:
    for path in (roots.population, roots.population_manifest, roots.ledger, roots.result):
        if path.exists() or path.is_symlink():
            raise FileExistsError("validation, ledger, or result output already exists")


def _repository_identity(repository: Path) -> str:
    return canonical_hash(
        {"repository": repository.resolve(strict=True).as_posix(), "v11": V11_PROTOCOL}
    )


def production_lock_path(repository: Path) -> Path:
    return Path("/tmp") / f"ad-diag-e1-v11-{_repository_identity(repository)[:32]}.lock"


@contextmanager
def production_singleton(repository: Path) -> Iterator[Mapping[str, object]]:
    """The OS flock is authoritative; no command-line process scanning is used."""
    path = production_lock_path(repository)
    flags = os.O_RDWR | os.O_CREAT | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags, 0o600)
    except OSError as error:
        raise RuntimeError("v11 singleton lock path is unsafe or unavailable") from error
    locked = False
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid():
            raise RuntimeError("v11 singleton lock must be an owned regular file")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                "another v11 constructor/evaluator holds the production lock"
            ) from error
        locked = True
        binding = {
            "primitive": "fcntl.flock(LOCK_EX|LOCK_NB)",
            "path_identity": _repository_identity(repository),
            "pid": os.getpid(),
            "acquired_before_mutation": True,
        }
        os.ftruncate(descriptor, 0)
        os.write(descriptor, _json_bytes(binding))
        os.fsync(descriptor)
        yield binding
    finally:
        if locked:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def validate_frozen_identities(repository: Path, execution_manifest: Mapping[str, object]) -> None:
    """Fail before sources or population data are opened."""
    if np.__version__ != NUMPY_VERSION:
        raise RuntimeError("v11 requires NumPy 2.2.6")
    deterministic.validate_manifest(root=repository)
    science.validate_manifest(root=repository)
    bindings = _mapping(execution_manifest["frozen_bindings"], "frozen bindings")
    expected = {
        "v9_candidate_lock_sha256": "5e02396ed44760212a474807626bc3acb01eb2fe58e2d9f101519da77a0c350a",
        "v9_completion_marker_sha256": "f77d486941f93a57f5427705527043ab084d2183d8880497c8c6d4d48b73bdd6",
        "v10_manifest_sha256": "20b99afb8ae4b940cd0c6c04f9e004c7f3b703e238b6ad252f1c3a4fe6db697c",
        "v10_1_manifest_sha256": "be5986eced86f5710362432f671c452750a62bf31e49324da393b96a8e5060a6",
    }
    if {key: bindings.get(key) for key in expected} != expected:
        raise ValueError("v11 frozen parent identity mismatch")


def onset_for_slot(slot: int) -> int:
    if not 0 <= slot < CAMPAIGNS:
        raise ValueError("campaign slot is outside the frozen population")
    payload = f"ad-diag:e1-v2:fault:v1\0{795248930}\0{slot}".encode()
    return 1344 + int.from_bytes(hashlib.sha256(payload).digest()[:2], "big") % 672


def frozen_allocations(eligible: Callable[[str, str, float], bool]) -> tuple[Allocation, ...]:
    accepted = deterministic.allocate_campaigns(eligible, accepted_count=CAMPAIGNS)
    return tuple(
        Allocation(
            campaign_id=campaign_id,
            cause=cause,
            severity=severity,
            onset=onset_for_slot(slot),
            seed_namespace=f"ad-diag:e1-v2:v10:validation:{slot}",
        )
        for slot, (campaign_id, cause, severity) in enumerate(accepted)
    )


def allocation_counts(
    allocations: Sequence[Allocation],
) -> tuple[Mapping[str, int], Mapping[str, int]]:
    causes = Counter(item.cause for item in allocations)
    severity = Counter(str(item.severity) for item in allocations)
    expected_causes = (14, 14, 14, 13, 13, 13, 13, 13, 13)
    if tuple(causes[label] for label in science.CANONICAL_LABELS) != expected_causes:
        raise ValueError("v11 cause allocation is not the frozen maximal balance")
    if len(allocations) != CAMPAIGNS or set(severity.values()) != {6}:
        raise ValueError("v11 severity allocation differs from v10.1")
    return dict(causes), dict(severity)


def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    if not math.isfinite(value):
        raise ValueError("causal probability/value must be finite")
    return min(upper, max(lower, float(value)))


def _expected_delivery(
    supply: float,
    targeting: float,
    deal: float,
    available: int,
    pacing: float,
    win: float,
    render: float,
) -> float:
    return max(0.0, supply) * targeting * deal * available * pacing * win * render


def _baseline_state(
    anchor: AnchorProfile, allocation: Allocation, interval: int
) -> dict[str, float | int]:
    day_fraction = interval / 96.0
    temporal = 0.75 + 0.25 * math.sin(2 * math.pi * ((interval % 96) / 96.0)) ** 2
    supply = max(anchor.supply_expected * temporal, 1e-4)
    market = max(anchor.market_price, 1e-4)
    auction = deterministic.philox_generator(
        2026090101, allocation.campaign_id, interval, "auction_win"
    )
    competition = max(market * float(auction.lognormal(0.0, 0.08)), 1e-4)
    bid = competition * float(auction.lognormal(0.08, 0.10))
    win = _clamp(1.0 / (1.0 + math.exp(-5.0 * (bid / competition - 1.0))), 0.01, 0.99)
    initial = max(anchor.initial_budget, 1.0)
    # This state is overwritten recursively by the campaign generator for RB/A/P.
    return {
        "S": supply,
        "T": _clamp(
            float(
                deterministic.philox_generator(
                    2026090101, allocation.campaign_id, interval, "targeting"
                ).normal(0.88, 0.025)
            ),
            0.70,
            0.99,
        ),
        "D": _clamp(
            float(
                deterministic.philox_generator(
                    2026090101, allocation.campaign_id, interval, "deal"
                ).normal(0.93, 0.02)
            ),
            0.75,
            1.0,
        ),
        "B": bid,
        "C": competition,
        "W": win,
        "R": 1.0,
        "CTR": _clamp(anchor.ctr, 1e-5, 0.4),
        "CVR": _clamp(anchor.cvr, 1e-5, 0.8),
        "initial_budget": initial,
        "duration_days": _clamp(anchor.duration_days, 0.25, 90.0),
        "archetype": anchor.archetype,
        "day_fraction": day_fraction,
    }


def _fault_state(
    base: Mapping[str, float | int], allocation: Allocation, active: bool, remaining: float
) -> dict[str, float | int]:
    value = dict(base)
    value["RB"] = remaining
    value["A"] = int(remaining > 0)
    value["P"] = _clamp(
        0.55 + 0.42 * remaining / max(float(base["initial_budget"]), 1.0), 0.05, 0.98
    )
    if not active:
        return value
    severity = allocation.severity
    cause = allocation.cause
    if cause == "PACING_THROTTLE":
        value["P"] = _clamp(float(value["P"]) * (1.0 - severity))
    elif cause == "UNDER_BIDDING":
        value["B"] = max(1e-4, float(value["B"]) * (1.0 - severity))
        value["W"] = _clamp(
            1.0
            / (
                1.0
                + math.exp(
                    -(math.log(float(value["B"]) + 1e-9) - math.log(float(value["C"]) + 1e-9))
                )
            ),
            0.0,
            1.0,
        )
    elif cause == "COMPETITION_SHOCK":
        value["C"] = float(value["C"]) / (1.0 - severity)
        value["W"] = _clamp(
            1.0
            / (
                1.0
                + math.exp(
                    -(math.log(float(value["B"]) + 1e-9) - math.log(float(value["C"]) + 1e-9))
                )
            ),
            0.0,
            1.0,
        )
    elif cause == "SUPPLY_COLLAPSE":
        value["S"] = float(value["S"]) * (1.0 - severity)
    elif cause == "DEAL_ELIGIBILITY_FAILURE":
        value["D"] = float(value["D"]) * (1.0 - severity)
    elif cause == "TARGETING_RESTRICTION":
        value["T"] = float(value["T"]) * (1.0 - severity)
    elif cause == "PERFORMANCE_REGIME_SHIFT":
        value["CTR"] = float(value["CTR"]) * (1.0 - severity)
        value["CVR"] = float(value["CVR"]) * (1.0 - severity)
    return value


def _draw_counts(
    state: Mapping[str, float | int], allocation: Allocation, interval: int
) -> deterministic.ThinningCounts:
    return deterministic.sequential_thinning(
        master_seed=2026090101,
        campaign_id=allocation.campaign_id,
        interval_index=interval,
        supply_expected=float(state["S"]),
        targeting_probability=float(state["T"]),
        deal_probability=float(state["D"]),
        remaining_budget=float(state["RB"]),
        pacing_probability=float(state["P"]),
        win_probability=float(state["W"]),
        render_probability=float(state["R"]),
        ctr=float(state["CTR"]),
        cvr=float(state["CVR"]),
    )


def _spend(state: Mapping[str, float | int], counts: deterministic.ThinningCounts) -> float:
    expected = max(
        float(state["S"]) * float(state["T"]) * float(state["P"]) * float(state["W"]),
        1.0,
    )
    return deterministic.spend_true(
        remaining_budget=float(state["RB"]),
        initial_budget=float(state["initial_budget"]),
        duration_days=float(state["duration_days"]),
        expected_wins=expected,
        won_count=counts.won,
    )


def campaign_records(
    anchor: AnchorProfile, allocation: Allocation, start: datetime
) -> Iterator[dict[str, object]]:
    """Yield detector-visible rows plus hidden ground truth; caller must split them."""
    baseline_rb = max(anchor.initial_budget, 1.0)
    fault_rb = baseline_rb
    fault_end = allocation.onset + FAULT_INTERVALS
    for interval in range(INTERVALS_PER_CAMPAIGN):
        active = allocation.onset <= interval < fault_end
        base = _baseline_state(anchor, allocation, interval)
        if allocation.cause == "BUDGET_EXHAUSTION" and active and interval == allocation.onset:
            fault_rb = max(0.0, baseline_rb * (1.0 - allocation.severity))
        baseline_state = _fault_state(base, allocation, False, baseline_rb)
        fault_state = _fault_state(base, allocation, active, fault_rb)
        baseline_counts = _draw_counts(baseline_state, allocation, interval)
        fault_counts = _draw_counts(fault_state, allocation, interval)
        baseline_spend = _spend(baseline_state, baseline_counts)
        fault_spend = _spend(fault_state, fault_counts)
        baseline_rb = max(0.0, baseline_rb - baseline_spend)
        fault_rb = max(0.0, fault_rb - fault_spend)
        telemetry_counts = fault_counts
        reported_spend = fault_spend
        if active and allocation.cause == "TELEMETRY_CORRUPTION":
            factor = 1.0 - allocation.severity
            telemetry_counts = deterministic.ThinningCounts(
                supply=fault_counts.supply,
                targeted=fault_counts.targeted,
                deal=fault_counts.deal,
                budget_available=fault_counts.budget_available,
                paced=fault_counts.paced,
                won=fault_counts.won,
                impressions=math.floor(fault_counts.impressions * factor),
                clicks=math.floor(fault_counts.clicks * factor),
                conversions=math.floor(fault_counts.conversions * factor),
            )
            reported_spend = fault_spend * factor
        timestamp = start + timedelta(minutes=15 * interval)
        baseline_expected = _expected_delivery(
            float(baseline_state["S"]),
            float(baseline_state["T"]),
            float(baseline_state["D"]),
            int(baseline_state["A"]),
            float(baseline_state["P"]),
            float(baseline_state["W"]),
            float(baseline_state["R"]),
        )
        fault_expected = _expected_delivery(
            float(fault_state["S"]),
            float(fault_state["T"]),
            float(fault_state["D"]),
            int(fault_state["A"]),
            float(fault_state["P"]),
            float(fault_state["W"]),
            float(fault_state["R"]),
        )
        yield {
            "timestamp": timestamp.isoformat(),
            "campaign_identity": allocation.campaign_id,
            "campaign_archetype": int(base["archetype"]),
            "available_supply": telemetry_counts.supply,
            "eligible_requests": telemetry_counts.targeted,
            "submitted_bids": telemetry_counts.paced,
            "wins": telemetry_counts.won,
            "impressions": telemetry_counts.impressions,
            "avg_bid": float(fault_state["B"]),
            "market_price": float(fault_state["C"]),
            "win_rate": telemetry_counts.won / max(telemetry_counts.paced, 1),
            "target_spend": float(base["initial_budget"])
            / max(float(base["duration_days"]) * 96.0, 1.0),
            "actual_spend": reported_spend,
            "remaining_budget": fault_rb,
            "pacing_multiplier": float(fault_state["P"]),
            "deal_match_rate": float(fault_state["D"]),
            "targeting_coverage": float(fault_state["T"]),
            "clicks": telemetry_counts.clicks,
            "conversions": telemetry_counts.conversions,
            "ctr": telemetry_counts.clicks / max(telemetry_counts.impressions, 1),
            "cvr": telemetry_counts.conversions / max(telemetry_counts.clicks, 1),
            "canonical_cause_label": allocation.cause,
            "causal_node": science.CANONICAL_NODES[
                science.CANONICAL_LABELS.index(allocation.cause)
            ],
            "fault_onset": allocation.onset,
            "fault_end_exclusive": fault_end,
            "severity": allocation.severity,
            "I_true": fault_counts.impressions,
            "Click_true": fault_counts.clicks,
            "Conversion_true": fault_counts.conversions,
            "Spend_true": fault_spend,
            "RB_true": fault_rb,
            "A_true": int(fault_rb > 0),
            "baseline_expected_delivery": baseline_expected,
            "fault_expected_delivery": fault_expected,
            "baseline_I_true": baseline_counts.impressions,
            "baseline_Click_true": baseline_counts.clicks,
            "baseline_Conversion_true": baseline_counts.conversions,
            "baseline_expected_clicks": baseline_expected * float(baseline_state["CTR"]),
            "fault_expected_clicks": fault_expected * float(fault_state["CTR"]),
            "baseline_expected_conversions": baseline_expected
            * float(baseline_state["CTR"])
            * float(baseline_state["CVR"]),
            "fault_expected_conversions": fault_expected
            * float(fault_state["CTR"])
            * float(fault_state["CVR"]),
            "affected_telemetry_channels": ["impressions", "clicks", "conversions", "actual_spend"]
            if allocation.cause == "TELEMETRY_CORRUPTION"
            else [],
            "detector_hidden_fields": list(_detector_hidden_fields()),
        }


def validate_no_op(records: Sequence[Mapping[str, object]], allocation: Allocation) -> None:
    fault = records[allocation.onset : allocation.onset + FAULT_INTERVALS]
    if len(fault) != FAULT_INTERVALS:
        raise ValueError("fault window has wrong cardinality")
    if allocation.cause == "BUDGET_EXHAUSTION" and not any(
        _record_integer(row, "A_true") == 0 for row in fault
    ):
        raise ValueError("budget exhaustion did not become unavailable")
    if allocation.cause == "PACING_THROTTLE" and not all(
        _record_number(row, "RB_true") > 0 for row in fault
    ):
        raise ValueError("pacing fault exhausted its budget inside its scoring window")
    if allocation.cause == "TELEMETRY_CORRUPTION" and not any(
        bool(row["affected_telemetry_channels"]) for row in fault
    ):
        raise ValueError("telemetry corruption is a causal no-op")
    delivery_causes = {
        "SUPPLY_COLLAPSE",
        "PACING_THROTTLE",
        "UNDER_BIDDING",
        "COMPETITION_SHOCK",
        "DEAL_ELIGIBILITY_FAILURE",
        "TARGETING_RESTRICTION",
    }
    if allocation.cause in delivery_causes:
        delta = sum(
            abs(
                _record_number(row, "baseline_expected_delivery")
                - _record_number(row, "fault_expected_delivery")
            )
            for row in fault
        )
        if delta <= 1e-9:
            raise ValueError("delivery fault is a causal no-op")
    if allocation.cause == "PERFORMANCE_REGIME_SHIFT":
        if any(
            _record_integer(row, "I_true") != _record_integer(row, "baseline_I_true")
            for row in fault
        ):
            raise ValueError("performance fault changed latent impressions")
        clicks = sum(
            abs(
                _record_number(row, "fault_expected_clicks")
                - _record_number(row, "baseline_expected_clicks")
            )
            for row in fault
        )
        conversions = sum(
            abs(
                _record_number(row, "fault_expected_conversions")
                - _record_number(row, "baseline_expected_conversions")
            )
            for row in fault
        )
        if clicks == 0 and conversions == 0:
            raise ValueError("performance fault is a causal no-op")
    if allocation.cause == "TELEMETRY_CORRUPTION" and any(
        _record_integer(row, "I_true") != _record_integer(row, "baseline_I_true") for row in fault
    ):
        raise ValueError("telemetry corruption changed latent delivery")


def validate_cuda_backend(identity: Mapping[str, object]) -> None:
    required = {
        "device_type": "cuda",
        "gpu_device_id": 0,
        "num_gpu": 1,
        "device_name": REQUIRED_GPU,
        "lightgbm_version": "4.7.0",
        "lightgbm_library_sha256": REQUIRED_LIGHTGBM_SHA256,
    }
    if {key: identity.get(key) for key in required} != required:
        raise RuntimeError("v11 CUDA/LightGBM identity mismatch or fallback")


def detector_visible(record: Mapping[str, object]) -> dict[str, object]:
    return {name: record[name] for name in _detector_visible_fields()}


def _same_filesystem(left: Path, right: Path) -> bool:
    return left.stat().st_dev == right.stat().st_dev


def _validate_row_shape(record: Mapping[str, object]) -> None:
    visible = detector_visible(record)
    if set(visible) != set(_detector_visible_fields()):
        raise ValueError("detector visible feature schema mismatch")
    if not isinstance(record["I_true"], int) or int(record["I_true"]) < 0:
        raise ValueError("latent count is invalid")


def _validate_schema(schema_path: Path, value: Mapping[str, object]) -> None:
    schema = load_json(schema_path)
    if not isinstance(schema, Mapping):
        raise TypeError("v11 schema must be an object")
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(dict(value))


def publish_synthetic_population(
    roots: ExecutionRoots,
    allocations: Sequence[Allocation],
    anchors: Mapping[str, AnchorProfile],
    start: datetime,
    *,
    failure_hook: Callable[[str], None] | None = None,
    schema_root: Path | None = None,
    _testing_expected_rows: int = POPULATION_ROWS,
    _testing_expected_campaigns: int = CAMPAIGNS,
) -> Mapping[str, object]:
    """Internal production algorithm; tests pass temporary roots only.

    Production invocation is gated by the CLI, never by this helper.
    """
    validation_outputs_absent(roots)
    protected_paths_absent(roots.repository)
    if _testing_expected_campaigns == CAMPAIGNS:
        allocation_counts(allocations)
    elif len(allocations) != _testing_expected_campaigns:
        raise ValueError("synthetic fixture campaign count mismatch")
    if not _same_filesystem(roots.staging_parent, roots.population.parent):
        raise RuntimeError("staging and population destination must share a filesystem")
    stage = roots.staging_parent / f".e1-v11-stage-{uuid4().hex}"
    if stage.exists():
        raise RuntimeError("unexpected existing v11 staging path")
    stage.mkdir(parents=False)
    try:
        if failure_hook:
            failure_hook("staging_created")
        data_path = stage / "population.jsonl"
        rows = 0
        hashes = hashlib.sha256()
        with data_path.open("wb") as handle:
            for allocation in allocations:
                campaign_rows = list(
                    campaign_records(anchors[allocation.campaign_id], allocation, start)
                )
                validate_no_op(campaign_rows, allocation)
                for record in campaign_rows:
                    _validate_row_shape(record)
                    if schema_root is not None:
                        _validate_schema(
                            schema_root
                            / "artifacts/manifests/e1_v2_validation_record_schema_v11.json",
                            record,
                        )
                    encoded = _json_bytes(record)
                    handle.write(encoded)
                    hashes.update(encoded)
                    rows += 1
            handle.flush()
            os.fsync(handle.fileno())
        if rows != _testing_expected_rows:
            raise ValueError("v11 population row count mismatch")
        if failure_hook:
            failure_hook("rows_written")
        manifest = {
            "kind": "e1_v2_validation_population_v11",
            "status": "COMPLETE",
            "partial": False,
            "protocol_identifier": V11_PROTOCOL,
            "rows": rows,
            "campaigns": len(allocations),
            "intervals_per_campaign": INTERVALS_PER_CAMPAIGN,
            "population_sha256": hashes.hexdigest(),
            "allocation_sha256": canonical_hash([asdict(item) for item in allocations]),
            "start": start.isoformat(),
            "validation_accessed": False,
            "E10_accessed": False,
            "E11_accessed": False,
        }
        if schema_root is not None:
            _validate_schema(
                schema_root
                / "artifacts/manifests/e1_v2_validation_population_manifest_schema_v11.json",
                manifest,
            )
        _write_json_fsync(stage / "manifest.json", manifest)
        if failure_hook:
            failure_hook("manifest_written")
        # Publish the complete directory first, then atomically bind its manifest.
        os.replace(stage, roots.population)
        _fsync_directory(roots.population.parent)
        _write_json_fsync(
            roots.population_manifest.with_name(f".{roots.population_manifest.name}.tmp"), manifest
        )
        os.replace(
            roots.population_manifest.with_name(f".{roots.population_manifest.name}.tmp"),
            roots.population_manifest,
        )
        _fsync_directory(roots.population_manifest.parent)
        return manifest
    finally:
        # Interrupted staging is deliberately retained for explicit forensic rejection.
        pass


def claim_one_shot(
    roots: ExecutionRoots,
    binding: Mapping[str, object],
    *,
    before_read: Callable[[], None] | None = None,
    ledger_schema: Path | None = None,
) -> Mapping[str, object]:
    """Durably consume the authorization before the caller can read validation."""
    if roots.ledger.exists() or roots.ledger.is_symlink():
        raise PermissionError("one-shot authorization was already claimed")
    required = {
        "v9_lock_sha256",
        "v9_marker_sha256",
        "v10_manifest_sha256",
        "v10_1_manifest_sha256",
        "v11_execution_sha256",
        "population_manifest_sha256",
        "primary_candidate_identity",
        "family_representatives",
        "cuda",
    }
    if set(binding) != required:
        raise ValueError("one-shot binding is incomplete")
    ledger = {
        "kind": "e1_v2_validation_one_shot_v11",
        "state": "IN_PROGRESS",
        "validation_accessed": False,
        "E10_accessed": False,
        "E11_accessed": False,
        "binding": dict(binding),
        "run_identity": canonical_hash({"binding": binding, "nonce": uuid4().hex}),
    }
    if ledger_schema is not None:
        _validate_schema(ledger_schema, ledger)
    temporary = roots.ledger.with_name(f".{roots.ledger.name}.{uuid4().hex}.tmp")
    _write_json_fsync(temporary, ledger)
    try:
        os.link(temporary, roots.ledger)
    except FileExistsError as error:
        raise PermissionError("one-shot authorization was concurrently claimed") from error
    finally:
        if temporary.exists():
            temporary.unlink()
    _fsync_directory(roots.ledger.parent)
    if before_read:
        before_read()
    return ledger


def terminal_ledger(
    roots: ExecutionRoots, ledger: Mapping[str, object], state: str, *, validation_accessed: bool
) -> Mapping[str, object]:
    if state not in {"COMPLETE", "FAILED", "INTERRUPTED"}:
        raise ValueError("invalid terminal one-shot state")
    if not roots.ledger.exists():
        raise RuntimeError("cannot transition an absent ledger")
    updated = dict(ledger)
    updated["state"] = state
    updated["validation_accessed"] = validation_accessed
    # Never replace the original claim: terminal audit records are append-only siblings.
    terminal = roots.ledger.with_name(f"{roots.ledger.name}.{state.lower()}.json")
    if terminal.exists():
        raise FileExistsError("terminal one-shot audit already exists")
    _write_json_fsync(terminal, updated)
    return updated


def micro_event_recall(outcomes: Sequence[Mapping[str, object]]) -> float | None:
    if not outcomes:
        return None
    return sum(bool(item["detected"]) for item in outcomes) / len(outcomes)


def bootstrap_metric(outcomes: Sequence[Mapping[str, object]]) -> tuple[float, float] | None:
    if len(outcomes) != CAMPAIGNS:
        raise ValueError("bootstrap requires exactly 120 campaign outcomes")
    values: list[float] = []
    for replicate in range(2000):
        indices = deterministic.bootstrap_indices(replicate)
        sample = [outcomes[int(index)] for index in indices]
        metric = micro_event_recall(sample)
        if metric is not None:
            values.append(metric)
    return deterministic.percentile_interval(values)


def evaluate_locked_outcomes(
    outcomes_by_family: Mapping[str, Sequence[Mapping[str, object]]],
    *,
    cuda: Mapping[str, object],
    primary_identity: str,
    family_identities: Mapping[str, str],
) -> Mapping[str, object]:
    """Pure post-prediction accounting; predictors are supplied only by a future production reader."""
    validate_cuda_backend(cuda)
    if set(outcomes_by_family) != set(FAMILIES) or set(family_identities) != set(FAMILIES):
        raise ValueError("exactly the six locked families are required")
    if primary_identity != family_identities["D0"]:
        raise ValueError("D0 confirmatory primary is immutable")
    primary = outcomes_by_family["D0"]
    if len(primary) != CAMPAIGNS:
        raise ValueError("primary outcome cardinality mismatch")
    descriptive = {
        family: micro_event_recall(outcomes) for family, outcomes in outcomes_by_family.items()
    }
    return {
        "confirmatory_primary": {
            "family": "D0",
            "candidate_identity": primary_identity,
            "micro_event_recall": micro_event_recall(primary),
            "bootstrap_ci": bootstrap_metric(primary),
        },
        "descriptive_family_analysis": descriptive,
        "production_model_fits": 0,
        "production_candidate_reselections": 0,
    }


def evaluate_one_shot(
    roots: ExecutionRoots,
    binding: Mapping[str, object],
    *,
    cuda: Mapping[str, object],
    primary_identity: str,
    family_identities: Mapping[str, str],
    outcome_reader: Callable[[], Mapping[str, Sequence[Mapping[str, object]]]],
    ledger_schema: Path | None = None,
) -> Mapping[str, object]:
    """Execute the one allowed read through an injected immutable-artifact reader.

    The reader is intentionally invoked only after the durable claim.  A future
    production adapter must verify locked model hashes before constructing it.
    """
    with production_singleton(roots.repository):
        ledger = claim_one_shot(roots, binding, ledger_schema=ledger_schema)
        try:
            outcomes = outcome_reader()
            result = evaluate_locked_outcomes(
                outcomes,
                cuda=cuda,
                primary_identity=primary_identity,
                family_identities=family_identities,
            )
        except BaseException:
            terminal_ledger(roots, ledger, "FAILED", validation_accessed=True)
            raise
        if roots.result.exists() or roots.result.is_symlink():
            terminal_ledger(roots, ledger, "FAILED", validation_accessed=True)
            raise FileExistsError("validation result already exists")
        result_payload = {
            **result,
            "kind": "e1_v2_validation_result_v11",
            "validation_accessed": True,
            "E10_accessed": False,
            "E11_accessed": False,
        }
        temporary = roots.result.with_name(f".{roots.result.name}.{uuid4().hex}.tmp")
        _write_json_fsync(temporary, result_payload)
        os.replace(temporary, roots.result)
        _fsync_directory(roots.result.parent)
        terminal_ledger(roots, ledger, "COMPLETE", validation_accessed=True)
        return result_payload
