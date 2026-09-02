from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

from ad_diag.util import ROOT, load_json, sha

MANIFEST_PATH = ROOT / "artifacts/manifests/e1_v2_validation_science_v10.json"
SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_validation_science_schema_v10.json"
V9_LOCK_PATH = ROOT / "artifacts/cache/e1_v2_v9/candidate_lock.json"
V9_MARKER_PATH = ROOT / "artifacts/cache/e1_v2_v9/candidate_run.json"

CANONICAL_LABELS = (
    "BUDGET_EXHAUSTION",
    "PACING_THROTTLE",
    "UNDER_BIDDING",
    "COMPETITION_SHOCK",
    "SUPPLY_COLLAPSE",
    "DEAL_ELIGIBILITY_FAILURE",
    "TARGETING_RESTRICTION",
    "PERFORMANCE_REGIME_SHIFT",
    "TELEMETRY_CORRUPTION",
)
CANONICAL_NODES = (
    "remaining_budget_availability",
    "pacing_participation",
    "effective_bid",
    "auction_competition",
    "available_supply_opportunity",
    "private_deal_matching_eligibility",
    "audience_targeting_reach",
    "downstream_click_conversion_performance",
    "telemetry_reporting_integrity",
)
SEVERITY_GRID = (
    0.3,
    0.324,
    0.348,
    0.372,
    0.396,
    0.42,
    0.444,
    0.468,
    0.492,
    0.516,
    0.54,
    0.564,
    0.588,
    0.612,
    0.636,
    0.66,
    0.684,
    0.708,
    0.732,
    0.756,
)

BLOCK_BINDINGS = {
    "nine_label_mapping_sha256": "canonical_taxonomy",
    "causal_dag_sha256": "causal_dag",
    "base_equations_sha256": "base_equations",
    "severity_contract_sha256": "severity_contract",
    "transformation_contract_sha256": "fault_transformations",
    "telemetry_contract_sha256": "telemetry_corruption_contract",
    "duration_contract_sha256": "duration_contract",
    "temporal_isolation_sha256": "temporal_isolation_contract",
    "population_specification_sha256": "population_specification",
    "allocation_contract_sha256": "incident_allocation_contract",
    "observability_contract_sha256": "observability_contract",
    "evaluation_scope_sha256": "evaluation_scope",
    "ground_truth_schema_sha256": "ground_truth_schema",
    "measurement_contract_sha256": "measurement_contract",
    "statistical_reporting_sha256": "statistical_reporting_contract",
}


def canonical_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be an object")
    return value


def _sequence(value: object, label: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"{label} must be an array")
    return value


def _numeric(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric")
    return float(value)


def _integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    return value


def expected_block_hashes(manifest: Mapping[str, object]) -> dict[str, str]:
    return {
        hash_name: canonical_hash(manifest[block_name])
        for hash_name, block_name in BLOCK_BINDINGS.items()
    }


def first_validation_monday(maximum_train_calibration: datetime) -> datetime:
    """Return Monday 00:00 UTC no earlier than seven full days after the maximum."""
    if maximum_train_calibration.tzinfo is None:
        raise ValueError("maximum timestamp must be timezone-aware")
    lower_bound = maximum_train_calibration.astimezone(timezone.utc) + timedelta(days=7)
    candidate = lower_bound.replace(hour=0, minute=0, second=0, microsecond=0)
    if candidate < lower_bound:
        candidate += timedelta(days=1)
    candidate += timedelta(days=(-candidate.weekday()) % 7)
    return candidate


def budget_state_semantics(
    initial_remaining_budget: float,
    projected_spend: Sequence[float],
    severity: float,
) -> tuple[tuple[float, ...], tuple[int, ...], tuple[float, ...]]:
    """Pure synthetic semantic helper; it is not a validation constructor."""
    _validate_probability(severity, "severity", strict=True)
    if not math.isfinite(initial_remaining_budget) or initial_remaining_budget < 0:
        raise ValueError("initial remaining budget must be finite and nonnegative")
    remaining = initial_remaining_budget * (1.0 - severity)
    rb: list[float] = []
    available: list[int] = []
    actual_spend: list[float] = []
    for proposed in projected_spend:
        if not math.isfinite(proposed) or proposed < 0:
            raise ValueError("projected spend must be finite and nonnegative")
        rb.append(remaining)
        is_available = int(remaining > 0)
        available.append(is_available)
        spend = min(remaining, proposed) if is_available else 0.0
        actual_spend.append(spend)
        remaining = max(0.0, remaining - spend)
    return tuple(rb), tuple(available), tuple(actual_spend)


def pacing_state_semantics(
    initial_remaining_budget: float,
    baseline_participation: Sequence[float],
    projected_spend: Sequence[float],
    severity: float,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Pure synthetic semantic helper with no onset budget shock."""
    _validate_probability(severity, "severity", strict=True)
    if len(baseline_participation) != len(projected_spend):
        raise ValueError("pacing and spend trajectories must have the same length")
    if not math.isfinite(initial_remaining_budget) or initial_remaining_budget < 0:
        raise ValueError("initial remaining budget must be finite and nonnegative")
    remaining = initial_remaining_budget
    rb: list[float] = []
    pacing: list[float] = []
    for base_p, proposed in zip(baseline_participation, projected_spend, strict=True):
        _validate_probability(base_p, "baseline participation")
        if not math.isfinite(proposed) or proposed < 0:
            raise ValueError("projected spend must be finite and nonnegative")
        rb.append(remaining)
        pacing.append(min(1.0, max(0.0, base_p * (1.0 - severity))))
        remaining = max(0.0, remaining - min(remaining, proposed))
    return tuple(rb), tuple(pacing)


def count_draw_from_uniforms(trials: int, probability: float, uniforms: Sequence[float]) -> int:
    """Deterministic CRN count primitive for semantic tests only."""
    if trials < 0 or len(uniforms) != trials:
        raise ValueError("uniform count must equal the nonnegative trial count")
    _validate_probability(probability, "probability")
    for value in uniforms:
        if not math.isfinite(value) or not 0 <= value < 1:
            raise ValueError("common random numbers must be finite values in [0,1)")
    return sum(value < probability for value in uniforms)


def _validate_probability(value: float, label: str, *, strict: bool = False) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    if strict and not 0 < value < 1:
        raise ValueError(f"{label} must be strictly between zero and one")
    if not strict and not 0 <= value <= 1:
        raise ValueError(f"{label} must be in [0,1]")


def _validate_v9_binding(manifest: Mapping[str, object], root: Path) -> None:
    parent = _mapping(manifest["parent_v9"], "parent v9")
    lock_path = root / str(parent["candidate_lock_path"])
    marker_path = root / str(parent["completion_marker_path"])
    if sha(lock_path) != parent["candidate_lock_sha256"]:
        raise ValueError("v9 candidate lock hash mismatch")
    if sha(marker_path) != parent["completion_marker_sha256"]:
        raise ValueError("v9 completion marker hash mismatch")
    lock = _mapping(load_json(lock_path), "v9 candidate lock")
    if lock.get("status") != "COMPLETE" or lock.get("successful_completion") is not True:
        raise ValueError("v9 candidate lock is not complete")
    access = _mapping(lock.get("access_attestations"), "v9 access attestations")
    if any(
        access.get(key) is not False
        for key in ("validation_accessed", "E10_accessed", "E11_accessed")
    ):
        raise ValueError("v9 candidate lock has protected-data access evidence")
    primary = _mapping(parent["global_primary"], "v10 global primary")
    locked_primary = _mapping(lock.get("primary_selection"), "v9 primary selection")
    locked_selection = _mapping(locked_primary.get("selection"), "v9 selected primary")
    if locked_selection.get("detector_family") != "D0" or locked_selection.get(
        "candidate_identity"
    ) != primary.get("candidate_identity"):
        raise ValueError("v10 primary differs from the immutable v9 primary")
    selections = _mapping(lock.get("family_selections"), "v9 family selections")
    expected = _mapping(parent["family_representatives"], "v10 family representatives")
    for family in ("D0", "D1", "D2", "D3", "D4", "D5"):
        selection = _mapping(selections.get(family), f"v9 {family} selection")
        if selection.get("candidate_identity") != expected.get(family):
            raise ValueError(f"v10 {family} representative differs from v9")


def _validate_tracked_sources(manifest: Mapping[str, object], root: Path) -> None:
    bindings = _mapping(manifest["tracked_source_bindings"], "source bindings")
    for name, value in bindings.items():
        binding = _mapping(value, f"source binding {name}")
        path = root / str(binding["path"])
        if sha(path) != binding["sha256"]:
            raise ValueError(f"tracked source hash mismatch: {name}")


def validate_semantics(manifest: Mapping[str, object]) -> None:
    taxonomy = _sequence(manifest["canonical_taxonomy"], "canonical taxonomy")
    labels = tuple(_mapping(row, "taxonomy row")["label"] for row in taxonomy)
    nodes = tuple(_mapping(row, "taxonomy row")["causal_node"] for row in taxonomy)
    indices = tuple(_mapping(row, "taxonomy row")["family_index"] for row in taxonomy)
    if labels != CANONICAL_LABELS or nodes != CANONICAL_NODES or indices != tuple(range(9)):
        raise ValueError("canonical label-to-node bijection mismatch")
    if len(set(labels)) != 9 or len(set(nodes)) != 9:
        raise ValueError("taxonomy is not bijective")
    if any("policy" in node or "creative" in node for node in nodes):
        raise ValueError("standalone policy/creative eligibility fault is prohibited")
    if nodes[0] == nodes[1]:
        raise ValueError("budget exhaustion and pacing throttle must use different nodes")

    severity = _mapping(manifest["severity_contract"], "severity contract")
    grid = tuple(
        _numeric(value, "severity value") for value in _sequence(severity["grid"], "severity grid")
    )
    if grid != SEVERITY_GRID or any(not 0 < value < 1 for value in grid):
        raise ValueError("severity grid differs from the frozen preregistration")

    transformations = _sequence(manifest["fault_transformations"], "fault transformations")
    by_label = {_mapping(row, "fault transformation")["label"]: row for row in transformations}
    if tuple(by_label) != CANONICAL_LABELS:
        raise ValueError("fault transformations must follow canonical label order")
    for label, node in zip(CANONICAL_LABELS, CANONICAL_NODES, strict=True):
        row = _mapping(by_label[label], f"{label} transformation")
        if row["node"] != node or row["direct_impression_multiplier"] is not False:
            raise ValueError(f"{label} transformation violates its causal-node contract")
    if "RB_fault" not in str(_mapping(by_label["BUDGET_EXHAUSTION"], "budget")["operation"]):
        raise ValueError("budget exhaustion lacks remaining-budget recursion")
    if "P_fault" not in str(_mapping(by_label["PACING_THROTTLE"], "pacing")["operation"]):
        raise ValueError("pacing throttle lacks participation perturbation")
    if "recompute W" not in str(_mapping(by_label["UNDER_BIDDING"], "bid")["operation"]):
        raise ValueError("under-bidding must operate through win probability")
    if "recompute W" not in str(
        _mapping(by_label["COMPETITION_SHOCK"], "competition")["operation"]
    ):
        raise ValueError("competition shock must operate through win probability")
    if "true impressions are unchanged" not in str(
        _mapping(by_label["PERFORMANCE_REGIME_SHIFT"], "performance")["operation"]
    ):
        raise ValueError("performance fault must preserve true impressions")

    telemetry = _mapping(manifest["telemetry_corruption_contract"], "telemetry contract")
    if (
        telemetry["latent_ground_truth_preserved"] is not True
        or telemetry["detector_feature_added"] is not False
    ):
        raise ValueError("telemetry corruption changes latent truth or detector features")
    duration = _mapping(manifest["duration_contract"], "duration contract")
    if duration["interval_minutes"] != 15 or duration["intervals"] != 96:
        raise ValueError("fault duration differs from 96 fifteen-minute intervals")

    population = _mapping(manifest["population_specification"], "population")
    if (population["campaigns"], population["days"], population["total_rows"]) != (
        120,
        28,
        322560,
    ):
        raise ValueError("population constants differ from the frozen preregistration")
    allocation = _mapping(manifest["incident_allocation_contract"], "allocation")
    counts = _mapping(allocation["cause_counts"], "cause counts")
    numeric_counts = tuple(_integer(value, "cause count") for value in counts.values())
    if sum(numeric_counts) != 120 or max(numeric_counts) - min(numeric_counts) > 1:
        raise ValueError("cause allocation is not maximally balanced")
    if (
        allocation["severity_count_each"] != 6
        or allocation["allocation_uses_detector_outputs"] is not False
    ):
        raise ValueError("severity allocation or model-blind barrier mismatch")

    evaluation = _mapping(manifest["evaluation_scope"], "evaluation scope")
    confirmatory = _mapping(evaluation["confirmatory_primary"], "confirmatory primary")
    descriptive = _mapping(evaluation["descriptive_family_analysis"], "descriptive analysis")
    if confirmatory["family"] != "D0" or descriptive["can_replace_primary"] is not False:
        raise ValueError("descriptive analysis can alter the locked primary")
    access = _mapping(manifest["access_attestations"], "access attestations")
    if any(value is not False for value in access.values()):
        raise ValueError("science-only amendment records execution or protected access")

    hashes = _mapping(manifest["block_hashes"], "block hashes")
    if dict(hashes) != expected_block_hashes(manifest):
        raise ValueError("scientific block hash mismatch")


def validate_manifest(
    manifest_path: Path = MANIFEST_PATH,
    schema_path: Path = SCHEMA_PATH,
    *,
    root: Path = ROOT,
    verify_runtime_bindings: bool = True,
) -> Mapping[str, object]:
    manifest = _mapping(load_json(manifest_path), "v10 science manifest")
    schema = _mapping(load_json(schema_path), "v10 science schema")
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(manifest)
    validate_semantics(manifest)
    if verify_runtime_bindings:
        _validate_tracked_sources(manifest, root)
        _validate_v9_binding(manifest, root)
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate frozen E1-v2 v10 science semantics")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--schema", type=Path, default=SCHEMA_PATH)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    options = _parser().parse_args(argv)
    manifest = validate_manifest(options.manifest, options.schema)
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "protocol": manifest["protocol_identifier"],
                "manifest_sha256": sha(options.manifest),
                "schema_sha256": sha(options.schema),
                "validation_generated": False,
                "validation_accessed": False,
                "E10_accessed": False,
                "E11_accessed": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
