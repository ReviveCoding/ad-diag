from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator, FormatChecker

from ad_diag import e1_v2_validation_science_v10 as science
from ad_diag.util import ROOT, load_json, sha

MANIFEST_PATH = ROOT / "artifacts/manifests/e1_v2_validation_determinism_v10_1.json"
SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_validation_determinism_schema_v10_1.json"
PROTOCOL_IDENTIFIER = "ad-diag-e1-v2-validation-determinism-v10.1"
NUMPY_VERSION = "2.2.6"
STREAM_NAMES = (
    "supply",
    "targeting",
    "deal",
    "pacing",
    "auction_win",
    "render",
    "click",
    "conversion",
    "cost",
    "allocation",
    "bootstrap",
)
LATENT_VARIABLES = (
    "S_ct",
    "T_ct",
    "D_ct",
    "RB_ct",
    "A_ct",
    "P_ct",
    "B_ct",
    "C_ct",
    "W_ct",
    "R_ct",
    "CTR_ct",
    "CVR_ct",
    "I_true_ct",
    "Click_true_ct",
    "Conversion_true_ct",
    "Spend_true_ct",
    "observed_telemetry",
)
BLOCK_BINDINGS = {
    "baseline_binding_sha256": "baseline_binding_contract",
    "count_generation_sha256": "count_generation_contract",
    "rng_contract_sha256": "rng_contract",
    "allocation_sha256": "allocation_contract",
    "budget_semantics_sha256": "budget_semantics_contract",
    "no_op_contract_sha256": "no_op_contract",
    "gate_mapping_sha256": "gate_mapping_contract",
    "bootstrap_contract_sha256": "bootstrap_contract",
    "supersession_contract_sha256": "supersession_contract",
}


@dataclass(frozen=True)
class ThinningCounts:
    supply: int
    targeted: int
    deal: int
    budget_available: int
    paced: int
    won: int
    impressions: int
    clicks: int
    conversions: int


def canonical_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf8")
    return hashlib.sha256(encoded).hexdigest()


def expected_block_hashes(manifest: Mapping[str, object]) -> dict[str, str]:
    return {
        hash_name: canonical_hash(manifest[block_name])
        for hash_name, block_name in BLOCK_BINDINGS.items()
    }


def philox_key(
    master_seed: int,
    synthetic_campaign_id: str,
    interval_index: int,
    stream_name: str,
) -> int:
    if stream_name not in STREAM_NAMES:
        raise ValueError("unknown v10.1 stream name")
    if not synthetic_campaign_id:
        raise ValueError("synthetic campaign identity is required")
    material = (
        f"{PROTOCOL_IDENTIFIER}|{master_seed}|{synthetic_campaign_id}|"
        f"{interval_index}|{stream_name}"
    )
    digest = hashlib.sha256(material.encode("utf8")).digest()
    return int.from_bytes(digest[:16], byteorder="big", signed=False)


def philox_generator(
    master_seed: int,
    synthetic_campaign_id: str,
    interval_index: int,
    stream_name: str,
) -> np.random.Generator:
    return np.random.Generator(
        np.random.Philox(
            key=philox_key(master_seed, synthetic_campaign_id, interval_index, stream_name),
            counter=0,
        )
    )


def _probability(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("probability must be finite")
    return min(1.0, max(0.0, float(value)))


def sequential_thinning(
    *,
    master_seed: int,
    campaign_id: str,
    interval_index: int,
    supply_expected: float,
    targeting_probability: float,
    deal_probability: float,
    remaining_budget: float,
    pacing_probability: float,
    win_probability: float,
    render_probability: float,
    ctr: float,
    cvr: float,
) -> ThinningCounts:
    if not math.isfinite(supply_expected):
        raise ValueError("expected supply must be finite")
    if not math.isfinite(remaining_budget) or remaining_budget < 0:
        raise ValueError("remaining budget must be finite and nonnegative")
    supply = int(
        philox_generator(master_seed, campaign_id, interval_index, "supply").poisson(
            max(supply_expected, 0.0)
        )
    )
    targeted = int(
        philox_generator(master_seed, campaign_id, interval_index, "targeting").binomial(
            supply, _probability(targeting_probability)
        )
    )
    deal = int(
        philox_generator(master_seed, campaign_id, interval_index, "deal").binomial(
            targeted, _probability(deal_probability)
        )
    )
    budget_available = deal if remaining_budget > 0 else 0
    paced = int(
        philox_generator(master_seed, campaign_id, interval_index, "pacing").binomial(
            budget_available, _probability(pacing_probability)
        )
    )
    won = int(
        philox_generator(master_seed, campaign_id, interval_index, "auction_win").binomial(
            paced, _probability(win_probability)
        )
    )
    impressions = int(
        philox_generator(master_seed, campaign_id, interval_index, "render").binomial(
            won, _probability(render_probability)
        )
    )
    clicks = int(
        philox_generator(master_seed, campaign_id, interval_index, "click").binomial(
            impressions, _probability(ctr)
        )
    )
    conversions = int(
        philox_generator(master_seed, campaign_id, interval_index, "conversion").binomial(
            clicks, _probability(cvr)
        )
    )
    return ThinningCounts(
        supply,
        targeted,
        deal,
        budget_available,
        paced,
        won,
        impressions,
        clicks,
        conversions,
    )


def spend_true(
    *,
    remaining_budget: float,
    initial_budget: float,
    duration_days: float,
    expected_wins: float,
    won_count: int,
) -> float:
    values = (remaining_budget, initial_budget, duration_days, expected_wins)
    if any(not math.isfinite(value) for value in values) or min(values) < 0:
        raise ValueError("spend inputs must be finite and nonnegative")
    if won_count < 0:
        raise ValueError("won count must be nonnegative")
    target_spend = initial_budget / max(min(90.0, max(0.25, duration_days)) * 96.0, 1.0)
    spend_ratio = min(2.0, max(0.0, won_count / max(expected_wins, 1.0)))
    desired = max(target_spend * spend_ratio, 0.0)
    return float(min(remaining_budget, desired))


def campaign_identifier(ordinal: int) -> str:
    if not 0 <= ordinal < 100_000:
        raise ValueError("candidate ordinal is outside the frozen attempt budget")
    return f"E1V2V10_1_{ordinal:06d}"


def ordered_cells() -> tuple[tuple[str, float], ...]:
    cells = tuple(
        (science.CANONICAL_LABELS[index % 9], science.SEVERITY_GRID[(7 * index) % 20])
        for index in range(180)
    )
    if len(set(cells)) != 180:
        raise RuntimeError("v10.1 cell order is not a Cartesian-product permutation")
    return cells


def allocate_campaigns(
    eligible: Callable[[str, str, float], bool],
    *,
    accepted_count: int = 120,
    attempt_limit: int = 100_000,
) -> tuple[tuple[str, str, float], ...]:
    if not 0 <= accepted_count <= 180 or not 1 <= attempt_limit <= 100_000:
        raise ValueError("allocation bounds violate the frozen contract")
    accepted: list[tuple[str, str, float]] = []
    ordinal = 0
    for cause, severity in ordered_cells()[:accepted_count]:
        while ordinal < attempt_limit:
            candidate = campaign_identifier(ordinal)
            ordinal += 1
            if eligible(candidate, cause, severity):
                accepted.append((candidate, cause, severity))
                break
        else:
            raise RuntimeError("v10.1 allocation exhausted the candidate attempt budget")
    return tuple(accepted)


def budget_exhaustion_eligible(
    baseline_remaining: Sequence[float],
    baseline_spend: Sequence[float],
    severity: float,
) -> bool:
    if len(baseline_remaining) != 96 or len(baseline_spend) != 96:
        raise ValueError("budget eligibility requires exactly 96 intervals")
    if not math.isfinite(severity) or not 0.0 < severity < 1.0:
        raise ValueError("severity must be finite and strictly between zero and one")
    remaining = np.asarray(baseline_remaining, dtype=np.float64)
    spend = np.asarray(baseline_spend, dtype=np.float64)
    if not np.isfinite(remaining).all() or not np.isfinite(spend).all():
        raise ValueError("budget trajectories must be finite")
    if np.any(remaining <= 0) or np.any(spend < 0) or float(spend.sum()) <= 0:
        return False
    shocked = float(remaining[0] * (1.0 - severity))
    return remaining[0] - shocked > 1e-12 and bool(np.cumsum(spend)[-1] >= shocked)


def micro_incident_recall(detected: Sequence[bool]) -> float | None:
    if not detected:
        return None
    return sum(bool(value) for value in detected) / len(detected)


def bootstrap_indices(replicate_index: int) -> np.ndarray:
    if not 0 <= replicate_index < 2000:
        raise ValueError("bootstrap replicate is outside [0,2000)")
    generator = philox_generator(
        1892406952,
        "E1V2V10_1_BOOTSTRAP",
        replicate_index,
        "bootstrap",
    )
    return generator.integers(0, 120, size=120, dtype=np.int64)


def percentile_interval(values: Sequence[float]) -> tuple[float, float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not np.isfinite(array).all():
        raise ValueError("bootstrap metrics must be a finite one-dimensional sequence")
    result = np.asarray(np.quantile(array, (0.025, 0.975), method="linear"), dtype=np.float64)
    return float(result[0]), float(result[1])


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be an object")
    return value


def _sequence(value: object, label: str) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{label} must be an array")
    return value


def validate_semantics(manifest: Mapping[str, object]) -> None:
    baseline = _mapping(manifest["baseline_binding_contract"], "baseline binding")
    bindings = _sequence(baseline["bindings"], "latent bindings")
    variables = tuple(str(_mapping(row, "latent binding")["variable"]) for row in bindings)
    if variables != LATENT_VARIABLES or len(set(variables)) != len(LATENT_VARIABLES):
        raise ValueError("every v10 latent variable must have exactly one ordered binding")
    rng = _mapping(manifest["rng_contract"], "RNG contract")
    if tuple(_sequence(rng["stream_names"], "stream names")) != STREAM_NAMES:
        raise ValueError("v10.1 stream names or order changed")
    if np.__version__ != NUMPY_VERSION or baseline["numpy_version"] != NUMPY_VERSION:
        raise RuntimeError("v10.1 requires the pinned NumPy 2.2.6 runtime")
    cells = ordered_cells()
    first = cells[:120]
    causes = {
        label: sum(cause == label for cause, _ in first) for label in science.CANONICAL_LABELS
    }
    severities = {
        severity: sum(value == severity for _, value in first) for severity in science.SEVERITY_GRID
    }
    if tuple(causes.values()) != (14, 14, 14, 13, 13, 13, 13, 13, 13):
        raise ValueError("v10 cause allocation changed")
    if set(severities.values()) != {6}:
        raise ValueError("v10 severity allocation changed")
    gates = _mapping(manifest["gate_mapping_contract"], "gate mapping")
    if gates["event_recall_gate_metric"] != "micro_incident_recall" or gates["denominator"] != 120:
        raise ValueError("event recall is not bound to 120-incident micro recall")
    access = _mapping(manifest["access_attestations"], "access attestations")
    if any(value is not False for value in access.values()):
        raise ValueError("v10.1 records prohibited implementation or access")
    if dict(_mapping(manifest["block_hashes"], "block hashes")) != expected_block_hashes(manifest):
        raise ValueError("v10.1 deterministic block hash mismatch")


def _validate_bindings(manifest: Mapping[str, object], root: Path) -> None:
    parent = _mapping(manifest["parent_v10"], "parent v10")
    baseline = _mapping(manifest["tracked_baseline"], "tracked baseline")
    v9 = _mapping(manifest["parent_v9"], "parent v9")
    bindings = (
        (parent["manifest_path"], parent["manifest_sha256"]),
        (parent["schema_path"], parent["schema_sha256"]),
        (parent["validator_path"], parent["validator_sha256"]),
        (baseline["generator_path"], baseline["generator_sha256"]),
        (baseline["manifest_path"], baseline["manifest_sha256"]),
        (baseline["master_prompt_path"], baseline["master_prompt_sha256"]),
        (v9["candidate_lock_path"], v9["candidate_lock_sha256"]),
        (v9["completion_marker_path"], v9["completion_marker_sha256"]),
    )
    for path_value, expected in bindings:
        path = root / str(path_value)
        if sha(path) != expected:
            raise ValueError(f"v10.1 parent binding mismatch: {path_value}")
    science.validate_manifest(root=root)


def validate_manifest(
    manifest_path: Path = MANIFEST_PATH,
    schema_path: Path = SCHEMA_PATH,
    *,
    root: Path = ROOT,
    verify_runtime_bindings: bool = True,
) -> Mapping[str, object]:
    manifest = _mapping(load_json(manifest_path), "v10.1 manifest")
    schema = _mapping(load_json(schema_path), "v10.1 schema")
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(manifest)
    validate_semantics(manifest)
    if verify_runtime_bindings:
        _validate_bindings(manifest, root)
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate frozen E1-v2 v10.1 determinism")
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
                "v11_implemented": False,
                "E10_accessed": False,
                "E11_accessed": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
