from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from jsonschema import Draft202012Validator, FormatChecker

from ad_diag import e1_v2_validation_v11_runtime as runtime
from ad_diag.util import ROOT, load_json, sha

EXECUTION_PATH = ROOT / "artifacts/manifests/e1_v2_validation_execution_v11.json"
SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_validation_execution_schema_v11.json"
RECORD_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_validation_record_schema_v11.json"
MANIFEST_SCHEMA_PATH = (
    ROOT / "artifacts/manifests/e1_v2_validation_population_manifest_schema_v11.json"
)
LEDGER_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_validation_one_shot_ledger_schema_v11.json"
PROTOCOL_IDENTIFIER = runtime.V11_PROTOCOL


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be an object")
    return value


def load_execution(
    path: Path = EXECUTION_PATH, schema_path: Path = SCHEMA_PATH
) -> Mapping[str, object]:
    payload = _mapping(load_json(path), "v11 execution manifest")
    schema = _mapping(load_json(schema_path), "v11 execution schema")
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(payload)
    if (
        payload.get("protocol_identifier") != PROTOCOL_IDENTIFIER
        or payload.get("status") != "FROZEN"
    ):
        raise ValueError("v11 execution manifest identity/state mismatch")
    return payload


def verify_execution(*, root: Path = ROOT) -> Mapping[str, object]:
    payload = load_execution()
    runtime.validate_frozen_identities(root, payload)
    return payload


def _validation_start_from_source(source: Path) -> datetime:
    frame = pd.read_parquet(source, columns=["timestamp", "split"])
    permitted = frame[frame["split"].isin(["train", "calibration"])]
    if permitted.empty:
        raise ValueError("train/calibration source has no auditable timestamps")
    maximum = int(permitted["timestamp"].max())
    origin = datetime(2026, 1, 5, tzinfo=timezone.utc)
    return __import__(
        "ad_diag.e1_v2_validation_science_v10", fromlist=["first_validation_monday"]
    ).first_validation_monday(origin + __import__("datetime").timedelta(seconds=maximum))


def _anchors(repository: Path) -> dict[str, runtime.AnchorProfile]:
    """Fresh public-anchor profiles; no normal-twin row is copied."""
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
    profiles: dict[str, runtime.AnchorProfile] = {}
    for ordinal in range(runtime.CAMPAIGNS):
        campaign = f"E1V2V10_1_{ordinal:06d}"
        generator = __import__(
            "ad_diag.e1_v2_validation_determinism_v10_1", fromlist=["philox_generator"]
        ).philox_generator(2026090101, campaign, 0, "allocation")
        c = criteo.iloc[int(generator.integers(0, len(criteo)))]
        b = bat.iloc[int(generator.integers(0, len(bat)))]
        profiles[campaign] = runtime.AnchorProfile(
            supply_expected=max(float(c["impressions"]) / (28 * 96), 1e-4),
            ctr=min(0.4, max(1e-5, float(c["ctr"]))),
            cvr=min(0.8, max(1e-5, float(c["cvr_per_impression"]) / max(float(c["ctr"]), 1e-5))),
            initial_budget=max(float(b["auction_budget"]), 1.0),
            duration_days=min(90.0, max(0.25, float(b["duration_days"]))),
            market_price=max(float(b["price_q50"]), 1e-4),
            archetype=ordinal % 6,
        )
    return profiles


def _candidate_eligible(profile: runtime.AnchorProfile, cause: str, severity: float) -> bool:
    if cause == "DEAL_ELIGIBILITY_FAILURE":
        return profile.supply_expected > 0 and 0 < severity < 1
    if cause == "BUDGET_EXHAUSTION":
        return profile.initial_budget > 0 and profile.supply_expected > 0
    return profile.supply_expected > 0


def construct_production() -> Mapping[str, object]:
    """Explicit future-only production constructor; never called by verification."""
    execution = verify_execution()
    roots = runtime.production_roots(ROOT)
    runtime.validation_outputs_absent(roots)
    runtime.protected_paths_absent(ROOT)
    with runtime.production_singleton(ROOT):
        profiles = _anchors(ROOT)
        allocations = runtime.frozen_allocations(
            lambda campaign, cause, severity: _candidate_eligible(
                profiles[campaign], cause, severity
            )
        )
        start = _validation_start_from_source(ROOT / "artifacts/telemetry/normal_twin.parquet")
        manifest = runtime.publish_synthetic_population(
            roots, allocations, profiles, start, schema_root=ROOT
        )
        return {
            **manifest,
            "execution_sha256": sha(EXECUTION_PATH),
            "protocol": execution["protocol_identifier"],
        }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="E1-v2 v11 validation constructor and one-shot barrier"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify-execution", help="read-only verify frozen v11 identity bindings")
    constructor = commands.add_parser(
        "construct", help="explicit production constructor; separately authorize"
    )
    constructor.add_argument(
        "--execute",
        action="store_true",
        help="required acknowledgement for production construction",
    )
    evaluator = commands.add_parser(
        "evaluate", help="explicit one-shot evaluator; separately authorize"
    )
    evaluator.add_argument(
        "--execute", action="store_true", help="required acknowledgement for one-shot evaluation"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    options = _parser().parse_args(argv)
    if options.command == "verify-execution":
        execution = verify_execution()
        print(
            json.dumps(
                {
                    "status": "FROZEN",
                    "execution_sha256": sha(EXECUTION_PATH),
                    "protocol": execution["protocol_identifier"],
                    "validation_generated": False,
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
                "production construction requires separate explicit authorization"
            )
        print(json.dumps(construct_production(), sort_keys=True))
        return 0
    if not options.execute:
        raise PermissionError("one-shot evaluation requires separate explicit authorization")
    raise PermissionError(
        "v11 one-shot evaluation is implemented as a barrier but not authorized by this command run"
    )


if __name__ == "__main__":
    raise SystemExit(main())
