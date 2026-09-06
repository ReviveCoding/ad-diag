"""Frozen E1-v2 v15 production one-shot evaluator command."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

from ad_diag import e1_v2_validation_v15_runtime as runtime
from ad_diag.util import ROOT, load_json, sha

EVALUATION_PATH = ROOT / "artifacts/manifests/e1_v2_validation_evaluation_v15.json"
EVALUATION_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_validation_evaluation_schema_v15.json"
LEDGER_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_validation_one_shot_ledger_schema_v15.json"
RESULT_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_validation_result_schema_v15.json"
V14_POPULATION_SCHEMA_PATH = (
    ROOT / "artifacts/manifests/e1_v2_validation_population_manifest_schema_v14.json"
)
RECORD_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_validation_record_schema_v12.json"
PROTOCOL = "ad-diag-e1-v2-validation-evaluation-v15"
PARENT_V14_COMMIT = "ff563a2256ef60996bbf8092729de27df23b8d28"


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be an object")
    return value


def load_evaluation_contract() -> Mapping[str, object]:
    payload = _mapping(load_json(EVALUATION_PATH), "v15 evaluation contract")
    schema = _mapping(load_json(EVALUATION_SCHEMA_PATH), "v15 evaluation contract schema")
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(dict(payload))
    if payload.get("protocol_identifier") != PROTOCOL or payload.get("status") != "FROZEN":
        raise ValueError("v15 evaluation contract identity/state mismatch")
    if payload.get("parent_v14_commit") != PARENT_V14_COMMIT:
        raise ValueError("v15 parent commit mismatch")
    return payload


def evaluator_identities() -> dict[str, str]:
    return {
        "freeze_commit": runtime._git_head(ROOT),
        "runner_sha256": sha(Path(__file__)),
        "runtime_sha256": sha(Path(runtime.__file__)),
        "evaluation_manifest_sha256": sha(EVALUATION_PATH),
        "evaluation_schema_sha256": sha(EVALUATION_SCHEMA_PATH),
        "ledger_schema_sha256": sha(LEDGER_SCHEMA_PATH),
        "result_schema_sha256": sha(RESULT_SCHEMA_PATH),
    }


def verify_evaluation() -> Mapping[str, object]:
    contract = load_evaluation_contract()
    for path in (LEDGER_SCHEMA_PATH, RESULT_SCHEMA_PATH):
        schema = _mapping(load_json(path), path.name)
        Draft202012Validator.check_schema(schema)
    frozen = _mapping(contract["frozen_inputs"], "frozen inputs")
    actual = {
        "validation_completion_manifest_sha256": sha(
            ROOT / "data/prepared/e1_v2_validation_manifest.json"
        ),
        "v9_candidate_lock_sha256": sha(ROOT / "artifacts/cache/e1_v2_v9/candidate_lock.json"),
        "v9_completion_marker_sha256": sha(ROOT / "artifacts/cache/e1_v2_v9/candidate_run.json"),
        "v10_science_manifest_sha256": sha(
            ROOT / "artifacts/manifests/e1_v2_validation_science_v10.json"
        ),
        "v10_1_determinism_manifest_sha256": sha(
            ROOT / "artifacts/manifests/e1_v2_validation_determinism_v10_1.json"
        ),
        "v11_execution_manifest_sha256": sha(
            ROOT / "artifacts/manifests/e1_v2_validation_execution_v11.json"
        ),
        "v12_execution_manifest_sha256": sha(
            ROOT / "artifacts/manifests/e1_v2_validation_execution_v12.json"
        ),
        "v14_execution_manifest_sha256": sha(
            ROOT / "artifacts/manifests/e1_v2_validation_execution_v14.json"
        ),
        "v14_population_manifest_schema_sha256": sha(V14_POPULATION_SCHEMA_PATH),
        "record_schema_sha256": sha(RECORD_SCHEMA_PATH),
    }
    if any(frozen.get(key) != value for key, value in actual.items()):
        raise ValueError("v15 frozen input identity mismatch")
    if frozen.get("validation_population_sha256") != runtime.POPULATION_SHA256:
        raise ValueError("v15 population identity mismatch")
    if frozen.get("validation_inventory_sha256") != runtime.INVENTORY_SHA256:
        raise ValueError("v15 inventory identity mismatch")
    roots = runtime.production_roots(ROOT)
    runtime.verify_population_manifest_only(roots, V14_POPULATION_SCHEMA_PATH)
    lock, models = runtime.verify_candidate_lock(roots)
    if runtime.feature_contract_hash() != runtime.FEATURE_SCHEMA_SHA256:
        raise ValueError("v15 feature ordering identity mismatch")
    representatives = runtime._locked_representatives(lock)
    expected = _mapping(contract["locked_representatives"], "locked representatives")
    if {
        family: representatives[family]["candidate_identity"] for family in runtime.FAMILIES
    } != dict(expected):
        raise ValueError("v15 locked representative mismatch")
    return {
        "status": "FROZEN",
        "protocol_identifier": PROTOCOL,
        "parent_v14_commit": PARENT_V14_COMMIT,
        "evaluation_manifest_sha256": sha(EVALUATION_PATH),
        "evaluation_schema_sha256": sha(EVALUATION_SCHEMA_PATH),
        "ledger_schema_sha256": sha(LEDGER_SCHEMA_PATH),
        "result_schema_sha256": sha(RESULT_SCHEMA_PATH),
        "validated_model_artifacts": len(models),
        "prediction_backend": "cpu_native_tree_traversal",
        "validation_records_accessed": False,
        "production_ledger_created": False,
        "production_result_created": False,
        "E10_accessed": False,
        "E11_accessed": False,
    }


def _assert_authorization(options: argparse.Namespace, identities: Mapping[str, str]) -> None:
    expected = {
        "freeze_commit": options.freeze_commit,
        "runner_sha256": options.runner_sha256,
        "runtime_sha256": options.runtime_sha256,
        "evaluation_manifest_sha256": options.evaluation_manifest_sha256,
        "evaluation_schema_sha256": options.evaluation_schema_sha256,
        "ledger_schema_sha256": options.ledger_schema_sha256,
        "result_schema_sha256": options.result_schema_sha256,
    }
    if expected != dict(identities):
        raise ValueError("explicit v15 production authorization identities mismatch")


def evaluate_production(options: argparse.Namespace) -> Mapping[str, object]:
    if not options.execute or not options.acknowledge_one_shot:
        raise PermissionError("v15 production evaluation requires both explicit acknowledgements")
    contract = load_evaluation_contract()
    identities = evaluator_identities()
    _assert_authorization(options, identities)
    for protected in (
        ROOT / "artifacts/experiments/E10",
        ROOT / "artifacts/experiments/E11",
        ROOT / "data/final/e10",
        ROOT / "data/final/e11",
    ):
        if protected.exists() or protected.is_symlink():
            raise PermissionError("protected E10/E11 path exists")
    return runtime.execute_one_shot(
        runtime.production_roots(ROOT),
        freeze_commit=options.freeze_commit,
        evaluator_identities=identities,
        evaluation_manifest=contract,
        population_manifest_schema=V14_POPULATION_SCHEMA_PATH,
        record_schema=RECORD_SCHEMA_PATH,
        ledger_schema=LEDGER_SCHEMA_PATH,
        result_schema=RESULT_SCHEMA_PATH,
    )


def _add_identity_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--freeze-commit", required=True)
    parser.add_argument("--runner-sha256", required=True)
    parser.add_argument("--runtime-sha256", required=True)
    parser.add_argument("--evaluation-manifest-sha256", required=True)
    parser.add_argument("--evaluation-schema-sha256", required=True)
    parser.add_argument("--ledger-schema-sha256", required=True)
    parser.add_argument("--result-schema-sha256", required=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Frozen E1-v2 v15 one-shot evaluator")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "verify-evaluation", help="verify evaluator contracts without opening validation records"
    )
    evaluator = commands.add_parser(
        "evaluate", help="run the separately authorized production one-shot evaluation"
    )
    evaluator.add_argument("--execute", action="store_true")
    evaluator.add_argument("--acknowledge-one-shot", action="store_true")
    _add_identity_arguments(evaluator)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    options = _parser().parse_args(argv)
    if options.command == "verify-evaluation":
        print(json.dumps(verify_evaluation(), sort_keys=True))
        return 0
    result = evaluate_production(options)
    counters = _mapping(result["counters"], "result counters")
    print(
        json.dumps(
            {
                "status": result["status"],
                "disposition": result["disposition"],
                "run_identity": result["run_identity"],
                "validation_access_count": counters["validation_access_count"],
                "E10_accessed": False,
                "E11_accessed": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
