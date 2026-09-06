"""Frozen v16 LightGBM backend amendment for the E1-v2 one-shot evaluator."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

from ad_diag import e1_v2_validation_v15 as v15
from ad_diag import e1_v2_validation_v15_runtime as v15_runtime
from ad_diag import e1_v2_validation_v16_runtime as runtime
from ad_diag.util import ROOT, load_json, sha

AMENDMENT_PATH = ROOT / "artifacts/manifests/e1_v2_validation_backend_v16.json"
AMENDMENT_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_validation_backend_schema_v16.json"
PROTOCOL = "ad-diag-e1-v2-validation-backend-v16"
PARENT_V15_COMMIT = "696421da36925fe1623e0f0ac95c7c88e29c58ce"


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be an object")
    return value


def load_amendment_contract() -> Mapping[str, object]:
    payload = _mapping(load_json(AMENDMENT_PATH), "v16 backend amendment")
    schema = _mapping(load_json(AMENDMENT_SCHEMA_PATH), "v16 backend amendment schema")
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(dict(payload))
    if payload.get("protocol_identifier") != PROTOCOL or payload.get("status") != "FROZEN":
        raise ValueError("v16 backend amendment identity/state mismatch")
    if payload.get("parent_v15_commit") != PARENT_V15_COMMIT:
        raise ValueError("v16 parent commit mismatch")
    expected = _mapping(payload["inherited_v15_identities"], "v15 identities")
    actual = {
        "runner_sha256": sha(Path(v15.__file__)),
        "runtime_sha256": sha(Path(v15_runtime.__file__)),
        "evaluation_manifest_sha256": sha(v15.EVALUATION_PATH),
        "evaluation_schema_sha256": sha(v15.EVALUATION_SCHEMA_PATH),
        "ledger_schema_sha256": sha(v15.LEDGER_SCHEMA_PATH),
        "result_schema_sha256": sha(v15.RESULT_SCHEMA_PATH),
    }
    if dict(expected) != actual:
        raise ValueError("inherited v15 evaluator identity mismatch")
    return payload


def evaluator_identities() -> dict[str, str]:
    return {
        "freeze_commit": v15_runtime._git_head(ROOT),
        "runner_sha256": sha(Path(__file__)),
        "runtime_sha256": sha(Path(runtime.__file__)),
        "amendment_manifest_sha256": sha(AMENDMENT_PATH),
        "amendment_schema_sha256": sha(AMENDMENT_SCHEMA_PATH),
        "inherited_evaluation_manifest_sha256": sha(v15.EVALUATION_PATH),
        "inherited_evaluation_schema_sha256": sha(v15.EVALUATION_SCHEMA_PATH),
        "inherited_ledger_schema_sha256": sha(v15.LEDGER_SCHEMA_PATH),
        "inherited_result_schema_sha256": sha(v15.RESULT_SCHEMA_PATH),
    }


def verify_evaluation() -> Mapping[str, object]:
    contract = load_amendment_contract()
    inherited = v15.verify_evaluation()
    if Path(__file__).resolve().parent != (ROOT / "src/ad_diag").resolve():
        raise RuntimeError("v16 runner did not resolve from the repository source tree")
    backend = runtime.inspect_backend(ROOT)
    return {
        "status": "FROZEN",
        "protocol_identifier": PROTOCOL,
        "parent_v15_commit": PARENT_V15_COMMIT,
        "amendment_manifest_sha256": sha(AMENDMENT_PATH),
        "amendment_schema_sha256": sha(AMENDMENT_SCHEMA_PATH),
        "validated_model_artifacts": inherited["validated_model_artifacts"],
        "lightgbm_version": backend["lightgbm_version"],
        "lightgbm_module": backend["lightgbm_module"],
        "lightgbm_library": backend["lightgbm_library"],
        "lightgbm_library_sha256": backend["lightgbm_library_sha256"],
        "prediction_backend": backend["prediction_backend"],
        "validation_records_accessed": False,
        "production_ledger_created": False,
        "production_result_created": False,
        "E10_accessed": False,
        "E11_accessed": False,
        "scope": contract["scope"],
    }


def _assert_authorization(options: argparse.Namespace, identities: Mapping[str, str]) -> None:
    expected = {
        "freeze_commit": options.freeze_commit,
        "runner_sha256": options.runner_sha256,
        "runtime_sha256": options.runtime_sha256,
        "amendment_manifest_sha256": options.amendment_manifest_sha256,
        "amendment_schema_sha256": options.amendment_schema_sha256,
        "inherited_evaluation_manifest_sha256": options.inherited_evaluation_manifest_sha256,
        "inherited_evaluation_schema_sha256": options.inherited_evaluation_schema_sha256,
        "inherited_ledger_schema_sha256": options.inherited_ledger_schema_sha256,
        "inherited_result_schema_sha256": options.inherited_result_schema_sha256,
    }
    if expected != dict(identities):
        raise ValueError("explicit v16 production authorization identities mismatch")


def evaluate_production(options: argparse.Namespace) -> Mapping[str, object]:
    if not options.execute or not options.acknowledge_one_shot:
        raise PermissionError("v16 production evaluation requires both explicit acknowledgements")
    load_amendment_contract()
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
    return v15_runtime.execute_one_shot(
        v15_runtime.production_roots(ROOT),
        freeze_commit=options.freeze_commit,
        evaluator_identities=identities,
        evaluation_manifest=v15.load_evaluation_contract(),
        population_manifest_schema=v15.V14_POPULATION_SCHEMA_PATH,
        record_schema=v15.RECORD_SCHEMA_PATH,
        ledger_schema=v15.LEDGER_SCHEMA_PATH,
        result_schema=v15.RESULT_SCHEMA_PATH,
        backend_inspector=runtime.inspect_backend,
    )


def _add_identity_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--freeze-commit", required=True)
    parser.add_argument("--runner-sha256", required=True)
    parser.add_argument("--runtime-sha256", required=True)
    parser.add_argument("--amendment-manifest-sha256", required=True)
    parser.add_argument("--amendment-schema-sha256", required=True)
    parser.add_argument("--inherited-evaluation-manifest-sha256", required=True)
    parser.add_argument("--inherited-evaluation-schema-sha256", required=True)
    parser.add_argument("--inherited-ledger-schema-sha256", required=True)
    parser.add_argument("--inherited-result-schema-sha256", required=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Frozen E1-v2 v16 backend evaluator amendment")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "verify-evaluation", help="verify backend and inherited contracts without validation access"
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
