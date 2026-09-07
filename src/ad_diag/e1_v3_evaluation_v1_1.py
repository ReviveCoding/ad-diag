"""Mechanical E1-v3 evaluator v1.1 LightGBM-library resolver amendment."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from jsonschema import Draft202012Validator

from ad_diag import e1_v3_evaluation as v1
from ad_diag.e1_v2 import canonical_hash
from ad_diag.util import ROOT, load_json, sha

PROTOCOL_IDENTIFIER = "ad-diag-e1-v3-evaluation-v1.1"
CONTRACT_PATH = ROOT / "artifacts/manifests/e1_v3_evaluation_amendment_v1_1.json"
CONTRACT_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v3_evaluation_amendment_schema_v1_1.json"


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be an object")
    return value


def contract() -> Mapping[str, object]:
    payload = _mapping(load_json(CONTRACT_PATH), "E1-v3 evaluator v1.1 amendment")
    schema = _mapping(load_json(CONTRACT_SCHEMA_PATH), "v1.1 amendment schema")
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(dict(payload))
    identities = _mapping(payload["identities"], "identities")
    actual = {
        "parent_contract_sha256": sha(v1.CONTRACT_PATH),
        "parent_source_sha256": sha(Path(v1.__file__)),
        "source_sha256": sha(Path(__file__)),
        "schema_sha256": sha(CONTRACT_SCHEMA_PATH),
        "lightgbm_library_sha256": v1.REQUIRED_LIBRARY_SHA256,
    }
    if dict(identities) != actual:
        raise ValueError("E1-v3 evaluator v1.1 frozen identity mismatch")
    return payload


def inspect_backend() -> dict[str, object]:
    """Resolve the pinned native library through LightGBM's stable package layout."""
    import lightgbm as lgb
    import torch

    module = Path(lgb.__file__).resolve()
    expected = (ROOT / ".venv").resolve()
    if expected not in module.parents:
        raise RuntimeError("LightGBM is outside the repository virtual environment")
    library = module.parent / "lib/lib_lightgbm.so"
    nccl_value = torch.cuda.nccl.version()
    nccl = (
        ".".join(str(item) for item in nccl_value)
        if isinstance(nccl_value, tuple)
        else str(nccl_value)
    )
    actual = {
        "gpu_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "torch_version": str(torch.__version__),
        "cuda_runtime": str(torch.version.cuda),
        "nccl": nccl,
        "lightgbm_version": str(lgb.__version__),
        "lightgbm_module": str(module),
        "lightgbm_library": str(library.resolve()),
        "lightgbm_library_sha256": sha(library),
        "trained_device_type": "cuda",
        "trained_gpu_device_id": 0,
        "trained_num_gpu": 1,
        "prediction_backend": "lightgbm-native-tree-traversal",
    }
    required = {
        "gpu_available": True,
        "gpu_name": v1.REQUIRED_GPU,
        "torch_version": v1.REQUIRED_TORCH,
        "cuda_runtime": v1.REQUIRED_CUDA,
        "nccl": v1.REQUIRED_NCCL,
        "lightgbm_version": v1.REQUIRED_LIGHTGBM,
        "lightgbm_library_sha256": v1.REQUIRED_LIBRARY_SHA256,
        "trained_device_type": "cuda",
        "trained_gpu_device_id": 0,
        "trained_num_gpu": 1,
        "prediction_backend": "lightgbm-native-tree-traversal",
    }
    if {key: actual[key] for key in required} != required:
        raise RuntimeError("E1-v3 CUDA/backend identity mismatch")
    return actual


def authorize(freeze_commit: str, contract_sha256: str) -> Mapping[str, object]:
    payload = contract()
    v1.contract()
    head, status = v1._git_state()
    if head != freeze_commit or status:
        raise PermissionError("E1-v3 v1.1 evaluation requires its exact clean freeze commit")
    if sha(CONTRACT_PATH) != contract_sha256:
        raise PermissionError("E1-v3 v1.1 contract authorization mismatch")
    v1.protected_paths_absent()
    v1.evaluation_outputs_absent()
    return payload


def _claim_payload(
    freeze_commit: str,
    manifest: Mapping[str, object],
    representatives: Mapping[str, Mapping[str, object]],
    backend: Mapping[str, object],
) -> dict[str, object]:
    claim = v1._claim_payload(freeze_commit, v1.contract(), manifest, representatives, backend)
    evaluator = dict(_mapping(claim["evaluator"], "evaluator"))
    evaluator.update(
        {
            "protocol_identifier": PROTOCOL_IDENTIFIER,
            "source_sha256": sha(Path(__file__)),
            "contract_sha256": sha(CONTRACT_PATH),
        }
    )
    claim["evaluator"] = evaluator
    claim["run_identity"] = canonical_hash({"evaluator": evaluator, "inputs": claim["inputs"]})
    return claim


def execute_one_shot(freeze_commit: str, contract_sha256: str) -> Mapping[str, object]:
    with v1.evaluation_singleton():
        authorize(freeze_commit, contract_sha256)
        scientific_contract = v1.contract()
        manifest = v1.verify_population_manifest_only()
        lock, representatives = v1.verify_candidate_lock()
        backend = inspect_backend()
        boosters, model_artifacts = v1.load_boosters(lock, representatives)
        claim = _claim_payload(freeze_commit, manifest, representatives, backend)
        v1.claim_one_shot(claim)
        accessed = False
        try:
            v1.publish_ledger_state(claim, "ACCESS_CLAIMED", accessed=True)
            accessed = True
            family_results, integrity = v1.evaluate_stream(
                manifest, representatives, boosters, scientific_contract
            )
            d0_gates = _mapping(family_results["D0"]["acceptance_gates"], "D0 gates")
            passed = d0_gates["all_pass"] is True
            d0_metrics = _mapping(family_results["D0"]["metrics"], "D0 metrics")
            comparisons = {
                family: {
                    "micro_recall_delta_vs_D0": v1._number(
                        _mapping(family_results[family]["metrics"], "metrics")[
                            "micro_incident_recall"
                        ],
                        "family recall",
                    )
                    - v1._number(d0_metrics["micro_incident_recall"], "D0 recall"),
                    "false_alarm_rate_delta_vs_D0": v1._number(
                        _mapping(family_results[family]["metrics"], "metrics")[
                            "false_alarms_per_clean_campaign_day"
                        ],
                        "family false alarms",
                    )
                    - v1._number(
                        d0_metrics["false_alarms_per_clean_campaign_day"], "D0 false alarms"
                    ),
                }
                for family in v1.FAMILIES
            }
            result: dict[str, object] = {
                "kind": "e1_v3_validation_result",
                "schema_version": "e1-v3-evaluation-v1",
                "status": "COMPLETE",
                "disposition": "PASS" if passed else "FAIL",
                "run_identity": claim["run_identity"],
                "evaluator": claim["evaluator"],
                "inputs": claim["inputs"],
                "population_integrity": integrity,
                "model_artifacts": model_artifacts,
                "feature_schema": dict(
                    _mapping(v1.e1_v3.protocol()["feature_schema"], "feature schema")
                ),
                "backend": dict(backend),
                "family_results": family_results,
                "baseline_comparisons": comparisons,
                "confirmatory_primary": {
                    "family": "D0",
                    "candidate_identity": representatives["D0"]["candidate_identity"],
                    "gate_results": dict(d0_gates),
                    "all_gates_pass": passed,
                },
                "counters": {
                    "validation_access_count": 1,
                    "production_model_fits": 0,
                    "production_inference_campaigns": v1.CAMPAIGNS,
                    "production_tuning_operations": 0,
                    "production_recalibrations": 0,
                    "production_candidate_reselections": 0,
                },
                "access_attestations": {
                    "validation_accessed": True,
                    "validation_evaluated": True,
                    "E10_accessed": False,
                    "E11_accessed": False,
                },
            }
            result_hash = v1._atomic_new_json(v1.RESULT_PATH, result, v1.RESULT_SCHEMA_PATH)
            v1.publish_ledger_state(claim, "COMPLETE", accessed=True, result_sha256=result_hash)
            return result
        except BaseException as error:
            try:
                v1.publish_ledger_state(
                    claim,
                    "FAILED" if accessed else "INTERRUPTED",
                    accessed=accessed,
                    failure=error,
                )
            except (FileExistsError, PermissionError):
                pass
            raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Frozen E1-v3 evaluator v1.1")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify-contract")
    evaluator = commands.add_parser("evaluate")
    evaluator.add_argument("--freeze-commit", required=True)
    evaluator.add_argument("--contract-sha256", required=True)
    evaluator.add_argument("--acknowledge-one-shot", action="store_true")
    commands.add_parser("verify-result")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    options = _parser().parse_args(argv)
    if options.command == "verify-contract":
        contract()
        v1.verify_population_manifest_only()
        v1.verify_candidate_lock()
        backend = inspect_backend()
        output: object = {
            "status": "FROZEN",
            "contract_sha256": sha(CONTRACT_PATH),
            "lightgbm_library_sha256": backend["lightgbm_library_sha256"],
            "validation_records_opened": False,
        }
    elif options.command == "evaluate":
        if not options.acknowledge_one_shot:
            raise PermissionError("E1-v3 production evaluation requires one-shot acknowledgement")
        output = execute_one_shot(options.freeze_commit, options.contract_sha256)
    else:
        output = v1.verify_result()
    print(json.dumps(output, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
