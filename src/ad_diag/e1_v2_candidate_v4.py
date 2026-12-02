from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from ad_diag import e1_v2_candidate_v3 as v3
from ad_diag.e1_v2 import canonical_hash
from ad_diag.util import ROOT, atomic_json, load_json, now, sha

PROTOCOL_PATH = ROOT / "artifacts/manifests/e1_v2_preregistration_v4.json"
SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_candidate_lock_schema_v4.json"
V3_PROTOCOL_PATH = ROOT / "artifacts/manifests/e1_v2_preregistration_v3.json"
V3_RUNNER_PATH = ROOT / "src/ad_diag/e1_v2_candidate_v3.py"
V3_SCHEMA_PATH = ROOT / "artifacts/manifests/e1_v2_candidate_lock_schema_v3.json"
CACHE_ROOT = ROOT / "artifacts/cache/e1_v2_v4"
LOCK_PATH = CACHE_ROOT / "candidate_lock.json"
METRICS_PATH = CACHE_ROOT / "candidate_metrics.json"
CASE_EVIDENCE_PATH = CACHE_ROOT / "candidate_case_evidence.json"
MODEL_ROOT = CACHE_ROOT / "models"
RUN_PATH = CACHE_ROOT / "candidate_run.json"
PROTOCOL_VERSION = "e1-v2-preregistration-v4"
PROTOCOL_IDENTIFIER = "ad-diag-e1-v2-family-lock-amendment"
PARENT_COMMIT = "1f18c34cf78d6985a33960c7fe98355ac6977d77"
PARENT_PROTOCOL_SHA256 = "61eedc14722ed2035b61c866b42c39e79a1fa3c0188be98ae0f71971fa905630"
PARENT_RUNNER_SHA256 = "7ec4f45cf11c9beda883c3a060b642b9ef34cea3984d36bd84b068a273820876"
PARENT_SCHEMA_SHA256 = "aa978fd1223d6e94069718cd90e25acdb42530ccabf2a44e98e012879c843c78"
FAMILIES = ("D0", "D1", "D2", "D3", "D4", "D5")
GPU_FAMILIES = frozenset({"D2", "D3", "D4"})
EXPECTED_COUNTS = {"D0": 98, "D1": 54, "D2": 36, "D3": 144, "D4": 360, "D5": 12}
CASE_EVIDENCE_SCHEMA = {
    "required": [
        "candidate_identity",
        "detector",
        "campaign_id",
        "fault_family",
        "severity",
        "campaign_archetype",
        "detected",
        "delay",
        "onset_absolute_error_intervals",
        "pre_false_alarms",
        "pre_days",
        "latency_ms",
    ],
    "version": "e1-v2-v4-case-evidence-v1",
}


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be an object")
    return value


def _sequence(value: object, label: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"{label} must be an array")
    return value


def _number(value: object, label: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{label} must be numeric")
    return float(value)


def _integer(value: object, label: str) -> int:
    value = _number(value, label)
    if not value.is_integer():
        raise ValueError(f"{label} must be integral")
    return int(value)


def candidate_program(protocol: Mapping[str, object]) -> Mapping[str, object]:
    return _mapping(protocol["corrected_candidate_program"], "candidate program")


def feature_schema(program: Mapping[str, object]) -> Mapping[str, object]:
    families = _mapping(program["families"], "families")
    return {
        family: list(
            _sequence(_mapping(families[family], family)["features"], f"{family} features")
        )
        for family in FAMILIES
    }


def load_protocol(path: Path = PROTOCOL_PATH) -> Mapping[str, object]:
    protocol = _mapping(load_json(path), "v4 protocol")
    if (
        protocol.get("protocol_version") != PROTOCOL_VERSION
        or protocol.get("protocol_identifier") != PROTOCOL_IDENTIFIER
        or protocol.get("status") != "FROZEN"
    ):
        raise ValueError("v4 protocol identity or state is invalid")
    parent = _mapping(protocol["parent_v3"], "parent v3")
    expected_parent = {
        "freeze_commit": PARENT_COMMIT,
        "protocol_sha256": PARENT_PROTOCOL_SHA256,
        "runner_sha256": PARENT_RUNNER_SHA256,
        "lock_schema_sha256": PARENT_SCHEMA_SHA256,
    }
    if any(parent.get(name) != value for name, value in expected_parent.items()):
        raise ValueError("v4 parent identity mismatch")
    if sha(V3_PROTOCOL_PATH) != PARENT_PROTOCOL_SHA256:
        raise ValueError("parent v3 protocol changed")
    if sha(V3_RUNNER_PATH) != PARENT_RUNNER_SHA256 or sha(V3_SCHEMA_PATH) != PARENT_SCHEMA_SHA256:
        raise ValueError("parent v3 implementation changed")
    runner = _mapping(protocol["candidate_runner"], "candidate runner")
    if runner.get("source_sha256") != sha(Path(__file__)):
        raise ValueError("v4 runner source identity mismatch")
    schema = _mapping(protocol["candidate_lock_schema"], "candidate lock schema")
    if schema.get("sha256") != sha(SCHEMA_PATH):
        raise ValueError("v4 lock schema identity mismatch")
    program = candidate_program(protocol)
    parent_program = candidate_program(_mapping(load_json(V3_PROTOCOL_PATH), "v3 protocol"))
    program_hash = canonical_hash(program)
    if program_hash != canonical_hash(parent_program):
        raise ValueError("v4 candidate program differs from v3")
    equivalence = _mapping(protocol["program_equivalence"], "program equivalence")
    if equivalence.get("canonical_sha256") != program_hash:
        raise ValueError("v4 candidate-program hash mismatch")
    if equivalence.get("feature_schema_sha256") != canonical_hash(feature_schema(program)):
        raise ValueError("v4 feature-schema hash mismatch")
    rule_hashes = _mapping(protocol["selection_rule_hashes"], "selection rule hashes")
    rules = _mapping(protocol["selection_rules"], "selection rules")
    expected_rule_hashes = {
        "acceptance_gates": canonical_hash(protocol["acceptance_gates"]),
        "family": canonical_hash(rules["family"]),
        "global": canonical_hash(rules["global"]),
    }
    if dict(rule_hashes) != expected_rule_hashes:
        raise ValueError("v4 frozen selection-rule hashes mismatch")
    specs = v3.enumerate_candidate_specs(protocol)
    actual_counts = {family: sum(spec.detector == family for spec in specs) for family in FAMILIES}
    if actual_counts != EXPECTED_COUNTS or len(specs) != 704:
        raise ValueError("v4 candidate counts differ from v3")
    return protocol


def authorize(freeze_commit: str, protocol_sha256: str) -> Mapping[str, object]:
    state = v3.historical._git_state()
    if state["head"] != freeze_commit or not state["clean"]:
        raise PermissionError("v4 execution requires the exact clean authorized commit")
    if sha(PROTOCOL_PATH) != protocol_sha256:
        raise PermissionError("authorized v4 protocol hash mismatch")
    return load_protocol()


def _metrics(row: Mapping[str, object]) -> Mapping[str, object]:
    return _mapping(row["metrics"], "candidate metrics")


def failed_gates(row: Mapping[str, object], gates: Mapping[str, object]) -> list[str]:
    metrics = _metrics(row)
    failed: list[str] = []
    recall = metrics.get("event_recall")
    false_alarms = metrics.get("false_alarms_per_campaign_day")
    delay = metrics.get("median_detection_delay_intervals")
    if recall is None or _number(recall, "recall") < _number(gates["event_recall_min"], "gate"):
        failed.append("event_recall")
    if false_alarms is None or _number(false_alarms, "false alarms") > _number(
        gates["false_alarms_per_campaign_day_max"], "gate"
    ):
        failed.append("false_alarms_per_campaign_day")
    if delay is None or _number(delay, "median delay") > _number(
        gates["median_detection_delay_intervals_max"], "gate"
    ):
        failed.append("median_detection_delay_intervals")
    return failed


def _selection_key(row: Mapping[str, object]) -> tuple[float, float, float, float, str]:
    metrics = _metrics(row)

    def value(name: str) -> float:
        item = metrics.get(name)
        return float("inf") if item is None else _number(item, name)

    return (
        value("median_detection_delay_intervals"),
        value("mean_detection_delay_intervals"),
        value("false_alarms_per_campaign_day"),
        value("p95_detector_latency_ms"),
        str(row["identity"]),
    )


def _fallback_key(row: Mapping[str, object]) -> tuple[float, float, float, float, float, str]:
    recall = _metrics(row).get("event_recall")
    return (-(_number(recall, "recall") if recall is not None else 0.0), *_selection_key(row))


def _display_key(values: Sequence[float | str]) -> list[float | str]:
    import math

    return ["INF" if isinstance(value, float) and math.isinf(value) else value for value in values]


def _candidate_payload(row: Mapping[str, object], gates: Mapping[str, object]) -> dict[str, object]:
    configuration_value = row.get("model_configuration")
    configuration = (
        None
        if configuration_value is None
        else dict(_mapping(configuration_value, "model configuration"))
    )
    seeds = [] if configuration is None else [_integer(configuration["seed"], "model seed")]
    return {
        "candidate_identity": str(row["identity"]),
        "detector_family": str(row["detector"]),
        "parameters": dict(_mapping(row["parameters"], "parameters")),
        "model_configuration": configuration,
        "seeds": seeds,
        "calibration_metrics": dict(_metrics(row)),
        "failed_gates": failed_gates(row, gates),
    }


def select_family_representatives(
    rows: Sequence[Mapping[str, object]], protocol: Mapping[str, object]
) -> dict[str, dict[str, object]]:
    gates = _mapping(protocol["acceptance_gates"], "acceptance gates")
    result: dict[str, dict[str, object]] = {}
    for family in FAMILIES:
        family_rows = [row for row in rows if row.get("detector") == family]
        if len(family_rows) != EXPECTED_COUNTS[family]:
            raise ValueError(f"{family} candidate count mismatch")
        eligible = [row for row in family_rows if not failed_gates(row, gates)]
        if eligible:
            selected = min(eligible, key=_selection_key)
            status = "eligible_family_champion"
        else:
            false_alarm_limit = _number(gates["false_alarms_per_campaign_day_max"], "gate")

            def positive_recall(row: Mapping[str, object]) -> bool:
                recall = _metrics(row).get("event_recall")
                return recall is not None and _number(recall, "recall") > 0

            safe = [
                row
                for row in family_rows
                if positive_recall(row)
                and _number(_metrics(row)["false_alarms_per_campaign_day"], "false alarms")
                <= false_alarm_limit
            ]
            nonzero = [row for row in family_rows if positive_recall(row)]
            selected = min(safe or nonzero or family_rows, key=_fallback_key)
            status = "best_observed_ineligible"
        payload = _candidate_payload(selected, gates)
        payload.update(
            {
                "selection_status": status,
                "eligible": bool(eligible),
                "ranking_evidence": {
                    "family_candidate_count": len(family_rows),
                    "eligible_candidate_count": len(eligible),
                    "selected_rank": 1,
                    "tie_break_values": _display_key(
                        _selection_key(selected) if eligible else _fallback_key(selected)
                    ),
                },
            }
        )
        result[family] = payload
    return result


def select_global_primary(
    family_selections: Mapping[str, Mapping[str, object]],
) -> dict[str, object]:
    eligible = [value for value in family_selections.values() if value.get("eligible") is True]
    if not eligible:
        return {"primary_selection_status": "no_eligible_primary", "selection": None}

    def key(value: Mapping[str, object]) -> tuple[float, float, float, float, str]:
        row = {
            "identity": value["candidate_identity"],
            "metrics": value["calibration_metrics"],
        }
        return _selection_key(row)

    selected = min(eligible, key=key)
    return {
        "primary_selection_status": "eligible_primary_selected",
        "selection": {
            "candidate_identity": selected["candidate_identity"],
            "detector_family": selected["detector_family"],
            "tie_break_values": _display_key(key(selected)),
        },
    }


def _artifact_identity(
    path: Path, kind: str, count: int, per_family: Mapping[str, int]
) -> dict[str, object]:
    return {
        "kind": kind,
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "sha256": sha(path),
        "schema_sha256": canonical_hash(CASE_EVIDENCE_SCHEMA) if kind == "per_case" else None,
        "total_count": count,
        "per_family_counts": dict(per_family),
    }


def build_lock_payload(
    *,
    freeze_commit: str,
    protocol_sha256: str,
    protocol: Mapping[str, object],
    rows: Sequence[Mapping[str, object]],
    model_hashes: Mapping[str, str],
    train_input: Mapping[str, object],
    calibration_input: Mapping[str, object],
    metrics_identity: Mapping[str, object],
    case_identity: Mapping[str, object],
    cuda: Mapping[str, object],
    lightgbm: Mapping[str, object],
) -> dict[str, object]:
    program = candidate_program(protocol)
    family_selections = select_family_representatives(rows, protocol)
    primary = select_global_primary(family_selections)
    rules = _mapping(protocol["selection_rules"], "selection rules")
    counts = {family: sum(row.get("detector") == family for row in rows) for family in FAMILIES}
    model_bindings = []
    for path, digest in sorted(model_hashes.items()):
        parts = Path(path).parts
        model_bindings.append(
            {
                "path": path,
                "sha256": digest,
                "model_configuration_id": parts[-2],
                "quantile": {"q0_1.txt": "q10", "q0_5.txt": "q50", "q0_9.txt": "q90"}[parts[-1]],
            }
        )
    return {
        "kind": "e1_v2_v4_candidate_lock",
        "schema_version": "e1-v2-candidate-lock-v4",
        "lock_identity": canonical_hash(
            {
                "freeze_commit": freeze_commit,
                "protocol_sha256": protocol_sha256,
                "rows": [row["identity"] for row in rows],
            }
        ),
        "status": "COMPLETE",
        "partial": False,
        "successful_completion": True,
        "created_at": now(),
        "freeze_commit": freeze_commit,
        "parent_v3": dict(_mapping(protocol["parent_v3"], "parent v3")),
        "protocol_identifier": PROTOCOL_IDENTIFIER,
        "protocol_sha256": protocol_sha256,
        "runner_source_sha256": sha(Path(__file__)),
        "candidate_lock_schema_sha256": sha(SCHEMA_PATH),
        "candidate_program_sha256": canonical_hash(program),
        "search_space_sha256": canonical_hash(_mapping(program["families"], "families")),
        "feature_schema_sha256": canonical_hash(feature_schema(program)),
        "train_input": dict(train_input),
        "calibration_input": dict(calibration_input),
        "campaign_isolation": {"campaign_disjoint": True, "overlap": 0},
        "candidate_counts": {"total": len(rows), "per_family": counts},
        "compute_budget": {
            "identity_sha256": canonical_hash(program["compute_budget"]),
            "contract": program["compute_budget"],
        },
        "acceptance_gates": {
            "identity_sha256": canonical_hash(protocol["acceptance_gates"]),
            "contract": protocol["acceptance_gates"],
        },
        "family_selection_rule": {
            "identity_sha256": canonical_hash(rules["family"]),
            "contract": rules["family"],
        },
        "global_selection_rule": {
            "identity_sha256": canonical_hash(rules["global"]),
            "contract": rules["global"],
        },
        "family_selections": family_selections,
        "primary_selection": primary,
        "fitted_model_artifact_hashes": model_bindings,
        "candidate_metrics_artifact": dict(metrics_identity),
        "per_case_evidence_artifact": dict(case_identity),
        "cuda": dict(cuda),
        "lightgbm": dict(lightgbm),
        "access_attestations": {
            "dev_accessed": False,
            "validation_accessed": False,
            "E10_accessed": False,
            "E11_accessed": False,
        },
        "atomic_completion": {
            "final_lock_published_last": True,
            "all_referenced_artifacts_validated_before_publish": True,
        },
    }


def _validate_family_selection(
    family: str, value: Mapping[str, object], protocol: Mapping[str, object]
) -> None:
    if value.get("detector_family") != family:
        raise ValueError("family selection detector mismatch")
    status = value.get("selection_status")
    eligible = value.get("eligible")
    if (status, eligible) not in {
        ("eligible_family_champion", True),
        ("best_observed_ineligible", False),
    }:
        raise ValueError("family eligibility representation is invalid")
    gates = _mapping(protocol["acceptance_gates"], "gates")
    synthetic_row = {
        "identity": value["candidate_identity"],
        "metrics": value["calibration_metrics"],
    }
    failures = failed_gates(synthetic_row, gates)
    if list(_sequence(value["failed_gates"], "failed gates")) != failures:
        raise ValueError("family failed-gate evidence mismatch")
    if bool(failures) == bool(eligible):
        raise ValueError("family eligibility contradicts frozen gates")
    matching = [
        spec
        for spec in v3.enumerate_candidate_specs(protocol)
        if spec.detector == family
        and spec.identity == value.get("candidate_identity")
        and dict(spec.parameters) == value.get("parameters")
    ]
    if len(matching) != 1:
        raise ValueError("family candidate identity or parameters are outside the frozen program")
    configuration_value = value.get("model_configuration")
    seeds = list(_sequence(value["seeds"], "candidate seeds"))
    if family in GPU_FAMILIES:
        configuration = _mapping(configuration_value, "GPU model configuration")
        if configuration.get("identity") != matching[0].model_config_id:
            raise ValueError("family model configuration identity mismatch")
        if seeds != [configuration.get("seed")]:
            raise ValueError("family model seed mismatch")
    elif configuration_value is not None or seeds:
        raise ValueError("non-LightGBM family cannot bind a model configuration")


def validate_contract_keys(lock: Mapping[str, object], schema: Mapping[str, object]) -> None:
    required = {str(item) for item in _sequence(schema["required"], "required fields")}
    if set(lock) != required:
        raise ValueError("v4 lock fields differ from the strict schema")
    selections = _mapping(lock["family_selections"], "family selections")
    if set(selections) != set(FAMILIES):
        raise ValueError("v4 lock must contain exactly D0-D5 family selections")
    candidate_fields = {
        "candidate_identity",
        "detector_family",
        "parameters",
        "model_configuration",
        "seeds",
        "calibration_metrics",
        "failed_gates",
        "selection_status",
        "eligible",
        "ranking_evidence",
    }
    ranking_fields = {
        "family_candidate_count",
        "eligible_candidate_count",
        "selected_rank",
        "tie_break_values",
    }
    metric_fields = {
        "event_recall",
        "events",
        "false_alarms_per_campaign_day",
        "mean_detection_delay_intervals",
        "median_detection_delay_intervals",
        "onset_absolute_error_intervals",
        "p95_detector_latency_ms",
    }
    for family in FAMILIES:
        value = _mapping(selections[family], family)
        if set(value) != candidate_fields:
            raise ValueError("family selection contains unknown or missing fields")
        if set(_mapping(value["ranking_evidence"], "ranking evidence")) != ranking_fields:
            raise ValueError("family ranking evidence contains unknown or missing fields")
        if set(_mapping(value["calibration_metrics"], "metrics")) != metric_fields:
            raise ValueError("calibration metrics contain unknown or missing fields")
    primary = _mapping(lock["primary_selection"], "primary selection")
    if set(primary) != {"primary_selection_status", "selection"}:
        raise ValueError("primary selection contains unknown or missing fields")


def validate_lock_payload(
    lock: Mapping[str, object],
    protocol: Mapping[str, object],
    expected_freeze_commit: str | None = None,
) -> None:
    schema = _mapping(load_json(SCHEMA_PATH), "v4 schema")
    validate_contract_keys(lock, schema)
    if lock.get("status") != "COMPLETE" or lock.get("partial") is not False:
        raise ValueError("v4 candidate lock is not COMPLETE")
    if lock.get("successful_completion") is not True:
        raise ValueError("v4 candidate lock completion marker is invalid")
    if expected_freeze_commit is not None and lock.get("freeze_commit") != expected_freeze_commit:
        raise ValueError("v4 lock freeze commit mismatch")
    if lock.get("protocol_sha256") != sha(PROTOCOL_PATH):
        raise ValueError("v4 lock protocol hash mismatch")
    if lock.get("runner_source_sha256") != sha(Path(__file__)):
        raise ValueError("v4 lock runner hash mismatch")
    if lock.get("candidate_lock_schema_sha256") != sha(SCHEMA_PATH):
        raise ValueError("v4 lock schema hash mismatch")
    program = candidate_program(protocol)
    if lock.get("candidate_program_sha256") != canonical_hash(program):
        raise ValueError("v4 lock candidate-program hash mismatch")
    if lock.get("feature_schema_sha256") != canonical_hash(feature_schema(program)):
        raise ValueError("v4 lock feature-schema hash mismatch")
    counts = _mapping(lock["candidate_counts"], "candidate counts")
    if counts.get("total") != 704 or counts.get("per_family") != EXPECTED_COUNTS:
        raise ValueError("v4 lock candidate counts mismatch")
    isolation = _mapping(lock["campaign_isolation"], "campaign isolation")
    if isolation != {"campaign_disjoint": True, "overlap": 0}:
        raise ValueError("v4 lock campaign isolation mismatch")
    parent_protocol = _mapping(load_json(V3_PROTOCOL_PATH), "parent protocol")
    frozen_inputs = _mapping(
        _mapping(parent_protocol["candidate_runner"], "parent runner")["inputs"],
        "frozen inputs",
    )
    for role in ("train", "calibration"):
        actual = _mapping(lock[f"{role}_input"], f"{role} input")
        expected = _mapping(frozen_inputs[role], f"frozen {role} input")
        if (
            actual.get("role") != role
            or actual.get("source_sha256") != frozen_inputs["twin_sha256"]
            or actual.get("campaigns") != expected["campaigns"]
            or actual.get("campaign_ids_sha256") != expected["campaign_ids_sha256"]
        ):
            raise ValueError(f"v4 lock {role} input identity mismatch")
    selections = _mapping(lock["family_selections"], "family selections")
    for family in FAMILIES:
        _validate_family_selection(family, _mapping(selections[family], family), protocol)
    primary = _mapping(lock["primary_selection"], "primary selection")
    eligible = {
        family: _mapping(selections[family], family)
        for family in FAMILIES
        if _mapping(selections[family], family).get("eligible") is True
    }
    if eligible:
        if primary.get("primary_selection_status") != "eligible_primary_selected":
            raise ValueError("eligible families require a global primary")
        selected = _mapping(primary.get("selection"), "primary candidate")
        if selected.get("candidate_identity") not in {
            item["candidate_identity"] for item in eligible.values()
        }:
            raise ValueError("global primary is not an eligible family champion")
    elif primary != {"primary_selection_status": "no_eligible_primary", "selection": None}:
        raise ValueError("no-eligible primary state is invalid")
    rules = _mapping(protocol["selection_rules"], "rules")
    for name, source in (
        ("family_selection_rule", rules["family"]),
        ("global_selection_rule", rules["global"]),
    ):
        value = _mapping(lock[name], name)
        if (
            value.get("identity_sha256") != canonical_hash(source)
            or value.get("contract") != source
        ):
            raise ValueError(f"{name} identity mismatch")
    gates = _mapping(lock["acceptance_gates"], "acceptance gates")
    if gates.get("identity_sha256") != canonical_hash(protocol["acceptance_gates"]):
        raise ValueError("acceptance-gate identity mismatch")
    case_artifact = _mapping(lock["per_case_evidence_artifact"], "case evidence")
    if case_artifact.get("schema_sha256") != canonical_hash(CASE_EVIDENCE_SCHEMA):
        raise ValueError("per-case evidence schema hash mismatch")
    if case_artifact.get("total_count") != 35_200 or case_artifact.get("per_family_counts") != {
        family: count * 50 for family, count in EXPECTED_COUNTS.items()
    }:
        raise ValueError("per-case evidence counts mismatch")
    access = _mapping(lock["access_attestations"], "access attestations")
    if any(
        access.get(name) is not False
        for name in ("dev_accessed", "validation_accessed", "E10_accessed", "E11_accessed")
    ):
        raise PermissionError("v4 lock reports prohibited access")
    models = _sequence(lock["fitted_model_artifact_hashes"], "models")
    if len(models) != 36:
        raise ValueError("v4 lock must bind 36 q10/q50/q90 model artifacts")
    model_tuples: set[tuple[str, str]] = set()
    for item in models:
        model = _mapping(item, "model artifact")
        if set(model) != {"path", "sha256", "model_configuration_id", "quantile"}:
            raise ValueError("v4 model artifact contains unknown or missing fields")
        path = ROOT / str(model["path"])
        digest = model["sha256"]
        if not isinstance(digest, str) or not path.is_file() or sha(path) != digest:
            raise ValueError("v4 fitted-model artifact hash mismatch")
        model_tuples.add((str(model["model_configuration_id"]), str(model["quantile"])))
    expected_model_tuples = {
        (str(configuration["identity"]), quantile)
        for configuration in v3.model_configurations(protocol)
        for quantile in ("q10", "q50", "q90")
    }
    if model_tuples != expected_model_tuples:
        raise ValueError("v4 fitted-model configuration/quantile coverage mismatch")
    loaded_artifacts: dict[str, Mapping[str, object]] = {}
    for artifact_name in ("candidate_metrics_artifact", "per_case_evidence_artifact"):
        artifact = _mapping(lock[artifact_name], artifact_name)
        path = ROOT / str(artifact["path"])
        if not path.is_file() or sha(path) != artifact.get("sha256"):
            raise ValueError(f"{artifact_name} hash mismatch")
        loaded_artifacts[artifact_name] = _mapping(load_json(path), artifact_name)
    metrics_payload = loaded_artifacts["candidate_metrics_artifact"]
    if metrics_payload.get("status") != "COMPLETE" or metrics_payload.get("partial") is not False:
        raise ValueError("v4 candidate metrics are not COMPLETE")
    candidate_values = _sequence(metrics_payload.get("candidates"), "candidate metrics rows")
    candidate_rows = [_mapping(row, "candidate row") for row in candidate_values]
    if len(candidate_rows) != 704 or len({str(row["identity"]) for row in candidate_rows}) != 704:
        raise ValueError("v4 candidate metrics are incomplete or duplicated")
    replayed_families = select_family_representatives(candidate_rows, protocol)
    if dict(selections) != replayed_families:
        raise ValueError("v4 family selections do not replay from calibration metrics")
    if dict(primary) != select_global_primary(replayed_families):
        raise ValueError("v4 global primary does not replay from family selections")
    case_payload = loaded_artifacts["per_case_evidence_artifact"]
    if (
        case_payload.get("status") != "COMPLETE"
        or case_payload.get("partial") is not False
        or case_payload.get("schema_sha256") != canonical_hash(CASE_EVIDENCE_SCHEMA)
    ):
        raise ValueError("v4 per-case evidence identity is invalid")
    case_records = _sequence(case_payload.get("records"), "case records")
    if len(case_records) != 35_200:
        raise ValueError("v4 per-case evidence record count mismatch")
    case_family_counts = {family: 0 for family in FAMILIES}
    candidate_ids = {str(row["identity"]): str(row["detector"]) for row in candidate_rows}
    for item in case_records:
        record = _mapping(item, "case record")
        if set(record) != set(CASE_EVIDENCE_SCHEMA["required"]):
            raise ValueError("v4 per-case evidence row schema mismatch")
        identity = str(record["candidate_identity"])
        family = str(record["detector"])
        if candidate_ids.get(identity) != family or family not in case_family_counts:
            raise ValueError("v4 per-case evidence candidate identity mismatch")
        case_family_counts[family] += 1
    expected_case_counts = {family: count * 50 for family, count in EXPECTED_COUNTS.items()}
    if case_family_counts != expected_case_counts:
        raise ValueError("v4 per-case family counts mismatch")
    cuda = _mapping(lock["cuda"], "CUDA")
    if (
        cuda.get("available") is not True
        or cuda.get("device") != "cuda:0"
        or cuda.get("name") != v3.historical.REQUIRED_GPU
    ):
        raise ValueError("v4 CUDA identity mismatch")
    lightgbm = _mapping(lock["lightgbm"], "LightGBM")
    expected_lgb = {
        "version": v3.historical.EXPECTED_LIGHTGBM_VERSION,
        "device_type": "cuda",
        "gpu_device_id": 0,
        "num_gpu": 1,
        "num_threads": 4,
        "library_sha256": v3.historical.EXPECTED_LIGHTGBM_LIBRARY_SHA256,
    }
    if any(lightgbm.get(name) != value for name, value in expected_lgb.items()):
        raise ValueError("v4 LightGBM identity mismatch")


def write_candidate_lock(
    path: Path, payload: Mapping[str, object], protocol: Mapping[str, object]
) -> None:
    freeze_commit = str(payload.get("freeze_commit"))
    validate_lock_payload(payload, protocol, freeze_commit)
    if path.exists():
        raise RuntimeError("completed v4 candidate lock is immutable")
    atomic_json(path, dict(payload))
    validate_lock_payload(_mapping(load_json(path), "published v4 lock"), protocol, freeze_commit)


def resume_artifact(
    manifest: object, expected_identity: str, artifact_path: Path, expected_sha256: str | None
) -> str:
    if manifest is None:
        if artifact_path.exists():
            raise RuntimeError("unmanifested v4 artifact")
        return "NEW"
    value = _mapping(manifest, "artifact manifest")
    if value.get("identity") != expected_identity:
        raise RuntimeError("conflicting v4 artifact identity")
    if value.get("status") == "COMPLETE" and value.get("partial") is False:
        if (
            expected_sha256 is None
            or not artifact_path.is_file()
            or sha(artifact_path) != expected_sha256
        ):
            raise RuntimeError("completed v4 artifact hash mismatch")
        return "REUSE"
    raise RuntimeError("partial v4 artifacts require safe regeneration before execution")


def dry_run(freeze_commit: str, protocol_sha256: str) -> Mapping[str, object]:
    protocol = authorize(freeze_commit, protocol_sha256)
    result = v3.dry_run(freeze_commit, PARENT_PROTOCOL_SHA256)
    return {
        **result,
        "candidate_program_sha256": canonical_hash(candidate_program(protocol)),
        "feature_schema_sha256": canonical_hash(feature_schema(candidate_program(protocol))),
    }


def execute_candidate_program(freeze_commit: str, protocol_sha256: str) -> Mapping[str, object]:
    """Run only after a later turn authorizes the exact v4 freeze."""
    import lightgbm as lgb

    protocol = authorize(freeze_commit, protocol_sha256)
    if LOCK_PATH.exists():
        lock = _mapping(load_json(LOCK_PATH), "existing v4 lock")
        validate_lock_payload(lock, protocol, freeze_commit)
        return lock
    dry = dry_run(freeze_commit, protocol_sha256)
    run_identity = canonical_hash(
        {
            "freeze_commit": freeze_commit,
            "protocol_sha256": protocol_sha256,
            "runner_source_sha256": sha(Path(__file__)),
            "train_input": dry["train_input"],
            "calibration_input": dry["calibration_input"],
        }
    )
    existing_run = load_json(RUN_PATH)
    if existing_run is not None:
        run = _mapping(existing_run, "v4 run manifest")
        if run.get("identity") != run_identity:
            raise RuntimeError("conflicting v4 run identity")
        if run.get("status") == "COMPLETE":
            raise RuntimeError("completed v4 run is missing its immutable lock")
        if run.get("status") != "RUNNING":
            raise RuntimeError("invalid v4 run state")
        if METRICS_PATH.exists() or CASE_EVIDENCE_PATH.exists():
            raise RuntimeError("partial final v4 evidence requires safe manual review")
    else:
        atomic_json(
            RUN_PATH,
            {
                "kind": "e1_v2_v4_candidate_run",
                "status": "RUNNING",
                "partial": True,
                "identity": run_identity,
                "started_at": now(),
            },
        )
    train = v3.historical.load_partition("train")
    calibration = v3.historical.load_partition("calibration")
    cuda, lightgbm_identity = v3.historical._cuda_identity()
    program = candidate_program(protocol)
    seeds = [_integer(value, "seed") for value in _sequence(program["model_seeds"], "seeds")]
    x_train, y_train = v3.historical.training_matrix("train", train, seeds[0])
    cases = v3._base_cases(calibration)
    specs = v3.enumerate_candidate_specs(protocol)
    rows: list[dict[str, object]] = []
    case_rows: list[dict[str, object]] = []

    def record(
        spec: v3.CandidateSpec,
        measured: Mapping[str, object],
        configuration: Mapping[str, object] | None,
    ) -> None:
        values = dict(measured)
        records = values.pop("case_records", None)
        if not isinstance(records, list) or len(records) != 50:
            raise RuntimeError("v4 candidate is missing 50 per-case records")
        row: dict[str, object] = {
            "identity": spec.identity,
            "detector": spec.detector,
            "parameters": dict(spec.parameters),
            "model_config_id": spec.model_config_id,
            "metrics": values,
        }
        if configuration is not None:
            row["model_configuration"] = dict(configuration)
        rows.append(row)
        for case_record in records:
            evidence = dict(_mapping(case_record, "case record"))
            evidence.update({"candidate_identity": spec.identity, "detector": spec.detector})
            if set(evidence) != set(CASE_EVIDENCE_SCHEMA["required"]):
                raise RuntimeError("v4 per-case evidence schema mismatch")
            case_rows.append(evidence)

    for spec in specs:
        if spec.model_config_id is None:
            record(spec, v3.evaluate_candidate(spec, cases), None)

    dataset = lgb.Dataset(x_train, label=y_train, params={"max_bin": 63})
    model_hashes: dict[str, str] = {}
    for configuration in v3.model_configurations(protocol):
        config_id = str(configuration["identity"])
        root = MODEL_ROOT / config_id
        manifest_path = root / "manifest.json"
        bundle_identity = canonical_hash(
            {
                "run_identity": run_identity,
                "configuration": configuration,
                "quantiles": [0.1, 0.5, 0.9],
            }
        )
        existing = load_json(manifest_path)
        artifact_names = (
            [path.name for path in root.iterdir() if path.name != manifest_path.name]
            if root.exists()
            else []
        )
        decision = v3.resume_bundle_decision(existing, bundle_identity, artifact_names)
        boosters: dict[str, v3.Predictor] = {}
        if decision == "REUSE":
            models = _mapping(_mapping(existing, "model bundle")["models"], "models")
            if set(models) != {"0.1", "0.5", "0.9"}:
                raise RuntimeError("reused v4 model bundle lacks q10/q50/q90")
            from ad_diag.digital_twin import _booster_has_cuda_device_zero

            for quantile, digest in models.items():
                path = root / f"q{quantile.replace('.', '_')}.txt"
                if not path.is_file() or sha(path) != digest:
                    raise RuntimeError("reused v4 model hash mismatch")
                booster = lgb.Booster(model_file=str(path))
                _booster_has_cuda_device_zero(booster)
                boosters[quantile] = booster
                model_hashes[str(path.relative_to(ROOT)).replace("\\", "/")] = str(digest)
        else:
            atomic_json(
                manifest_path,
                {
                    "kind": "e1_v2_v4_model_bundle",
                    "status": "RUNNING",
                    "partial": True,
                    "identity": bundle_identity,
                },
            )
            params = {
                "objective": "quantile",
                "device_type": "cuda",
                "gpu_device_id": 0,
                "num_gpu": 1,
                "num_threads": 4,
                "max_bin": 63,
                "num_leaves": _integer(configuration["num_leaves"], "leaves"),
                "learning_rate": _number(configuration["learning_rate"], "rate"),
                "seed": _integer(configuration["seed"], "seed"),
                "feature_fraction_seed": _integer(configuration["seed"], "seed"),
                "bagging_seed": _integer(configuration["seed"], "seed"),
                "verbosity": -1,
            }
            completed: dict[str, str] = {}
            for quantile_value in (0.1, 0.5, 0.9):
                booster = lgb.train(
                    {**params, "alpha": quantile_value},
                    dataset,
                    num_boost_round=_integer(configuration["boosting_rounds"], "rounds"),
                )
                from ad_diag.digital_twin import _booster_has_cuda_device_zero

                _booster_has_cuda_device_zero(booster)
                quantile = str(quantile_value)
                path = root / f"q{quantile.replace('.', '_')}.txt"
                digest = v3.historical._atomic_model(booster, path)
                boosters[quantile] = booster
                completed[quantile] = digest
                model_hashes[str(path.relative_to(ROOT)).replace("\\", "/")] = digest
            atomic_json(
                manifest_path,
                {
                    "kind": "e1_v2_v4_model_bundle",
                    "status": "COMPLETE",
                    "partial": False,
                    "identity": bundle_identity,
                    "models": completed,
                },
            )
        predicted_cases = v3._predicted_cases(cases, boosters)
        for spec in specs:
            if spec.model_config_id == config_id:
                record(spec, v3.evaluate_candidate(spec, predicted_cases), configuration)

    rows.sort(key=lambda row: str(row["identity"]))
    case_rows.sort(key=lambda row: (str(row["candidate_identity"]), str(row["campaign_id"])))
    if len(rows) != 704 or len(case_rows) != 35_200 or len(model_hashes) != 36:
        raise RuntimeError("v4 candidate, case, or model set is incomplete")
    metrics_payload = {
        "kind": "e1_v2_v4_candidate_metrics",
        "status": "COMPLETE",
        "partial": False,
        "identity": run_identity,
        "candidates": rows,
    }
    case_payload = {
        "kind": "e1_v2_v4_per_case_evidence",
        "status": "COMPLETE",
        "partial": False,
        "identity": run_identity,
        "schema_sha256": canonical_hash(CASE_EVIDENCE_SCHEMA),
        "records": case_rows,
    }
    atomic_json(METRICS_PATH, metrics_payload)
    atomic_json(CASE_EVIDENCE_PATH, case_payload)
    per_family_counts = {family: EXPECTED_COUNTS[family] for family in FAMILIES}
    case_counts = {family: EXPECTED_COUNTS[family] * 50 for family in FAMILIES}
    metrics_identity = _artifact_identity(METRICS_PATH, "candidate_metrics", 704, per_family_counts)
    case_identity = _artifact_identity(CASE_EVIDENCE_PATH, "per_case", 35_200, case_counts)
    lock = build_lock_payload(
        freeze_commit=freeze_commit,
        protocol_sha256=protocol_sha256,
        protocol=protocol,
        rows=rows,
        model_hashes=model_hashes,
        train_input=_mapping(dry["train_input"], "train input"),
        calibration_input=_mapping(dry["calibration_input"], "calibration input"),
        metrics_identity=metrics_identity,
        case_identity=case_identity,
        cuda=cuda,
        lightgbm=lightgbm_identity,
    )
    write_candidate_lock(LOCK_PATH, lock, protocol)
    atomic_json(
        RUN_PATH,
        {
            "kind": "e1_v2_v4_candidate_run",
            "status": "COMPLETE",
            "partial": False,
            "identity": run_identity,
            "candidate_lock_sha256": sha(LOCK_PATH),
            "completed_at": now(),
        },
    )
    return lock


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="E1-v2 v4 family-lock amendment")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify-amended-protocol")
    for name in ("dry-run", "execute", "verify-lock"):
        command = commands.add_parser(name)
        command.add_argument("--frozen-commit", required=True)
        command.add_argument("--protocol-sha256", required=True)
    return parser


def main(arguments: Sequence[str] | None = None) -> int:
    options = _parser().parse_args(arguments)
    if options.command == "verify-amended-protocol":
        result: object = {
            "status": "FROZEN",
            "protocol": load_protocol()["protocol_identifier"],
            "sha256": sha(PROTOCOL_PATH),
        }
    elif options.command == "dry-run":
        result = dry_run(options.frozen_commit, options.protocol_sha256)
    elif options.command == "execute":
        result = execute_candidate_program(options.frozen_commit, options.protocol_sha256)
    else:
        protocol = authorize(options.frozen_commit, options.protocol_sha256)
        result = _mapping(load_json(LOCK_PATH), "v4 lock")
        validate_lock_payload(result, protocol, options.frozen_commit)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
