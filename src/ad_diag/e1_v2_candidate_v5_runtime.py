from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from ad_diag import e1_v2_candidate_v3 as v3
from ad_diag import e1_v2_candidate_v4 as v4
from ad_diag import e1_v2_candidate_v5 as v5
from ad_diag.e1_v2 import canonical_hash
from ad_diag.util import ROOT, atomic_json, load_json, now, sha


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be an object")
    return value


def _integer(value: object, label: str) -> int:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not float(value).is_integer()
    ):
        raise TypeError(f"{label} must be integral")
    return int(value)


def _number(value: object, label: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{label} must be numeric")
    return float(value)


def _artifact(path: Path, kind: str, count: int, schema: Mapping[str, object]) -> dict[str, object]:
    return {
        "kind": kind,
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "sha256": sha(path),
        "schema_sha256": canonical_hash(schema),
        "total_count": count,
    }


def _production_deserialize(path: Path) -> object:
    import lightgbm as lgb

    from ad_diag.digital_twin import _booster_has_cuda_device_zero

    booster = lgb.Booster(model_file=str(path))
    _booster_has_cuda_device_zero(booster)
    return booster


def _load_v5_bundle(
    configuration: Mapping[str, object],
) -> tuple[dict[str, v3.Predictor], list[dict[str, object]]]:
    import lightgbm as lgb

    from ad_diag.digital_twin import _booster_has_cuda_device_zero

    config_id = str(configuration["identity"])
    root = v5.MODEL_ROOT / config_id
    manifest = _mapping(load_json(root / "manifest.json"), "v5 model manifest")
    if (
        manifest.get("kind") != "e1_v2_v5_model_bundle"
        or manifest.get("status") != "COMPLETE"
        or manifest.get("partial") is not False
        or manifest.get("configuration") != configuration
    ):
        raise RuntimeError("v5 model bundle identity mismatch")
    model_rows = list(v5._sequence(manifest["models"], "v5 model provenance"))
    if len(model_rows) != 3:
        raise RuntimeError("v5 model bundle must contain three quantiles")
    boosters: dict[str, v3.Predictor] = {}
    provenance: list[dict[str, object]] = []
    for item in model_rows:
        row = dict(_mapping(item, "v5 model provenance row"))
        quantile = str(row["quantile"])
        path = ROOT / str(row["v5_path"])
        if quantile not in v5.QUANTILES or not path.is_file() or sha(path) != row["v5_sha256"]:
            raise RuntimeError("v5 model artifact hash mismatch")
        booster = lgb.Booster(model_file=str(path))
        _booster_has_cuda_device_zero(booster)
        boosters[quantile] = booster
        provenance.append(row)
    if set(boosters) != set(v5.QUANTILES):
        raise RuntimeError("v5 quantile model matrix is incomplete")
    return boosters, provenance


def _train_v5_bundle(
    configuration: Mapping[str, object], dataset: object
) -> tuple[dict[str, v3.Predictor], list[dict[str, object]]]:
    import lightgbm as lgb

    from ad_diag.digital_twin import _booster_has_cuda_device_zero

    config_id = str(configuration["identity"])
    root = v5.MODEL_ROOT / config_id
    if root.exists():
        raise RuntimeError("partial or conflicting v5 model bundle")
    root.mkdir(parents=True)
    atomic_json(
        root / "manifest.json",
        {
            "kind": "e1_v2_v5_model_bundle",
            "status": "RUNNING",
            "partial": True,
            "configuration": dict(configuration),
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
        "learning_rate": _number(configuration["learning_rate"], "learning rate"),
        "seed": _integer(configuration["seed"], "seed"),
        "feature_fraction_seed": _integer(configuration["seed"], "seed"),
        "bagging_seed": _integer(configuration["seed"], "seed"),
        "verbosity": -1,
    }
    boosters: dict[str, v3.Predictor] = {}
    provenance: list[dict[str, object]] = []
    for quantile in v5.QUANTILES:
        value = float(quantile)
        booster = lgb.train(
            {**params, "alpha": value},
            dataset,
            num_boost_round=_integer(configuration["boosting_rounds"], "rounds"),
        )
        _booster_has_cuda_device_zero(booster)
        path = root / f"q{quantile.replace('.', '_')}.txt"
        digest = v3.historical._atomic_model(booster, path)
        boosters[quantile] = booster
        provenance.append(
            {
                "model_configuration_id": config_id,
                "quantile": quantile,
                "source_v4_path": None,
                "source_v4_sha256": None,
                "source_v4_bundle_identity": None,
                "source_v4_run_identity": None,
                "v5_path": str(path.relative_to(ROOT)).replace("\\", "/"),
                "v5_sha256": digest,
                "reuse_status": "fitted_v5_exact_frozen_configuration",
            }
        )
    atomic_json(
        root / "manifest.json",
        {
            "kind": "e1_v2_v5_model_bundle",
            "status": "COMPLETE",
            "partial": False,
            "configuration": dict(configuration),
            "models": provenance,
        },
    )
    return boosters, provenance


def _bundle(
    configuration: Mapping[str, object], dataset: object
) -> tuple[dict[str, v3.Predictor], list[dict[str, object]]]:
    target = v5.MODEL_ROOT / str(configuration["identity"])
    if target.exists():
        return _load_v5_bundle(configuration)
    source = v5.V4_MODEL_ROOT / str(configuration["identity"])
    if source.exists():
        v5.import_v4_bundle(configuration, deserialize=_production_deserialize)
        return _load_v5_bundle(configuration)
    return _train_v5_bundle(configuration, dataset)


def _adjusted_cases(
    cases: Sequence[v3.CalibrationCase],
    boosters: Mapping[str, v3.Predictor],
    config_id: str,
) -> tuple[list[v3.CalibrationCase], list[dict[str, object]], list[dict[str, object]]]:
    import numpy as np

    adjusted_cases: list[v3.CalibrationCase] = []
    evidence: list[dict[str, object]] = []
    case_diagnostics: list[dict[str, object]] = []
    for case in cases:
        if case.features is None:
            raise RuntimeError("missing calibration feature cache")
        values = v5.rearrange_quantiles(
            list(np.asarray(boosters["0.1"].predict(case.features), float)),
            list(np.asarray(boosters["0.5"].predict(case.features), float)),
            list(np.asarray(boosters["0.9"].predict(case.features), float)),
        )
        record = v5.prediction_evidence_record(config_id, case.campaign_id, values)
        evidence.append(record)
        case_diagnostics.append(
            {
                "model_configuration_id": config_id,
                "campaign_id": case.campaign_id,
                **v5.crossing_diagnostics(values),
            }
        )
        adjusted_cases.append(
            v3.CalibrationCase(
                case.campaign_id,
                case.actual,
                case.seasonal,
                case.onset,
                case.severity,
                case.archetype,
                np.asarray(values.adjusted_q10),
                np.asarray(values.adjusted_q50),
                np.asarray(values.adjusted_q90),
                case.features,
            )
        )
    return adjusted_cases, evidence, case_diagnostics


def _aggregate_configuration_diagnostics(
    config_id: str, records: Sequence[Mapping[str, object]]
) -> dict[str, object]:
    raw_q10: list[object] = []
    raw_q50: list[object] = []
    raw_q90: list[object] = []
    for record in records:
        raw_q10.extend(v5._sequence(record["raw_q10"], "raw q10"))
        raw_q50.extend(v5._sequence(record["raw_q50"], "raw q50"))
        raw_q90.extend(v5._sequence(record["raw_q90"], "raw q90"))
    return {
        "model_configuration_id": config_id,
        **v5.crossing_diagnostics(v5.rearrange_quantiles(raw_q10, raw_q50, raw_q90)),
    }


def execute_frozen_v5(freeze_commit: str, protocol_sha256: str) -> Mapping[str, object]:
    import lightgbm as lgb
    import torch

    protocol = v5.authorize(freeze_commit, protocol_sha256)
    if v5.LOCK_PATH.exists():
        return v5.verify_lock(freeze_commit, protocol_sha256)
    dry = v5.dry_run(freeze_commit, protocol_sha256)
    run_identity = canonical_hash(
        {
            "freeze_commit": freeze_commit,
            "protocol_sha256": protocol_sha256,
            "runner_source_sha256": sha(Path(v5.__file__)),
            "runtime_source_sha256": sha(Path(__file__)),
            "train_input": dry["train_input"],
            "calibration_input": dry["calibration_input"],
        }
    )
    existing = load_json(v5.RUN_PATH)
    if existing is None:
        atomic_json(
            v5.RUN_PATH,
            {
                "kind": "e1_v2_v5_candidate_run",
                "status": "RUNNING",
                "partial": True,
                "identity": run_identity,
                "started_at": now(),
            },
        )
    else:
        run = _mapping(existing, "v5 run")
        if run.get("identity") != run_identity or run.get("status") != "RUNNING":
            raise RuntimeError("conflicting v5 run identity")
        if any(
            path.exists()
            for path in (
                v5.METRICS_PATH,
                v5.CASE_EVIDENCE_PATH,
                v5.PREDICTION_EVIDENCE_PATH,
                v5.CROSSING_DIAGNOSTICS_PATH,
            )
        ):
            raise RuntimeError("partial final v5 evidence requires safe review")

    cuda, lightgbm_identity = v3.historical._cuda_identity()
    if torch.cuda.nccl.version() != (2, 26, 2):
        raise RuntimeError("NCCL identity mismatch")
    cuda = {**cuda, "nccl": "2.26.2"}
    program = v5.frozen_program(protocol)
    seeds = [_integer(value, "seed") for value in v5._sequence(program["model_seeds"], "seeds")]
    train = v3.historical.load_partition("train")
    calibration = v3.historical.load_partition("calibration")
    x_train, y_train = v3.historical.training_matrix("train", train, seeds[0])
    cases = v3._base_cases(calibration)
    specs = v3.enumerate_candidate_specs({"corrected_candidate_program": program})
    rows: list[dict[str, object]] = []
    case_rows: list[dict[str, object]] = []

    def record(
        spec: v3.CandidateSpec,
        measured: Mapping[str, object],
        configuration: Mapping[str, object] | None,
    ) -> None:
        values = dict(measured)
        records = values.pop("case_records")
        if not isinstance(records, list) or len(records) != 50:
            raise RuntimeError("v5 candidate lacks 50 per-case records")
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
            case_rows.append(evidence)

    for spec in specs:
        if spec.model_config_id is None:
            record(spec, v3.evaluate_candidate(spec, cases), None)

    dataset = lgb.Dataset(x_train, label=y_train, params={"max_bin": 63})
    model_provenance: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    per_case_diagnostics: list[dict[str, object]] = []
    configuration_diagnostics: list[dict[str, object]] = []
    for configuration in v3.model_configurations({"corrected_candidate_program": program}):
        config_id = str(configuration["identity"])
        boosters, provenance = _bundle(configuration, dataset)
        model_provenance.extend(provenance)
        predicted_cases, evidence, diagnostics = _adjusted_cases(cases, boosters, config_id)
        prediction_rows.extend(evidence)
        per_case_diagnostics.extend(diagnostics)
        configuration_diagnostics.append(_aggregate_configuration_diagnostics(config_id, evidence))
        for spec in specs:
            if spec.model_config_id == config_id:
                record(spec, v5.evaluate_adjusted_candidate(spec, predicted_cases), configuration)

    rows.sort(key=lambda row: str(row["identity"]))
    case_rows.sort(key=lambda row: (str(row["candidate_identity"]), str(row["campaign_id"])))
    prediction_rows.sort(
        key=lambda row: (str(row["model_configuration_id"]), str(row["campaign_id"]))
    )
    if (
        len(rows) != 704
        or len(case_rows) != 35_200
        or len(prediction_rows) != 600
        or len(model_provenance) != 36
    ):
        raise RuntimeError("v5 evidence matrix is incomplete")
    metrics_payload = {
        "kind": "e1_v2_v5_candidate_metrics",
        "status": "COMPLETE",
        "partial": False,
        "identity": run_identity,
        "candidates": rows,
    }
    cases_payload = {
        "kind": "e1_v2_v5_candidate_case_evidence",
        "status": "COMPLETE",
        "partial": False,
        "identity": run_identity,
        "schema_sha256": canonical_hash(v4.CASE_EVIDENCE_SCHEMA),
        "records": case_rows,
    }
    predictions_payload = {
        "kind": "e1_v2_v5_quantile_prediction_evidence",
        "status": "COMPLETE",
        "partial": False,
        "identity": run_identity,
        "schema_sha256": canonical_hash(v5.PREDICTION_EVIDENCE_SCHEMA),
        "records": prediction_rows,
    }
    diagnostics_payload = {
        "kind": "e1_v2_v5_quantile_crossing_diagnostics",
        "status": "COMPLETE",
        "partial": False,
        "identity": run_identity,
        "policy_sha256": canonical_hash(v5.QUANTILE_CROSSING_POLICY),
        "configuration_records": configuration_diagnostics,
        "case_records": per_case_diagnostics,
        "selection_use": False,
    }
    atomic_json(v5.METRICS_PATH, metrics_payload)
    atomic_json(v5.CASE_EVIDENCE_PATH, cases_payload)
    atomic_json(v5.PREDICTION_EVIDENCE_PATH, predictions_payload)
    atomic_json(v5.CROSSING_DIAGNOSTICS_PATH, diagnostics_payload)
    model_hashes = {str(row["v5_path"]): str(row["v5_sha256"]) for row in model_provenance}
    base = v4.build_lock_payload(
        freeze_commit=freeze_commit,
        protocol_sha256=protocol_sha256,
        protocol={
            **protocol,
            "corrected_candidate_program": program,
            "acceptance_gates": protocol["acceptance_gates"],
            "selection_rules": protocol["selection_rules"],
            "parent_v3": _mapping(
                _mapping(load_json(v5.PARENT_PROTOCOL_PATH), "v4")["parent_v3"], "parent v3"
            ),
        },
        rows=rows,
        model_hashes=model_hashes,
        train_input=_mapping(dry["train_input"], "train input"),
        calibration_input=_mapping(dry["calibration_input"], "calibration input"),
        metrics_identity=_artifact(v5.METRICS_PATH, "candidate_metrics", 704, {}),
        case_identity=_artifact(v5.CASE_EVIDENCE_PATH, "per_case", 35_200, v4.CASE_EVIDENCE_SCHEMA),
        cuda=cuda,
        lightgbm=lightgbm_identity,
    )
    identities = _mapping(
        _mapping(protocol["candidate_program"], "program")["identities"], "identities"
    )
    lock = {
        **base,
        "kind": "e1_v2_v5_candidate_lock",
        "schema_version": "e1-v2-candidate-lock-v5",
        "parent_v4": dict(_mapping(protocol["parent_v4"], "parent v4")),
        "protocol_identifier": v5.PROTOCOL_IDENTIFIER,
        "runner_source_sha256": sha(Path(v5.__file__)),
        "runtime_source_sha256": sha(Path(__file__)),
        "candidate_lock_schema_sha256": sha(v5.SCHEMA_PATH),
        "model_training_search_space_sha256": identities["model_training_search_space_sha256"],
        "detector_evaluation_program_sha256": identities["detector_evaluation_program_sha256"],
        "candidate_program_sha256": identities["complete_candidate_program_sha256"],
        "quantile_crossing_policy": {
            "identity_sha256": identities["quantile_crossing_policy_sha256"],
            "contract": v5.QUANTILE_CROSSING_POLICY,
            "applied_before_D2_D3_D4": True,
            "finite_values_validated": True,
            "monotonicity_postcondition_passed": True,
        },
        "model_provenance": model_provenance,
        "quantile_prediction_evidence_artifact": _artifact(
            v5.PREDICTION_EVIDENCE_PATH,
            "quantile_prediction_evidence",
            600,
            v5.PREDICTION_EVIDENCE_SCHEMA,
        ),
        "crossing_diagnostics_artifact": _artifact(
            v5.CROSSING_DIAGNOSTICS_PATH,
            "crossing_diagnostics",
            612,
            {"configuration_records": 12, "case_records": 600},
        ),
    }
    v5.write_candidate_lock(v5.LOCK_PATH, lock)
    verified = v5.verify_lock(freeze_commit, protocol_sha256)
    atomic_json(
        v5.RUN_PATH,
        {
            "kind": "e1_v2_v5_candidate_run",
            "status": "COMPLETE",
            "partial": False,
            "identity": run_identity,
            "completed_at": now(),
            "lock_sha256": sha(v5.LOCK_PATH),
        },
    )
    return verified
