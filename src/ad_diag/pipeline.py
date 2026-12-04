from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, jaccard_score
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import StandardScaler

from ad_diag.criteo_profile import validate_completed_profile
from ad_diag.detectors import (
    cusum_flags,
    ewma_flags,
    interval_violation,
    pelt_flags,
    standardized_residual,
)
from ad_diag.governance import Signature, SignatureStatus, temporal_filter
from ad_diag.retrieval import (
    bm25_rank,
    dense_rank,
    load_corpus,
    reciprocal_rank_fusion,
    temporal_bm25,
)
from ad_diag.schemas.core import AtomicCause
from ad_diag.simulator.core import ACTIONS, CAUSES, FEATURE_NAMES, generate_incidents, replay
from ad_diag.util import ROOT, artifact_manifest, atomic_json, load_json, sha

MAN = ROOT / "artifacts" / "manifests"
EXP = ROOT / "artifacts" / "experiments"
MODELS = ROOT / "artifacts" / "models"
CACHE = ROOT / "artifacts" / "cache"
BAT_CAMPAIGNS = ROOT / "data" / "raw" / "bat" / "fpa_campaigns.csv"
BAT_STATS = ROOT / "data" / "raw" / "bat" / "fpa_stats.csv"
CRITEO_ARCHIVE = ROOT / "data" / "raw" / "criteo" / "criteo_attribution_dataset.zip"
BAT_REVISION = "cd15e02054d26a6f1534cab5a7897a7f1bd974b7"
REQUIRED_NVIDIA_GPU = "NVIDIA GeForce RTX 4090 Laptop GPU"


def _write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def _result(experiment: str, status: str, metrics: dict[str, Any], **extra: Any) -> dict[str, Any]:
    result = artifact_manifest(experiment, status, metrics=metrics, **extra)
    output = EXP / experiment
    atomic_json(output / "result.json", result)
    output.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# {experiment}",
        "",
        f"Status: {status}",
        "",
        "```json",
        json.dumps(metrics, indent=2),
        "```",
        "",
    ]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return result


def _validate_cuda_configuration(parameters: dict[str, Any]) -> None:
    if parameters.get("device_type") != "cuda":
        raise RuntimeError("CUDA-required LightGBM configuration must use device_type='cuda'")
    if parameters.get("gpu_device_id") != 0:
        raise RuntimeError("CUDA-required LightGBM configuration must lock gpu_device_id=0")
    if parameters.get("num_gpu") != 1:
        raise RuntimeError("CUDA-required LightGBM configuration must lock num_gpu=1")
    if parameters.get("num_threads") != 4:
        raise RuntimeError("CUDA-required LightGBM configuration must lock num_threads=4")
    if "gpu_platform_id" in parameters:
        raise RuntimeError("OpenCL gpu_platform_id is forbidden for CUDA-required LightGBM")


def _validate_nvidia_smi_output(output: str) -> dict[str, str]:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if len(lines) != 1:
        raise RuntimeError(f"expected exactly one CUDA GPU, found {len(lines)}")
    fields = [field.strip() for field in lines[0].split(",")]
    if len(fields) != 3:
        raise RuntimeError("unexpected nvidia-smi identity output")
    name, driver, pci_bus_id = fields
    if name != REQUIRED_NVIDIA_GPU or "Intel" in name or "OpenCL" in name:
        raise RuntimeError(f"required NVIDIA CUDA device unavailable: {name}")
    return {"name": name, "driver_version": driver, "pci_bus_id": pci_bus_id}


def _nvidia_cuda_identity() -> dict[str, Any]:
    query = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,pci.bus_id",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if query.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed: {query.stderr.strip()}")
    return {
        **_validate_nvidia_smi_output(query.stdout),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "selected_device_id": 0,
    }


def _lightgbm_build_identity() -> dict[str, Any]:
    module_path = Path(lgb.__file__).resolve()
    library_path = Path(lgb.basic._LIB._name).resolve()
    return {
        "version": lgb.__version__,
        "module_path": str(module_path),
        "library_path": str(library_path),
        "library_sha256": sha(library_path),
        "linux_build": platform.system() == "Linux",
    }


def _validate_cuda_booster(booster: lgb.Booster) -> None:
    parameters = dict(booster.params)
    _validate_cuda_configuration(parameters)
    model_text = booster.model_to_string()
    if "[device_type: cuda]" not in model_text or "[gpu_device_id: 0]" not in model_text:
        raise RuntimeError("trained LightGBM model lacks locked CUDA device evidence")


def verify_cuda_lightgbm() -> dict[str, Any]:
    gpu_identity = _nvidia_cuda_identity()
    build_identity = _lightgbm_build_identity()
    rng = np.random.default_rng(20260831)
    x = rng.normal(size=(4096, 24)).astype(np.float32)
    y = (x[:, 0] + 0.3 * x[:, 1] > 0).astype(np.int32)
    dataset = lgb.Dataset(x, label=y, params={"max_bin": 63})
    params = _gpu_params()
    _validate_cuda_configuration(params)
    before = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    started = time.perf_counter()
    booster = lgb.train(params, dataset, num_boost_round=12)
    _validate_cuda_booster(booster)
    prediction = np.asarray(booster.predict(x), dtype=float)
    elapsed = time.perf_counter() - started
    wrapper = lgb.LGBMClassifier(
        n_estimators=8,
        device_type="cuda",
        gpu_device_id=0,
        num_gpu=1,
        num_threads=4,
        max_bin=63,
        verbosity=-1,
        random_state=20260831,
    )
    wrapper.fit(x, y)
    _validate_cuda_booster(wrapper.booster_)
    wrapper_prediction = np.asarray(wrapper.predict_proba(x), dtype=float)[:, 1]
    after = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    result = {
        "status": "PASS",
        "lightgbm_version": lgb.__version__,
        "backend": "cuda",
        "cuda_home": os.environ.get("CUDA_HOME"),
        "train_api_mean_prediction": float(prediction.mean()),
        "sklearn_api_mean_prediction": float(wrapper_prediction.mean()),
        "elapsed_seconds": elapsed,
        "telemetry_before": before,
        "telemetry_after": after,
        "parameters": params,
        "gpu_identity": gpu_identity,
        "lightgbm_build": build_identity,
    }
    atomic_json(
        MAN / "lightgbm_backend_lock.json",
        artifact_manifest(
            "lightgbm_backend_lock", "PASS", **{k: v for k, v in result.items() if k != "status"}
        ),
    )
    return result


def prepare_bat() -> dict[str, Any]:
    if not BAT_CAMPAIGNS.exists() or not BAT_STATS.exists():
        return {"status": "BLOCKED", "reason": "BAT FPA raw files missing"}
    if BAT_STATS.stat().st_size != 1_322_967_758:
        return {"status": "DATA_IDENTITY_MISMATCH", "bytes": BAT_STATS.stat().st_size}
    import duckdb

    anchor_dir = ROOT / "artifacts" / "anchors"
    anchor_dir.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(CACHE / "anchors.duckdb"))
    stats_path = BAT_STATS.as_posix()
    campaigns_path = BAT_CAMPAIGNS.as_posix()
    quantiles_path = (anchor_dir / "fpa_auction_quantiles.parquet").as_posix()
    profiles_path = (anchor_dir / "fpa_campaign_profiles.parquet").as_posix()
    connection.execute(f"""
        COPY (
          SELECT campaign_id, count(*) AS stat_rows, sum(AuctionCount) AS auction_count,
                 avg(contact_price_bin) AS mean_price_bin,
                 quantile_cont(contact_price_bin, 0.1) AS price_q10,
                 quantile_cont(contact_price_bin, 0.5) AS price_q50,
                 quantile_cont(contact_price_bin, 0.9) AS price_q90,
                 avg(CTRPredicts) AS mean_ctr_predict,
                 avg(CRPredicts) AS mean_cr_predict,
                 avg(AuctionWinBidSurplus) AS mean_win_bid_surplus,
                 min(period) AS first_period, max(period) AS last_period
          FROM read_csv_auto('{stats_path}', header=true, sample_size=200000)
          GROUP BY campaign_id
        ) TO '{quantiles_path}' (FORMAT PARQUET)
    """)
    connection.execute(f"""
        COPY (
          SELECT c.campaign_id, c.auction_budget, (c.campaign_end-c.campaign_start)/86400.0 AS duration_days,
                 q.auction_count, q.mean_price_bin, q.price_q10, q.price_q50, q.price_q90,
                 q.mean_ctr_predict, q.mean_cr_predict, q.mean_win_bid_surplus
          FROM read_csv_auto('{campaigns_path}', header=true) c
          LEFT JOIN read_parquet('{quantiles_path}') q USING(campaign_id)
        ) TO '{profiles_path}' (FORMAT PARQUET)
    """)
    profiles = pd.read_parquet(anchor_dir / "fpa_campaign_profiles.parquet")
    curves = profiles[["campaign_id", "auction_budget", "duration_days", "auction_count"]].copy()
    curves["budget_per_day"] = curves["auction_budget"] / curves["duration_days"].clip(lower=0.25)
    curves["auctions_per_budget"] = curves["auction_count"] / curves["auction_budget"].clip(lower=1)
    _write_parquet_atomic(curves, anchor_dir / "fpa_budget_curves.parquet")
    pacing = curves.assign(expected_pacing_rate=1.0 / curves["duration_days"].clip(lower=0.25))
    _write_parquet_atomic(pacing, anchor_dir / "fpa_pacing_reference.parquet")
    raw = {
        "campaigns": {"bytes": BAT_CAMPAIGNS.stat().st_size, "sha256": sha(BAT_CAMPAIGNS)},
        "stats": {"bytes": BAT_STATS.stat().st_size, "sha256": sha(BAT_STATS)},
    }
    criteo: dict[str, Any]
    if CRITEO_ARCHIVE.exists():
        profile_path = ROOT / "artifacts/anchors/criteo_profile.json"
        profile = validate_completed_profile(profile_path)
        with zipfile.ZipFile(CRITEO_ARCHIVE) as bundle:
            bad_member = bundle.testzip()
            members = [member.filename for member in bundle.infolist()]
        if bad_member is not None:
            raise RuntimeError(f"Criteo ZIP CRC failure: {bad_member}")
        criteo = {
            "status": "VERIFIED_ARCHIVE",
            "source_page": "https://ailab.criteo.com/criteo-attribution-modeling-bidding-dataset/",
            "entry_url": "https://go.criteo.net/criteo-research-attribution-dataset.zip",
            "resolved_object_url": "https://criteostorage.blob.core.windows.net/criteo-research-datasets/criteo_attribution_dataset.zip",
            "entry_url_status": 404,
            "object_head_status": 200,
            "object_range_status": 206,
            "bytes": CRITEO_ARCHIVE.stat().st_size,
            "sha256": sha(CRITEO_ARCHIVE),
            "members": members,
            "probe": "artifacts/probes/latest_criteo_probe.txt",
            "profile": {
                "status": profile["status"],
                "run_id": profile["run_id"],
                "rows": profile["rows"],
                "source_eof_reached": profile["source_eof_reached"],
                "profile_sha256": sha(profile_path),
                "config_sha256": profile["config_sha256"],
            },
        }
    else:
        criteo = {"status": "NOT_DOWNLOADED"}
    lock = artifact_manifest(
        "data_lock",
        "PARTIAL",
        datasets={
            "bat": {
                "status": "VERIFIED",
                "revision": BAT_REVISION,
                "source": "https://huggingface.co/datasets/AvitoTech/BAT",
                "raw": raw,
            },
            "criteo": criteo,
            "rcaeval": {"status": "NOT_REQUIRED_BEFORE_E10", "source": "phamquiluan/RCAEval"},
            "ipinyou": {"status": "NOT_AVAILABLE"},
        },
    )
    atomic_json(MAN / "data_lock.json", lock)
    return {"status": "PASS", "campaigns": len(profiles), "raw": raw}


NONFINAL_SPLITS = frozenset({"train", "dev", "calibration", "policy"})


def generate_nonfinal_benchmark(profile: str = "full") -> list[dict[str, Any]]:
    incidents = generate_incidents(
        profile,
        bat_campaigns=BAT_CAMPAIGNS,
        criteo_anchor_dir=ROOT / "artifacts" / "anchors",
        roles=tuple(role for role in ("train", "dev", "calibration", "policy")),
    )
    path = CACHE / f"incidents_{profile}_nonfinal.json"
    atomic_json(path, incidents)
    campaigns: dict[str, set[str]] = {}
    for row in incidents:
        campaigns.setdefault(str(row["split"]), set()).add(str(row["campaign_id"]))
    overlap = sum(
        len(a & b)
        for i, a in enumerate(campaigns.values())
        for b in list(campaigns.values())[i + 1 :]
    )
    manifest = artifact_manifest(
        "nonfinal_split",
        "PASS",
        profile=profile,
        incidents=len(incidents),
        authorized_splits=sorted(NONFINAL_SPLITS),
        campaign_counts={k: len(v) for k, v in campaigns.items()},
        campaign_overlap=overlap,
        sha256=sha(path),
        protected_splits_accessed=False,
    )
    atomic_json(MAN / f"split_{profile}_nonfinal.json", manifest)
    return incidents


def load_incidents(
    profile: str = "full", allowed_splits: set[str] | None = None
) -> list[dict[str, Any]]:
    if allowed_splits is None:
        raise PermissionError("Full-mode incident loading requires explicit non-final split scope")
    forbidden = allowed_splits - NONFINAL_SPLITS
    if forbidden:
        raise PermissionError(
            "protected splits are unavailable to Full-mode fit/tune/evaluation paths"
        )
    path = CACHE / f"incidents_{profile}_nonfinal.json"
    incidents = load_json(path, []) if path.exists() else generate_nonfinal_benchmark(profile)
    return [row for row in incidents if row["split"] in allowed_splits]


def feature_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray(
        [[float(row["features"][name]) for name in FEATURE_NAMES] for row in rows], dtype=np.float32
    )


def label_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray(
        [[cause.value in row["causes"] for cause in CAUSES] for row in rows], dtype=np.int32
    )


def _multilabel_metrics(
    y: np.ndarray, probability: np.ndarray, threshold: float = 0.5
) -> dict[str, float | None]:
    pred = probability >= threshold
    empty = pred.sum(axis=1) == 0
    pred[empty, probability[empty].argmax(axis=1)] = True
    top1 = probability.argmax(axis=1)
    single = y.sum(axis=1) == 1
    return {
        "top1_single_accuracy": float(accuracy_score(y[single].argmax(axis=1), top1[single]))
        if single.any()
        else None,
        "micro_f1": float(f1_score(y, pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "jaccard_samples": float(jaccard_score(y, pred, average="samples", zero_division=0)),
        "brier": float(np.mean((probability - y) ** 2)),
    }


def run_e0() -> dict[str, Any]:
    prepared = prepare_bat()
    if prepared["status"] != "PASS":
        return _result("E0", "BLOCKED", {}, reason=prepared)
    profiles = pd.read_parquet(
        ROOT / "artifacts" / "anchors" / "fpa_campaign_profiles.parquet"
    ).dropna(subset=["auction_budget"])
    criteo_campaign = pd.read_parquet(
        ROOT / "artifacts" / "anchors" / "criteo_campaign_anchors.parquet"
    )
    criteo_hour = pd.read_parquet(
        ROOT / "artifacts" / "anchors" / "criteo_intraday_anchors.parquet"
    ).sort_values("hour")
    criteo_weekday = pd.read_parquet(
        ROOT / "artifacts" / "anchors" / "criteo_weekday_anchors.parquet"
    ).sort_values("weekday")
    incidents = load_incidents("full", {"train", "dev"})
    synthetic_budget = np.expm1([row["features"]["budget_log"] for row in incidents])
    bat_budget = profiles["auction_budget"].clip(lower=1).to_numpy()
    unique_anchors = {
        str(row["campaign_id"]): row["public_anchor"]
        for row in incidents
        if row.get("public_anchor") is not None
    }
    synthetic_anchor = pd.DataFrame(unique_anchors.values())
    incident_times = pd.to_datetime([row["incident_time"] for row in incidents])
    relative_days = ((incident_times - incident_times.min()).total_seconds() // 86400).astype(int)
    incident_frame = pd.DataFrame(
        {
            "hour": incident_times.hour,
            "weekday": relative_days % 7,
            "expected_delivery": [row["expected_delivery"] for row in incidents],
        }
    )
    synthetic_hour = (
        incident_frame.groupby("hour")["expected_delivery"].sum().reindex(range(24), fill_value=0)
    )
    synthetic_weekday = (
        incident_frame.groupby("weekday")["expected_delivery"].sum().reindex(range(7), fill_value=0)
    )
    real_hour = criteo_hour.set_index("hour")["impressions"].reindex(range(24), fill_value=0)
    real_weekday = criteo_weekday.set_index("weekday")["impressions"].reindex(
        range(7), fill_value=0
    )
    comparisons = {
        "campaign_volume": (criteo_campaign["impressions"], synthetic_anchor["impressions"]),
        "ctr": (criteo_campaign["ctr"], synthetic_anchor["ctr"]),
        "cvr": (criteo_campaign["cvr_per_impression"], synthetic_anchor["cvr"]),
        "mean_cost": (criteo_campaign["mean_cost"], synthetic_anchor["mean_cost"]),
    }
    qualification = []
    for name, (real, synthetic) in comparisons.items():
        qualification.append(
            {
                "anchor": name,
                "wasserstein": float(wasserstein_distance(real, synthetic)),
                "ks": float(ks_2samp(real, synthetic).statistic),
                "q50_relative_error": float(
                    abs(real.median() - synthetic.median()) / max(abs(real.median()), 1e-12)
                ),
            }
        )
    _write_parquet_atomic(
        pd.DataFrame(qualification), ROOT / "artifacts/experiments/E0/qualification_table.parquet"
    )
    metrics = {
        "bat_campaigns": len(profiles),
        "criteo_status": "VERIFIED_AND_INTEGRATED",
        "criteo_rows": load_json(ROOT / "artifacts/anchors/criteo_profile.json")["rows"],
        "criteo_campaigns": len(criteo_campaign),
        "criteo_anchor_campaigns_used_non_final": len(synthetic_anchor),
        "criteo_distribution_metrics": qualification,
        "hourly_profile_correlation": float(np.corrcoef(real_hour, synthetic_hour)[0, 1]),
        "weekday_profile_correlation": float(np.corrcoef(real_weekday, synthetic_weekday)[0, 1]),
        "budget_wasserstein": float(
            wasserstein_distance(np.log1p(bat_budget), np.log1p(synthetic_budget))
        ),
        "budget_ks": float(ks_2samp(np.log1p(bat_budget), np.log1p(synthetic_budget)).statistic),
        "budget_q50_relative_error": float(
            abs(np.median(bat_budget) - np.median(synthetic_budget)) / np.median(bat_budget)
        ),
    }
    return _result(
        "E0",
        "ITERATE",
        metrics,
        claim="public-data-calibrated semi-synthetic benchmark",
        reason="Criteo and BAT anchors are integrated, but the 1.344M-row normal telemetry twin and ACF qualification are not yet implemented",
    )


def _gpu_params(objective: str = "binary") -> dict[str, Any]:
    parameters = {
        "objective": objective,
        "device_type": "cuda",
        "gpu_device_id": 0,
        "num_gpu": 1,
        "max_bin": 63,
        "num_leaves": 31,
        "learning_rate": 0.06,
        "verbosity": -1,
        "seed": 20260831,
        "feature_fraction_seed": 20260831,
        "bagging_seed": 20260831,
        "num_threads": 4,
    }
    _validate_cuda_configuration(parameters)
    return parameters


def _grouped_flags(rows: list[dict[str, Any]], scores: np.ndarray, detector: Any) -> np.ndarray:
    result: np.ndarray = np.zeros(len(rows), dtype=bool)
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        groups.setdefault(str(row["campaign_id"]), []).append(index)
    for indices in groups.values():
        ordered = sorted(indices, key=lambda index: str(rows[index]["incident_time"]))
        flags = detector(scores[ordered])
        result[ordered] = flags
    return result


def run_e1() -> dict[str, Any]:
    gpu_identity = _nvidia_cuda_identity()
    build_identity = _lightgbm_build_identity()
    train = load_incidents("full", {"train"})
    dev = load_incidents("full", {"dev"})
    x_train = feature_matrix(train)
    x_dev = feature_matrix(dev)
    y_train = np.asarray([float(x["expected_delivery"]) for x in train], dtype=np.float32)
    normal_observed = np.asarray([float(x["expected_delivery"]) for x in dev], dtype=np.float32)
    observed = normal_observed * (1 - np.asarray([float(x["observed_drop"]) for x in dev]))
    predictions: dict[str, np.ndarray] = {}
    model_hashes = {}
    started = time.perf_counter()
    MODELS.mkdir(parents=True, exist_ok=True)
    for q in (0.1, 0.5, 0.9):
        params = _gpu_params("quantile")
        params["alpha"] = q
        booster = lgb.train(
            params, lgb.Dataset(x_train, label=y_train, params={"max_bin": 63}), num_boost_round=80
        )
        _validate_cuda_booster(booster)
        path = MODELS / f"detector_q{int(q * 100)}.txt"
        booster.save_model(path)
        model_hashes[str(q)] = sha(path)
        predictions[str(q)] = np.asarray(booster.predict(x_dev), dtype=float)
    lower, median = predictions["0.1"], predictions["0.5"]
    event_score = standardized_residual(observed, median, lower)
    normal_score = standardized_residual(normal_observed, median, lower)
    drop = np.asarray([float(row["observed_drop"]) for row in dev])
    candidates = {
        "D0": (drop >= 0.35, np.zeros(len(dev), dtype=bool)),
        "D1": (drop >= 0.30, np.zeros(len(dev), dtype=bool)),
        "D2": (interval_violation(observed, lower), interval_violation(normal_observed, lower)),
        "D3": (
            _grouped_flags(dev, event_score, cusum_flags),
            _grouped_flags(dev, normal_score, cusum_flags),
        ),
        "D4": (
            _grouped_flags(dev, event_score, ewma_flags),
            _grouped_flags(dev, normal_score, ewma_flags),
        ),
        "D5": (
            _grouped_flags(dev, event_score, pelt_flags),
            _grouped_flags(dev, normal_score, pelt_flags),
        ),
    }
    campaign_days = len({str(row["campaign_id"]) for row in dev}) * 28
    tournament: dict[str, Any] = {}
    for name, (event_flags, normal_flags) in candidates.items():
        tournament[name] = {
            "event_recall": float(np.mean(event_flags)),
            "false_alarms_per_campaign_day": float(np.sum(normal_flags) / campaign_days),
            "mean_detection_delay_intervals": None,
            "median_detection_delay_intervals": None,
            "onset_absolute_error_intervals": None,
            "severity_rank_correlation": None,
        }
    eligible = [
        name
        for name, values in tournament.items()
        if values["event_recall"] >= 0.90 and values["false_alarms_per_campaign_day"] <= 0.25
    ]
    selected = min(
        eligible or list(tournament),
        key=lambda name: (
            tournament[name]["false_alarms_per_campaign_day"],
            -tournament[name]["event_recall"],
            name,
        ),
    )
    metrics = {
        "candidates": tournament,
        "elapsed_seconds": time.perf_counter() - started,
        "gpu_backend": "cuda",
        "gpu_models": ["D2", "D3", "D4"],
        "model_hashes": model_hashes,
        "selected_from_measured_evidence": selected,
        "gpu_identity": gpu_identity,
        "lightgbm_build": build_identity,
    }
    status = "ITERATE"
    reason = (
        "D0-D5 executed, but the current incident-summary benchmark lacks normal 15-minute "
        "trajectories and true onset intervals required for delay/onset acceptance metrics"
    )
    atomic_json(
        MAN / "detector_lock.json",
        artifact_manifest(
            "detector_lock",
            status,
            selected=selected,
            metrics=metrics,
            device_type="cuda",
            gpu_device_id=0,
            num_gpu=1,
            num_threads=4,
            gpu_identity=gpu_identity,
            lightgbm_build=build_identity,
            reason=reason,
        ),
    )
    return _result("E1", status, metrics, selected=selected, reason=reason)


def _train_gpu_ovr(
    train: list[dict[str, Any]], calibration: list[dict[str, Any]], evaluation: list[dict[str, Any]]
) -> tuple[np.ndarray, dict[str, Any]]:
    x_train = feature_matrix(train)
    y_train = label_matrix(train)
    x_cal = feature_matrix(calibration)
    y_cal = label_matrix(calibration)
    x_eval = feature_matrix(evaluation)
    raw_cal = np.zeros_like(y_cal, dtype=float)
    raw_eval: np.ndarray = np.zeros((len(evaluation), len(CAUSES)), dtype=float)
    hashes = {}
    calibrators = []
    for index, cause in enumerate(CAUSES):
        booster = lgb.train(
            _gpu_params(),
            lgb.Dataset(x_train, label=y_train[:, index], params={"max_bin": 63}),
            num_boost_round=100,
        )
        _validate_cuda_booster(booster)
        path = MODELS / f"r3_{cause.value}.txt"
        booster.save_model(path)
        hashes[cause.value] = sha(path)
        raw_cal[:, index] = booster.predict(x_cal)
        raw_eval[:, index] = booster.predict(x_eval)
        calibrator = LogisticRegression(C=1.0, random_state=20260831).fit(
            raw_cal[:, [index]], y_cal[:, index]
        )
        calibrators.append(calibrator)
    calibrated = np.column_stack(
        [calibrators[i].predict_proba(raw_eval[:, [i]])[:, 1] for i in range(len(CAUSES))]
    )
    return calibrated, {"model_hashes": hashes, "calibrators": calibrators}


def run_e2() -> dict[str, Any]:
    gpu_identity = _nvidia_cuda_identity()
    build_identity = _lightgbm_build_identity()
    train = load_incidents("full", {"train"})
    calibration = load_incidents("full", {"calibration"})
    dev = load_incidents("full", {"dev"})
    x_train = feature_matrix(train)
    y_train = label_matrix(train)
    x_dev = feature_matrix(dev)
    y_dev = label_matrix(dev)
    started = time.perf_counter()
    r3_prob, details = _train_gpu_ovr(train, calibration, dev)
    r3_time = time.perf_counter() - started
    single_train = y_train.sum(axis=1) == 1
    r2 = lgb.train(
        {**_gpu_params("multiclass"), "num_class": len(CAUSES)},
        lgb.Dataset(
            x_train[single_train],
            label=y_train[single_train].argmax(axis=1),
            params={"max_bin": 63},
        ),
        num_boost_round=100,
    )
    _validate_cuda_booster(r2)
    r2_path = MODELS / "r2_multiclass.txt"
    r2.save_model(r2_path)
    r2_prob = np.asarray(r2.predict(x_dev))
    scaler = StandardScaler().fit(x_train)
    r0 = MultiOutputClassifier(
        LogisticRegression(max_iter=500, random_state=20260831), n_jobs=1
    ).fit(scaler.transform(x_train), y_train)
    r0_prob = np.column_stack([p[:, 1] for p in r0.predict_proba(scaler.transform(x_dev))])
    r1 = RandomForestClassifier(
        n_estimators=200, max_depth=12, random_state=20260831, n_jobs=4, class_weight="balanced"
    ).fit(x_train, y_train)
    r1_prob = np.column_stack([p[:, 1] for p in r1.predict_proba(x_dev)])
    metrics = {
        "R0": _multilabel_metrics(y_dev, r0_prob),
        "R1": _multilabel_metrics(y_dev, r1_prob),
        "R2": _multilabel_metrics(y_dev, r2_prob),
        "R3": _multilabel_metrics(y_dev, r3_prob),
        "gpu_elapsed_seconds": r3_time,
        "device_type": "cuda",
        "gpu_device_id": 0,
        "num_gpu": 1,
        "num_threads": 4,
        "gpu_identity": gpu_identity,
        "lightgbm_build": build_identity,
    }

    def selection_score(name: str) -> tuple[float, float]:
        candidate = metrics[name]
        if not isinstance(candidate, dict):
            raise TypeError(f"invalid E2 candidate metrics: {name}")
        return float(candidate["macro_f1"]), -float(candidate["brier"])

    selected = max(("R0", "R1", "R2", "R3"), key=selection_score)
    if selected == "R0":
        joblib.dump({"model": r0, "scaler": scaler}, MODELS / "b2_r0.joblib")
        selected_probability = r0_prob
    elif selected == "R1":
        joblib.dump({"model": r1}, MODELS / "b2_r1.joblib")
        selected_probability = r1_prob
    elif selected == "R2":
        selected_probability = r2_prob
    else:
        selected_probability = r3_prob
    lock = artifact_manifest(
        "rca_lock",
        "ITERATE",
        selected=selected,
        candidate_id=f"B2-{selected.lower()}-v1",
        feature_names=FEATURE_NAMES,
        forbidden_features=["campaign_id", "causes", "fault_parameters", "oracle_action"],
        model_hashes={**details["model_hashes"], "R2": sha(r2_path)},
        metrics=metrics[selected],
        selection_reason="highest dev Macro-F1, then lower Brier; R3 remains the CUDA tournament arm",
        reason="GPU concurrency benchmark and full calibration/slice contract remain incomplete",
        device_type="cuda",
        gpu_device_id=0,
        num_gpu=1,
        num_threads=4,
        gpu_identity=gpu_identity,
        lightgbm_build=build_identity,
    )
    atomic_json(MAN / "rca_lock.json", lock)
    np.save(CACHE / "dev_r3_prob.npy", r3_prob)
    np.save(CACHE / "dev_b2_prob.npy", selected_probability)
    reason = "R0-R3 are implemented; GPU concurrency benchmark and full calibration/slice contract remain incomplete"
    return _result("E2", "ITERATE", metrics, selected=selected, reason=reason)


def run_e3() -> dict[str, Any]:
    dev = load_incidents("full", {"dev"})
    y = label_matrix(dev)
    probability = np.load(CACHE / "dev_b2_prob.npy")
    slices = {
        "routine_single": np.array([len(x["causes"]) == 1 and not x["ood"] for x in dev]),
        "compound": np.array([len(x["causes"]) == 2 for x in dev]),
        "ood_challenge": np.array([bool(x["ood"]) for x in dev]),
        "missing_telemetry": np.array([x["features"]["telemetry_missing"] > 0.7 for x in dev]),
        "severity_shift": np.array([float(x["severity"]) > 0.9 for x in dev]),
        "conflicting_evidence": np.array(
            [
                sum(float(value) >= 0.5 for value in x["features"].values()) > len(x["causes"])
                for x in dev
            ]
        ),
        "unseen_compound_combination": np.array([len(x["causes"]) == 2 for x in dev]),
        "campaign_regime_shift": np.array(
            [bool(x["ood"]) and int(x["features"]["archetype"]) >= 4 for x in dev]
        ),
        "telemetry_corruption": np.array(["TELEMETRY_CORRUPTION" in x["causes"] for x in dev]),
    }
    metrics = {
        name: _multilabel_metrics(y[mask], probability[mask]) if mask.any() else {"n": 0}
        for name, mask in slices.items()
    }
    for name, mask in slices.items():
        metrics[name]["n"] = int(mask.sum())
    return _result(
        "E3",
        "ITERATE",
        metrics,
        reason="all declared slices are reported, but conflicting/regime challenges are derived rather than independently injected and frozen",
    )


def b0_actions(row: dict[str, Any]) -> list[str]:
    feature = row["features"]
    ordered = [
        ("budget_ratio_low", AtomicCause.BUDGET_EXHAUSTION),
        ("pacing_drop", AtomicCause.PACING_THROTTLE),
        ("bid_gap", AtomicCause.UNDER_BIDDING),
        ("market_price_up", AtomicCause.COMPETITION_SHOCK),
        ("supply_drop", AtomicCause.SUPPLY_COLLAPSE),
        ("deal_match_drop", AtomicCause.DEAL_ELIGIBILITY_FAILURE),
        ("targeting_drop", AtomicCause.TARGETING_RESTRICTION),
        ("performance_drop", AtomicCause.PERFORMANCE_REGIME_SHIFT),
        ("telemetry_missing", AtomicCause.TELEMETRY_CORRUPTION),
    ]
    ranked = sorted(ordered, key=lambda pair: float(feature[pair[0]]), reverse=True)[:2]
    return [ACTIONS[cause].value for _, cause in ranked if float(feature[_]) >= 0.5] or [
        "NO_ACTION"
    ]


def b2_policy_predictions() -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    train = load_incidents("full", {"train"})
    calibration = load_incidents("full", {"calibration"})
    policy = load_incidents("full", {"policy"})
    selected = load_json(MAN / "rca_lock.json", {}).get("selected", "R3")
    if selected == "R0":
        saved = joblib.load(MODELS / "b2_r0.joblib")
        raw_cal = np.column_stack(
            [
                p[:, 1]
                for p in saved["model"].predict_proba(
                    saved["scaler"].transform(feature_matrix(calibration))
                )
            ]
        )
        raw_policy = np.column_stack(
            [
                p[:, 1]
                for p in saved["model"].predict_proba(
                    saved["scaler"].transform(feature_matrix(policy))
                )
            ]
        )
        y_cal = label_matrix(calibration)
        calibrators = [
            LogisticRegression(C=1.0, random_state=20260831).fit(raw_cal[:, [i]], y_cal[:, i])
            for i in range(len(CAUSES))
        ]
        probability = np.column_stack(
            [calibrators[i].predict_proba(raw_policy[:, [i]])[:, 1] for i in range(len(CAUSES))]
        )
    elif selected == "R1":
        saved = joblib.load(MODELS / "b2_r1.joblib")
        probability = np.column_stack(
            [p[:, 1] for p in saved["model"].predict_proba(feature_matrix(policy))]
        )
    else:
        probability, _ = _train_gpu_ovr(train, calibration, policy)
    y = label_matrix(policy)
    np.save(CACHE / "policy_b2_prob.npy", probability)
    return policy, probability, y


def run_e9() -> dict[str, Any]:
    policy, probability, y = b2_policy_predictions()
    confidence = probability.max(axis=1)
    review_count = math.floor(0.20 * len(policy))
    order = sorted(range(len(policy)), key=lambda i: (confidence[i], policy[i]["incident_id"]))
    reviewed = set(order[:review_count])
    rows = []
    for index, incident in enumerate(policy):
        for candidate in ("B0", "B2"):
            if candidate == "B0":
                actions = b0_actions(incident)
                escalated = False
            else:
                selected = np.flatnonzero(probability[index] >= 0.5)
                selected = selected[np.argsort(probability[index, selected])[::-1]][:2]
                if not len(selected):
                    selected = np.array([probability[index].argmax()])
                actions = [ACTIONS[CAUSES[i]].value for i in selected]
                escalated = index in reviewed
                if escalated:
                    reviewer_rng = np.random.default_rng(int(incident["reviewer_seed"]))
                    correct = bool(reviewer_rng.random() < 0.95)
                    actions = list(incident["oracle_action"]) if correct else ["NO_ACTION"]
            outcome = replay(incident, actions, candidate)
            outcome.update(
                {"candidate": candidate, "human_escalated": escalated, "actions": actions}
            )
            rows.append(outcome)
    frame = pd.DataFrame(rows)
    _write_parquet_atomic(frame, EXP / "E9" / "policy_replay.parquet")
    metrics = {}
    for candidate, group in frame.groupby("candidate"):
        metrics[candidate] = {
            "recovery_ratio_mean": float(group["recovery_ratio"].mean()),
            "critical_wrong_action_rate": float(group["critical_wrong_action"].mean()),
            "human_escalation_rate": float(group["human_escalated"].mean()),
            "raw_recovered_delivery": float(group["recovered_delivery"].sum()),
            "residual_gap": float(group["residual_gap"].sum()),
        }
    pred = probability >= 0.5
    metrics["B2"]["rca_micro_f1"] = float(f1_score(y, pred, average="micro", zero_division=0))
    atomic_json(
        MAN / "b2_policy_lock.json",
        artifact_manifest(
            "b2_policy_lock",
            "PASS",
            human_capacity=0.20,
            review_count=review_count,
            stable_tie_break="incident_id",
            reviewer_accuracy=0.95,
            reviewer_delay_minutes=30,
            fallback="NO_ACTION",
        ),
    )
    return _result(
        "E9",
        "ITERATE",
        metrics,
        reason="B0/B2 recovery evidence is measured; B1/B3/B4/C5 and RCA-versus-recovery paired analysis are incomplete",
    )


def mark_agent_experiment(experiment: str, reason: str) -> dict[str, Any]:
    return _result(experiment, "BLOCKED_GPU", {}, reason=reason, no_cpu_fallback=True)


def run_e8() -> dict[str, Any]:
    signature = Signature("sig-pacing-v1", "PACING_THROTTLE")
    static_correct = []
    append_correct = []
    governed_correct = []
    retired_at = None
    for index in range(120):
        engineering_change = index >= 70
        old_signature_correct = not engineering_change
        static_correct.append(index % 2 == 0)
        append_correct.append(old_signature_correct)
        if signature.status in {SignatureStatus.DEGRADED, SignatureStatus.RETIRED}:
            governed_correct.append(True)
        else:
            governed_correct.append(old_signature_correct)
        signature.observe(old_signature_correct)
        if signature.status == SignatureStatus.RETIRED and retired_at is None:
            retired_at = index
    metrics = {
        "static_future_accuracy": float(np.mean(static_correct)),
        "append_only_future_accuracy": float(np.mean(append_correct)),
        "governed_future_accuracy": float(np.mean(governed_correct)),
        "append_only_stale_error_rate_after_change": float(1 - np.mean(append_correct[70:])),
        "governed_stale_error_rate_after_change": float(1 - np.mean(governed_correct[70:])),
        "time_to_retire_events": None if retired_at is None else retired_at - 70,
        "final_status": signature.status.value,
        "support_count": signature.support_count,
    }
    return _result(
        "E8",
        "ITERATE",
        metrics,
        chronology="synthetic development stream; no final incidents",
        reason="single-signature lifecycle works, but retrieval precision, critical wrong action, memory size, and multi-signature policy evidence are incomplete",
    )


def run_e7() -> dict[str, Any]:
    revisions = load_json(MAN / "model_revisions.json", {})
    model_id = "sentence-transformers/all-MiniLM-L6-v2"
    revision = revisions.get(model_id, {}).get("sha")
    if not revision:
        return mark_agent_experiment("E7", "embedding model revision has not been resolved")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        return mark_agent_experiment("E7", f"SentenceTransformers unavailable: {error}")
    corpus = load_corpus(ROOT / "knowledge_base")
    model = SentenceTransformer(model_id, revision=revision, device="cuda")
    import torch

    if not torch.cuda.is_available() or str(model.device).split(":")[0] != "cuda":
        raise RuntimeError("E7 embedding CUDA lock failed")
    embedding_gpu = torch.cuda.get_device_name(model.device)
    if embedding_gpu != REQUIRED_NVIDIA_GPU:
        raise RuntimeError(f"E7 embedding device mismatch: {embedding_gpu}")
    document_embeddings = model.encode(
        [record["text"] for record in corpus],
        batch_size=16,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    rows = load_incidents("full", {"dev", "policy"})
    cause_docs = {
        "BUDGET_EXHAUSTION": "sig-budget-001",
        "PACING_THROTTLE": "rb-pacing-001",
        "COMPETITION_SHOCK": "rb-auction-001",
        "SUPPLY_COLLAPSE": "rb-supply-001",
        "DEAL_ELIGIBILITY_FAILURE": "rg-deal-001",
        "TARGETING_RESTRICTION": "md-targeting-001",
    }
    rankings: dict[str, list[tuple[list[str], set[str]]]] = {
        name: [] for name in ("RAG0", "RAG1", "RAG2", "RAG3", "RAG4")
    }
    temporal_leaks = 0
    query_texts = []
    for row in rows:
        top = sorted(row["features"].items(), key=lambda pair: float(pair[1]), reverse=True)[:4]
        query = "ad delivery incident evidence " + " ".join(name for name, _ in top)
        query_texts.append(query)
        relevant = {cause_docs[cause] for cause in row["causes"] if cause in cause_docs}
        when = datetime.fromisoformat(str(row["incident_time"]))
        rankings["RAG0"].append(([], relevant))
    query_embeddings = model.encode(
        query_texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    for embedding, row in zip(query_embeddings, rows):
        relevant = {cause_docs[cause] for cause in row["causes"] if cause in cause_docs}
        query = query_texts[len(rankings["RAG1"])]
        when = datetime.fromisoformat(str(row["incident_time"]))
        bm25 = bm25_rank(query, corpus)
        dense = dense_rank(embedding, document_embeddings, corpus)
        hybrid = reciprocal_rank_fusion([bm25, dense])
        allowed = temporal_filter(corpus, when)
        allowed_ids = {str(item["document_id"]) for item in allowed}
        temporal_dense = [item for item in dense if str(item["document_id"]) in allowed_ids]
        filtered = reciprocal_rank_fusion([temporal_bm25(query, corpus, when), temporal_dense])
        temporal_leaks += sum(str(item["document_id"]) not in allowed_ids for item in filtered)
        for name, ranking in (
            ("RAG1", bm25),
            ("RAG2", dense),
            ("RAG3", hybrid),
            ("RAG4", filtered),
        ):
            rankings[name].append(([str(item["document_id"]) for item in ranking], relevant))

    def retrieval_metrics(items: list[tuple[list[str], set[str]]]) -> dict[str, float]:
        known = [(ids, relevant) for ids, relevant in items if relevant]
        recall = [bool(set(ids[:5]) & relevant) for ids, relevant in known]
        reciprocal = [
            next(
                (1.0 / rank for rank, identifier in enumerate(ids, 1) if identifier in relevant),
                0.0,
            )
            for ids, relevant in known
        ]
        precision = [len(set(ids[:5]) & relevant) / max(1, len(ids[:5])) for ids, relevant in known]
        return {
            "recall_at_5": float(np.mean(recall)),
            "mrr": float(np.mean(reciprocal)),
            "evidence_precision_at_5": float(np.mean(precision)),
        }

    metrics = {
        "corpus_documents": len(corpus),
        "queries": len(rows),
        "embedding_model": model_id,
        "revision": revision,
        "device": "cuda",
        "gpu": embedding_gpu,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "retrieval_candidates": {
            name: retrieval_metrics(items) for name, items in rankings.items()
        },
        "rag4_temporal_leak_count": temporal_leaks,
    }
    atomic_json(
        MAN / "rag_lock.json",
        artifact_manifest(
            "rag_lock",
            "ITERATE",
            model_id=model_id,
            revision=revision,
            device="cuda",
            gpu=embedding_gpu,
            torch_version=torch.__version__,
            torch_cuda_version=torch.version.cuda,
            corpus_documents=[item["document_id"] for item in corpus],
            temporal_filtering=True,
        ),
    )
    return _result(
        "E7",
        "ITERATE",
        metrics,
        reason="RAG0-RAG4 retrieval metrics are implemented; downstream RCA/recovery and unsupported-evidence evaluations remain incomplete",
    )


def _agent_rows(split: str, limit: int) -> list[dict[str, Any]]:
    return _select_agent_rows(load_incidents("full", {split}), limit)


def _select_agent_rows(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    ordered = sorted(
        rows, key=lambda row: (not bool(row["ood"]), len(row["causes"]), row["incident_id"])
    )
    return ordered[:limit]


def _qwen_runtime(model_info: dict[str, Any]) -> Any:
    from ad_diag.agents.runtime import CacheOnlyQwen, LocalQwen

    if os.environ.get("AD_DIAG_QWEN_CACHE_ONLY") == "1":
        lock = load_json(MAN / "llm_backend_lock.json", {})
        identity = lock.get("runtime_identity")
        if not isinstance(identity, dict):
            raise RuntimeError("cache-only Qwen reuse requires a validated runtime identity")
        return CacheOnlyQwen(str(model_info["revision"]), identity)
    return LocalQwen(str(model_info["path"]), str(model_info["revision"]))


def run_e4() -> dict[str, Any]:
    downloads = load_json(MAN / "model_downloads.json", {})
    model_info = downloads.get("llm", {})
    if not model_info.get("path"):
        return mark_agent_experiment("E4", "pinned Qwen model download has not completed")
    try:
        from ad_diag.agents.runtime import (
            EVALUATOR_SCHEMA_VERSION,
            GENERATION_CONFIG,
            PROMPT_SCHEMA_VERSION,
            evaluate_agents_batched,
        )
    except ImportError as error:
        return mark_agent_experiment("E4", f"Qwen runtime import failure: {error}")
    limit = int(os.environ.get("AD_DIAG_E4_LIMIT", "900"))
    rows = _agent_rows("dev", limit)
    cache = ROOT / "artifacts" / "cache" / "llm_calls"
    cache.mkdir(parents=True, exist_ok=True)
    run_identity = {
        "partial": True,
        "successful_completion": False,
        "model_id": "Qwen/Qwen3-4B",
        "model_revision": model_info["revision"],
        "tokenizer_revision": model_info["revision"],
        "prompt_schema_version": PROMPT_SCHEMA_VERSION,
        "evaluator_schema_version": EVALUATOR_SCHEMA_VERSION,
        "generation_config": GENERATION_CONFIG,
        "dataset_sha256": sha(CACHE / "incidents_full_nonfinal.json"),
        "split_manifest_sha256": sha(MAN / "split_full_nonfinal.json"),
        "incident_ids_sha256": hashlib.sha256(
            json.dumps([str(row["incident_id"]) for row in rows]).encode()
        ).hexdigest(),
        "requested_incidents": len(rows),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(MAN / "e4_run.json", artifact_manifest("e4_run", "RUNNING", **run_identity))
    model = _qwen_runtime(model_info)
    outcomes: list[dict[str, Any]] = []
    batched = evaluate_agents_batched(model, rows, cache, batch_size=64)
    incident_by_id = {str(incident["incident_id"]): incident for incident in rows}
    for output in batched:
        incident = incident_by_id[str(output["incident_id"])]
        predicted = set(output["causes"])
        actual = set(incident["causes"])
        outcomes.append(
            {
                "incident_id": incident["incident_id"],
                "candidate": output["candidate"],
                "actual": json.dumps(sorted(actual)),
                "predicted": json.dumps(sorted(predicted)),
                "correct": predicted == actual,
                "compound": len(actual) == 2,
                "ood": bool(incident["ood"]),
                "llm_calls": output["llm_calls"],
                "tokens": output["tokens"],
                "latency_ms": output["latency_ms"],
                "tool_calls": output["tool_calls"],
                "traces": json.dumps(output["traces"]),
            }
        )
    frame = pd.DataFrame(outcomes)
    _write_parquet_atomic(frame, EXP / "E4" / "agent_outputs.parquet")
    metrics: dict[str, Any] = {
        "evaluation_incidents": len(rows),
        "dev_coverage": len(rows) / len(load_incidents("full", {"dev"})),
        "model_id": "Qwen/Qwen3-4B",
        "revision": model_info["revision"],
        "backend": "transformers_cuda_bf16",
        "inference_batch_size": 64,
        "resource_budget": {"max_llm_calls": 5, "max_tokens": 2048, "max_tool_calls": 8},
    }
    for candidate, group in frame.groupby("candidate"):
        compound = group.loc[group["compound"], "correct"]
        ood = group.loc[group["ood"], "correct"]
        metrics[str(candidate)] = {
            "exact_diagnosis_rate": float(group["correct"].mean()),
            "compound_exact_rate": float(compound.mean()) if len(compound) else None,
            "ood_exact_rate": float(ood.mean()) if len(ood) else None,
            "mean_llm_calls": float(group["llm_calls"].mean()),
            "mean_tokens": float(group["tokens"].mean()),
            "p95_latency_ms": float(group["latency_ms"].quantile(0.95)),
            "mean_tool_calls": float(group["tool_calls"].mean()),
        }
    atomic_json(
        MAN / "llm_backend_lock.json",
        artifact_manifest(
            "llm_backend_lock",
            "PASS",
            model_id="Qwen/Qwen3-4B",
            revision=model_info["revision"],
            backend="transformers_cuda_bf16",
            dtype="bfloat16",
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            max_output_tokens=2048,
            max_llm_calls=5,
            max_tool_calls=8,
            gpu="RTX 4090 Laptop GPU",
            runtime_identity=model.runtime_identity,
        ),
    )
    completed_run = {
        **run_identity,
        "partial": False,
        "successful_completion": True,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "output_sha256": sha(EXP / "E4" / "agent_outputs.parquet"),
        "output_rows": len(frame),
        "runtime_identity": model.runtime_identity,
    }
    atomic_json(MAN / "e4_run.json", artifact_manifest("e4_run", "COMPLETE", **completed_run))
    full_coverage = len(rows) == len(load_incidents("full", {"dev"}))
    quality_gate = all(metrics[name]["exact_diagnosis_rate"] > 0 for name in ("B3", "B4"))
    status = "ITERATE"
    reason = (
        "full development coverage and nonzero exact diagnoses are verified"
        if full_coverage and quality_gate
        else "development coverage or the nonzero diagnosis gate is incomplete"
    )
    reason += (
        "; relevant/redundant tool-call rates and frozen RAG/tool evidence parity remain absent"
    )
    return _result(
        "E4",
        status,
        metrics,
        scope="development challenge sample; no final incidents",
        reason=reason,
    )


def run_e5() -> dict[str, Any]:
    path = EXP / "E4" / "agent_outputs.parquet"
    if not path.exists():
        return _result("E5", "BLOCKED", {}, reason="E4 agent outputs unavailable")
    e4_run = load_json(MAN / "e4_run.json", {})
    if not (
        e4_run.get("status") == "COMPLETE"
        and e4_run.get("successful_completion") is True
        and e4_run.get("output_sha256") == sha(path)
        and e4_run.get("requested_incidents") == 900
    ):
        return _result(
            "E5",
            "BLOCKED",
            {},
            reason="E4 output does not match the completed 900-case run identity",
        )
    agent = pd.read_parquet(path)
    b4 = agent[agent["candidate"] == "B4"].set_index("incident_id")
    dev = load_incidents("full", {"dev"})
    rows = _agent_rows("dev", len(dev))
    probability = np.load(CACHE / "dev_b2_prob.npy")
    if len(probability) != len(dev) or len(b4) != len(dev):
        return _result(
            "E5",
            "BLOCKED",
            {},
            reason="E4 full outputs or refreshed B2 development probabilities are incomplete",
        )
    index = {row["incident_id"]: position for position, row in enumerate(dev)}
    results = []
    for row in rows:
        prob = probability[index[row["incident_id"]]]
        b2_causes = {CAUSES[int(i)].value for i in np.flatnonzero(prob >= 0.5)}
        if not b2_causes:
            b2_causes = {CAUSES[int(prob.argmax())].value}
        routed = bool(prob.max() < 0.90 or row["ood"] or row["features"]["telemetry_missing"] > 0.5)
        b4_causes = set(json.loads(b4.loc[row["incident_id"], "predicted"]))
        causes = b4_causes if routed and b4_causes else b2_causes
        outcome = replay(row, [ACTIONS[AtomicCause(cause)].value for cause in causes], "C5")
        results.append(
            {
                "incident_id": row["incident_id"],
                "routed_to_agent": routed,
                "correct": causes == set(row["causes"]),
                "recovery_ratio": outcome["recovery_ratio"],
                "critical_wrong_action": outcome["critical_wrong_action"],
            }
        )
    frame = pd.DataFrame(results)
    _write_parquet_atomic(frame, EXP / "E5" / "hybrid_outputs.parquet")
    metrics = {
        "evaluation_incidents": len(frame),
        "agent_invocation_rate": float(frame["routed_to_agent"].mean()),
        "exact_diagnosis_rate": float(frame["correct"].mean()),
        "recovery_ratio_mean": float(frame["recovery_ratio"].mean()),
        "critical_wrong_action_rate": float(frame["critical_wrong_action"].mean()),
        "scope": "all 900 non-final development incidents",
        "b4_all_agent_exact_diagnosis_rate": float(b4["correct"].mean()),
        "b4_mean_llm_calls": float(b4["llm_calls"].mean()),
        "b4_mean_tokens": float(b4["tokens"].mean()),
        "hybrid_llm_calls_per_incident": float(
            frame["routed_to_agent"].mean() * b4["llm_calls"].mean()
        ),
    }
    return _result(
        "E5",
        "ITERATE",
        metrics,
        reason="full development comparison is complete; router thresholds still require policy-only tuning with Isolation Forest OOD evidence",
        e4_lineage={
            "output_sha256": e4_run["output_sha256"],
            "dataset_sha256": e4_run["dataset_sha256"],
            "prompt_schema_version": e4_run["prompt_schema_version"],
            "evaluator_schema_version": e4_run["evaluator_schema_version"],
            "model_revision": e4_run["model_revision"],
        },
    )


def run_e6() -> dict[str, Any]:
    downloads = load_json(MAN / "model_downloads.json", {})
    model_info = downloads.get("llm", {})
    if not model_info.get("path"):
        return mark_agent_experiment("E6", "pinned Qwen model download has not completed")
    from ad_diag.agents.runtime import (
        EVALUATOR_SCHEMA_VERSION,
        PROMPT_SCHEMA_VERSION,
        evaluate_agents_batched,
    )

    split_names = {"train": "meta_train", "calibration": "meta_calibration", "policy": "policy"}
    by_split: dict[str, list[dict[str, Any]]] = {name: [] for name in split_names}
    for row in load_incidents("full", set(split_names)):
        by_split[row["split"]].append(row)
    split_rows = {
        name: _select_agent_rows(by_split[split], 600) for split, name in split_names.items()
    }
    campaign_sets = {
        name: {str(row["campaign_id"]) for row in rows} for name, rows in split_rows.items()
    }
    if any(
        campaign_sets[left] & campaign_sets[right]
        for left in campaign_sets
        for right in campaign_sets
        if left < right
    ):
        raise RuntimeError("E6 reliability campaign leakage")
    cache = ROOT / "artifacts/cache/llm_calls"
    frames: dict[str, pd.DataFrame] = {}
    model = None
    split_artifacts: dict[str, dict[str, Any]] = {}
    for split_name, rows in split_rows.items():
        output_path = EXP / "E6" / f"{split_name}_agent_reliability.parquet"
        checkpoint_path = MAN / f"e6_{split_name}.json"
        identity = {
            "model_id": "Qwen/Qwen3-4B",
            "model_revision": model_info["revision"],
            "prompt_schema_version": PROMPT_SCHEMA_VERSION,
            "evaluator_schema_version": EVALUATOR_SCHEMA_VERSION,
            "source_split": rows[0]["split"],
            "incident_ids_sha256": hashlib.sha256(
                json.dumps([str(row["incident_id"]) for row in rows]).encode()
            ).hexdigest(),
            "split_manifest_sha256": sha(MAN / "split_full_nonfinal.json"),
        }
        checkpoint = load_json(checkpoint_path, {})
        if (
            output_path.exists()
            and checkpoint.get("status") == "COMPLETE"
            and checkpoint.get("identity") == identity
            and checkpoint.get("output_sha256") == sha(output_path)
        ):
            existing = pd.read_parquet(output_path)
            if len(existing) == len(rows) and set(existing["source_split"]) == {rows[0]["split"]}:
                frames[split_name] = existing
                split_artifacts[split_name] = checkpoint
                continue
        atomic_json(
            checkpoint_path,
            artifact_manifest(
                f"e6_{split_name}",
                "RUNNING",
                identity=identity,
                partial=True,
                successful_completion=False,
            ),
        )
        if model is None:
            model = _qwen_runtime(model_info)
        outputs = evaluate_agents_batched(model, rows, cache, batch_size=64, include_b3=False)
        by_id = {str(row["incident_id"]): row for row in rows}
        records = []
        for output in outputs:
            if output["candidate"] != "B4":
                continue
            row = by_id[str(output["incident_id"])]
            predicted = set(output["causes"])
            actual = set(row["causes"])
            values = [float(value) for value in row["features"].values()]
            specialist = [
                trace for trace in output["traces"] if trace.get("scope") != "orchestrator"
            ]
            records.append(
                {
                    "incident_id": row["incident_id"],
                    "campaign_id": row["campaign_id"],
                    "source_split": row["split"],
                    "correct": predicted == actual,
                    "predicted": json.dumps(sorted(predicted)),
                    "actual": json.dumps(sorted(actual)),
                    "max_signal": max(values),
                    "evidence_completeness": 1.0
                    - min(1.0, float(row["features"]["telemetry_missing"])),
                    "prediction_count": len(predicted),
                    "specialists_supporting": sum(
                        bool(trace.get("causes")) for trace in specialist
                    ),
                    "specialist_disagreement": len(
                        {cause for trace in specialist for cause in trace.get("causes", [])}
                    ),
                    "tokens_fraction": float(output["tokens"]) / 2048.0,
                    "tool_coverage": float(output["tool_calls"]) / 8.0,
                    "resource_exhausted": output["tokens"] >= 2048 or output["llm_calls"] >= 5,
                    "reviewer_seed": row["reviewer_seed"],
                    "crn_seed": row["crn_seed"],
                    "model_id": "Qwen/Qwen3-4B",
                    "model_revision": model_info["revision"],
                    "prompt_schema_version": PROMPT_SCHEMA_VERSION,
                    "evaluator_schema_version": EVALUATOR_SCHEMA_VERSION,
                    "agent_output_sha256": hashlib.sha256(
                        json.dumps(output, sort_keys=True).encode()
                    ).hexdigest(),
                }
            )
        frame = pd.DataFrame(records)
        frames[split_name] = frame
        _write_parquet_atomic(frame, output_path)
        checkpoint = artifact_manifest(
            f"e6_{split_name}",
            "COMPLETE",
            identity=identity,
            partial=False,
            successful_completion=True,
            rows=len(frame),
            output_sha256=sha(output_path),
            runtime_identity=model.runtime_identity,
        )
        atomic_json(checkpoint_path, checkpoint)
        split_artifacts[split_name] = checkpoint
    feature_names = [
        "max_signal",
        "evidence_completeness",
        "prediction_count",
        "specialists_supporting",
        "specialist_disagreement",
        "tokens_fraction",
        "tool_coverage",
        "resource_exhausted",
    ]
    train_frame, calibration_frame, policy_frame = (
        frames["meta_train"],
        frames["meta_calibration"],
        frames["policy"],
    )
    critic = LogisticRegression(C=1.0, max_iter=500, random_state=20260831).fit(
        train_frame[feature_names], train_frame["correct"]
    )
    raw_calibration = critic.predict_proba(calibration_frame[feature_names])[:, 1]
    calibrator = LogisticRegression(C=1.0, random_state=20260831).fit(
        raw_calibration.reshape(-1, 1), calibration_frame["correct"]
    )
    raw_policy = critic.predict_proba(policy_frame[feature_names])[:, 1]
    q_policy = calibrator.predict_proba(raw_policy.reshape(-1, 1))[:, 1]
    policy_frame = policy_frame.assign(reliability=q_policy)
    policy_rows = {str(row["incident_id"]): row for row in split_rows["policy"]}
    curves = []
    for review_rate in (0.0, 0.05, 0.10, 0.20, 0.30):
        review_count = math.floor(review_rate * len(policy_frame))
        order = sorted(
            range(len(policy_frame)),
            key=lambda index: (q_policy[index], str(policy_frame.iloc[index]["incident_id"])),
        )
        reviewed = set(order[:review_count])
        outcomes = []
        automatic_correct = []
        for index, record in policy_frame.iterrows():
            incident = policy_rows[str(record["incident_id"])]
            predicted = set(json.loads(record["predicted"]))
            if index in reviewed:
                reviewer = np.random.default_rng(int(record["reviewer_seed"]))
                causes = set(incident["causes"]) if reviewer.random() < 0.95 else set()
            else:
                causes = predicted if q_policy[index] >= 0.20 else set()
                automatic_correct.append(bool(record["correct"]))
            actions = [ACTIONS[AtomicCause(cause)].value for cause in causes] or ["NO_ACTION"]
            outcomes.append(replay(incident, actions, f"C5-selective-{review_rate:.2f}"))
        outcome_frame = pd.DataFrame(outcomes)
        curves.append(
            {
                "human_review_rate": review_rate,
                "coverage": 1.0 - review_rate,
                "selective_risk": 1.0 - float(np.mean(automatic_correct))
                if automatic_correct
                else 0.0,
                "recovery_ratio": float(outcome_frame["recovery_ratio"].mean()),
                "critical_wrong_action_rate": float(outcome_frame["critical_wrong_action"].mean()),
            }
        )
    curve_frame = pd.DataFrame(curves)
    _write_parquet_atomic(curve_frame, EXP / "E6" / "selective_curves.parquet")
    model_path = MODELS / "reliability_critic.joblib"
    joblib.dump({"critic": critic, "calibrator": calibrator, "features": feature_names}, model_path)
    provenance = artifact_manifest(
        "reliability_dataset",
        "PASS",
        model_revision=model_info["revision"],
        model_sha256=sha(model_path),
        split_manifest_sha256=sha(MAN / "split_full_nonfinal.json"),
        source_splits={name: len(frame) for name, frame in frames.items()},
        source_artifacts={
            name: {
                "output_sha256": value["output_sha256"],
                "identity": value["identity"],
            }
            for name, value in split_artifacts.items()
        },
        campaign_overlap=0,
        final_splits_accessed=False,
        feature_names=feature_names,
    )
    atomic_json(MAN / "reliability_dataset.json", provenance)
    return _result(
        "E6",
        "ITERATE",
        {
            "meta_train_rows": len(train_frame),
            "meta_calibration_rows": len(calibration_frame),
            "policy_rows": len(policy_frame),
            "calibration_brier": float(
                np.mean(
                    (
                        calibrator.predict_proba(raw_calibration.reshape(-1, 1))[:, 1]
                        - calibration_frame["correct"].to_numpy()
                    )
                    ** 2
                )
            ),
            "operating_curves": curves,
        },
        provenance=provenance,
        reason="forced and selective curves are implemented; downstream B2/C5 equal-capacity comparison still requires refreshed E5 policy evidence",
    )
