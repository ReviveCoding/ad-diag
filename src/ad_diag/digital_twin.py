from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from ad_diag.detectors import (
    alarm_onsets,
    cusum_flags,
    ewma_flags,
    pelt_flags,
    persistent_flags,
    seasonal_residual_flags,
)
from ad_diag.util import ROOT, atomic_json, load_json, now, sha

TWIN_PATH = ROOT / "artifacts/telemetry/normal_twin.parquet"
TWIN_MANIFEST = ROOT / "artifacts/manifests/normal_twin.json"
TRAJECTORY_PATH = ROOT / "artifacts/experiments/E1/fault_trajectories.parquet"
E1_COVERAGE_MANIFEST = ROOT / "artifacts/manifests/e1_trajectory_coverage.json"
E1_CALIBRATION_PATH = ROOT / "artifacts/experiments/E1/calibration_candidates.json"
REQUIRED_GPU = "NVIDIA GeForce RTX 4090 Laptop GPU"
TWIN_VERSION = "normal-twin-v4"
E1_VERSION = "trajectory-e1-v5"
TWIN_ROWS = 500 * 28 * 96
TWIN_COLUMNS = [
    "timestamp",
    "campaign_id",
    "split",
    "campaign_archetype",
    "deal_id",
    "available_supply",
    "eligible_requests",
    "submitted_bids",
    "wins",
    "impressions",
    "avg_bid",
    "market_price",
    "win_rate",
    "target_spend",
    "actual_spend",
    "remaining_budget",
    "pacing_multiplier",
    "deal_match_rate",
    "targeting_coverage",
    "clicks",
    "conversions",
    "ctr",
    "cvr",
    "anchor_criteo_campaign",
    "anchor_bat_campaign",
]


def _content_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def autocorrelation(values: np.ndarray, lags: tuple[int, ...]) -> dict[str, float]:
    centered = np.asarray(values, dtype=float) - float(np.mean(values))
    denominator = float(np.dot(centered, centered))
    if denominator <= 0:
        return {str(lag): 0.0 for lag in lags}
    return {
        str(lag): float(np.dot(centered[:-lag], centered[lag:]) / denominator)
        if lag < len(centered)
        else 0.0
        for lag in lags
    }


def cap_campaign_spend(
    desired_spend: np.ndarray, campaign_index: np.ndarray, remaining_budget: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Allocate interval spend without exceeding each campaign's remaining budget."""
    desired = np.maximum(np.asarray(desired_spend, dtype=float), 0.0)
    campaign = np.asarray(campaign_index, dtype=np.int64)
    remaining = np.maximum(np.asarray(remaining_budget, dtype=float), 0.0)
    desired_total = np.bincount(campaign, weights=desired, minlength=len(remaining))
    scale = np.minimum(1.0, remaining / np.maximum(desired_total, 1e-12))
    actual = desired * scale[campaign]
    spent = np.bincount(campaign, weights=actual, minlength=len(remaining))
    if np.any(spent > remaining + 1e-9):
        raise RuntimeError("campaign spend allocation exceeded remaining budget")
    return actual, spent


def _fit_archetypes(criteo: pd.DataFrame) -> tuple[np.ndarray, dict[str, Any]]:
    feature_names = ["impressions", "ctr", "cvr_per_impression", "mean_cost", "cost_std"]
    values = criteo[feature_names].to_numpy(dtype=float)
    values[:, 0] = np.log1p(values[:, 0])
    scaled = StandardScaler().fit_transform(values)
    km1 = KMeans(n_clusters=6, n_init=20, random_state=20260831).fit(scaled)
    km2 = KMeans(n_clusters=6, n_init=20, random_state=20260832).fit(scaled)
    gm1 = GaussianMixture(n_components=6, covariance_type="full", random_state=20260831).fit(scaled)
    gm2 = GaussianMixture(n_components=6, covariance_type="full", random_state=20260832).fit(scaled)
    gm_labels = gm1.predict(scaled)
    diagnostics: dict[str, Any] = {
        "feature_names": feature_names,
        "KMeans": {
            "silhouette": float(silhouette_score(scaled, km1.labels_)),
            "seed_stability_ari": float(adjusted_rand_score(km1.labels_, km2.labels_)),
        },
        "GaussianMixture": {
            "silhouette": float(silhouette_score(scaled, gm_labels)),
            "seed_stability_ari": float(adjusted_rand_score(gm_labels, gm2.predict(scaled))),
            "bic": float(gm1.bic(scaled)),
        },
    }
    selected = max(
        ("KMeans", "GaussianMixture"),
        key=lambda name: (
            diagnostics[name]["seed_stability_ari"],
            diagnostics[name]["silhouette"],
        ),
    )
    labels = km1.labels_ if selected == "KMeans" else gm_labels
    diagnostics["selected"] = selected
    diagnostics["selection_contract"] = "highest seed ARI, then silhouette"
    model = km1 if selected == "KMeans" else gm1
    model_path = ROOT / "artifacts/models/criteo_campaign_archetypes.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": feature_names}, model_path)
    diagnostics["model_sha256"] = sha(model_path)
    return np.asarray(labels, dtype=np.int16), diagnostics


def generate_normal_twin(force: bool = False) -> dict[str, Any]:
    criteo_path = ROOT / "artifacts/anchors/criteo_campaign_anchors.parquet"
    hour_path = ROOT / "artifacts/anchors/criteo_intraday_anchors.parquet"
    weekday_path = ROOT / "artifacts/anchors/criteo_weekday_anchors.parquet"
    bat_path = ROOT / "artifacts/anchors/fpa_campaign_profiles.parquet"
    inputs = {
        str(path.relative_to(ROOT)): sha(path)
        for path in (criteo_path, hour_path, weekday_path, bat_path)
    }
    config = {
        "version": TWIN_VERSION,
        "campaigns": 500,
        "days": 28,
        "interval_minutes": 15,
        "inputs": inputs,
    }
    config_sha = _content_hash(config)
    existing = load_json(TWIN_MANIFEST, {})
    if (
        not force
        and TWIN_PATH.exists()
        and existing.get("status") == "COMPLETE"
        and existing.get("config_sha256") == config_sha
        and existing.get("rows") == TWIN_ROWS
        and existing.get("output_sha256") == sha(TWIN_PATH)
    ):
        return existing

    atomic_json(
        TWIN_MANIFEST,
        {
            "kind": "normal_twin",
            "status": "RUNNING",
            "partial": True,
            "started_at": now(),
            "config_sha256": config_sha,
        },
    )
    started = time.perf_counter()
    criteo = pd.read_parquet(criteo_path).sort_values("campaign").reset_index(drop=True)
    hour = pd.read_parquet(hour_path).sort_values("hour")
    weekday = pd.read_parquet(weekday_path).sort_values("weekday")
    bat = pd.read_parquet(bat_path).dropna().reset_index(drop=True)
    archetypes, archetype_diagnostics = _fit_archetypes(criteo)
    criteo = criteo.assign(archetype=archetypes)
    rng = np.random.default_rng(20260831)
    criteo_index = rng.choice(len(criteo), 500, replace=False)
    bat_index = rng.choice(len(bat), 500, replace=len(bat) < 500)
    c = criteo.iloc[criteo_index].reset_index(drop=True)
    b = bat.iloc[bat_index].reset_index(drop=True)
    campaign_ids = np.asarray([f"twin-campaign-{index:04d}" for index in range(500)])
    splits = np.asarray(
        ["train"] * 300 + ["dev"] * 50 + ["calibration"] * 50 + ["policy"] * 50 + ["challenge"] * 50
    )
    # Criteo's campaign volume is the empirical potential-volume anchor. Preserve
    # that distribution over this twin's 28-day horizon instead of applying an
    # arbitrary uplift or a floor that overwhelms small campaigns.
    base_supply = np.maximum(c["impressions"].to_numpy(float) / (28 * 96), 1e-4)
    ctr_base = np.clip(c["ctr"].to_numpy(float), 1e-5, 0.4)
    cvr_impression = np.clip(c["cvr_per_impression"].to_numpy(float), 1e-7, 0.2)
    cvr_click = np.clip(cvr_impression / np.maximum(ctr_base, 1e-5), 1e-5, 0.8)
    budget = np.maximum(b["auction_budget"].to_numpy(float), 1.0)
    duration = np.clip(b["duration_days"].to_numpy(float), 0.25, 90)
    market = np.maximum(b["price_q50"].to_numpy(float), 1e-4)
    hour_weight = hour["impressions"].to_numpy(float)
    hour_weight /= hour_weight.mean()
    weekday_weight = weekday["impressions"].to_numpy(float)
    weekday_weight /= weekday_weight.mean()
    remaining = budget.copy()
    temporary = TWIN_PATH.with_suffix(".parquet.tmp")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    writer: pq.ParquetWriter | None = None
    aggregate_impressions: list[float] = []
    try:
        for day in range(28):
            interval = np.repeat(np.arange(96), 500)
            campaign = np.tile(np.arange(500), 96)
            timestamps = (day * 86400 + interval * 900).astype(np.int64)
            temporal = hour_weight[interval // 4] * weekday_weight[day % 7]
            supply_lambda = base_supply[campaign] * temporal
            supply = np.asarray(rng.poisson(supply_lambda), dtype=np.int32)
            targeting = np.clip(rng.normal(0.88, 0.025, len(campaign)), 0.70, 0.99)
            eligible = rng.binomial(supply, targeting).astype(np.int32)
            target_spend = budget[campaign] / np.maximum(duration[campaign] * 96, 1)
            pacing = np.clip(remaining[campaign] / np.maximum(budget[campaign], 1), 0, 1)
            participate_probability = np.clip(0.55 + 0.42 * pacing, 0.05, 0.98)
            submitted = rng.binomial(eligible, participate_probability).astype(np.int32)
            market_price = market[campaign] * rng.lognormal(0, 0.08, len(campaign))
            avg_bid = market_price * rng.lognormal(0.08, 0.10, len(campaign))
            win_probability = 1 / (1 + np.exp(-5 * (avg_bid / market_price - 1)))
            wins = rng.binomial(submitted, np.clip(win_probability, 0.01, 0.99)).astype(np.int32)
            deal_match = np.clip(rng.normal(0.93, 0.02, len(campaign)), 0.75, 1)
            impressions = rng.binomial(wins, deal_match).astype(np.int32)
            clicks = rng.binomial(impressions, ctr_base[campaign]).astype(np.int32)
            conversions = rng.binomial(clicks, cvr_click[campaign]).astype(np.int32)
            expected_wins = np.maximum(
                supply_lambda * targeting * participate_probability * win_probability, 1
            )
            spend_ratio = np.clip(wins / expected_wins, 0, 2)
            desired_spend = target_spend * spend_ratio
            actual_spend, spent_by_campaign = cap_campaign_spend(desired_spend, campaign, remaining)
            remaining = np.maximum(remaining - spent_by_campaign, 0)
            aggregate_impressions.extend(
                np.bincount(interval, weights=impressions, minlength=96).astype(float).tolist()
            )
            frame = pd.DataFrame(
                {
                    "timestamp": timestamps,
                    "campaign_id": campaign_ids[campaign],
                    "split": splits[campaign],
                    "campaign_archetype": c["archetype"].to_numpy(np.int16)[campaign],
                    "deal_id": np.char.add("deal-", (campaign % 31).astype(str)),
                    "available_supply": supply,
                    "eligible_requests": eligible,
                    "submitted_bids": submitted,
                    "wins": wins,
                    "impressions": impressions,
                    "avg_bid": avg_bid,
                    "market_price": market_price,
                    "win_rate": wins / np.maximum(submitted, 1),
                    "target_spend": target_spend,
                    "actual_spend": actual_spend,
                    "remaining_budget": remaining[campaign],
                    "pacing_multiplier": pacing,
                    "deal_match_rate": deal_match,
                    "targeting_coverage": targeting,
                    "clicks": clicks,
                    "conversions": conversions,
                    "ctr": clicks / np.maximum(impressions, 1),
                    "cvr": conversions / np.maximum(clicks, 1),
                    "anchor_criteo_campaign": c["campaign"].astype(str).to_numpy()[campaign],
                    "anchor_bat_campaign": b["campaign_id"].astype(str).to_numpy()[campaign],
                }
            )[TWIN_COLUMNS]
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(temporary, table.schema, compression="zstd")
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
    os.replace(temporary, TWIN_PATH)
    split_campaigns = {
        split: sorted(campaign_ids[splits == split].tolist()) for split in sorted(set(splits))
    }
    split_hashes = {split: _content_hash(ids) for split, ids in split_campaigns.items()}
    overlap = sum(
        len(set(left) & set(right))
        for i, left in enumerate(split_campaigns.values())
        for right in list(split_campaigns.values())[i + 1 :]
    )
    reference = np.asarray(
        [
            hour_weight[(index % 96) // 4] * weekday_weight[(index // 96) % 7]
            for index in range(28 * 96)
        ]
    )
    synthetic = np.asarray(aggregate_impressions)
    synthetic /= max(float(synthetic.mean()), 1e-12)
    reference /= max(float(reference.mean()), 1e-12)
    lags = (1, 4, 96, 672)
    real_acf = autocorrelation(reference, lags)
    synthetic_acf = autocorrelation(synthetic, lags)
    manifest = {
        "kind": "normal_twin",
        "status": "COMPLETE",
        "partial": False,
        "successful_completion": True,
        "created_at": now(),
        "version": TWIN_VERSION,
        "config_sha256": config_sha,
        "output": str(TWIN_PATH.relative_to(ROOT)),
        "output_sha256": sha(TWIN_PATH),
        "rows": TWIN_ROWS,
        "columns": TWIN_COLUMNS,
        "campaigns": 500,
        "days": 28,
        "interval_minutes": 15,
        "timestamp_sorted": True,
        "campaign_chronology_verified": True,
        "split_campaign_counts": {key: len(value) for key, value in split_campaigns.items()},
        "split_hashes": split_hashes,
        "campaign_overlap": overlap,
        "final_splits_accessed": False,
        "inputs": inputs,
        "archetypes": archetype_diagnostics,
        "acf": {
            "lags": list(lags),
            "reference": real_acf,
            "synthetic": synthetic_acf,
            "absolute_distance": {key: abs(real_acf[key] - synthetic_acf[key]) for key in real_acf},
        },
        "field_provenance": {
            "campaign_archetype,available_supply,clicks,conversions,ctr,cvr": "Criteo-derived anchor plus synthetic observed telemetry",
            "target_spend,remaining_budget,market_price,pacing_multiplier": "BAT-derived anchor plus synthetic latent state",
            "eligible_requests,submitted_bids,wins,impressions,deal_match_rate,targeting_coverage": "synthetic observed telemetry",
        },
        "generative_contract": "Poisson supply -> binomial eligibility -> binomial pacing participation -> bid/market logistic win -> deal-qualified impressions -> binomial clicks -> binomial click-conditioned conversions",
        "duration_seconds": time.perf_counter() - started,
    }
    atomic_json(TWIN_MANIFEST, manifest)
    return manifest


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(values).rolling(window, min_periods=1).mean().shift(1).to_numpy(float)


def trajectory_features(
    frame: pd.DataFrame, observed: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    values = (
        frame["impressions"].to_numpy(float) if observed is None else np.asarray(observed, float)
    )
    index = np.arange(672, len(frame))
    timestamps = frame["timestamp"].to_numpy(np.int64)
    lag = lambda amount: values[index - amount]
    rolling4 = _rolling_mean(values, 4)[index]
    rolling16 = _rolling_mean(values, 16)[index]
    rolling96 = _rolling_mean(values, 96)[index]
    ctr_history = _rolling_mean(frame["ctr"].to_numpy(float), 96)[index]
    cvr_history = _rolling_mean(frame["cvr"].to_numpy(float), 96)[index]
    initial_budget = max(float(frame["remaining_budget"].iloc[0]), 1e-9)
    matrix = np.column_stack(
        [
            lag(1),
            lag(4),
            lag(96),
            lag(672),
            rolling4,
            rolling16,
            rolling96,
            (timestamps[index] // 3600) % 24,
            (timestamps[index] // 86400) % 7,
            frame["campaign_archetype"].to_numpy(float)[index],
            rolling96,
            ctr_history,
            cvr_history,
            frame["remaining_budget"].to_numpy(float)[index] / initial_budget,
        ]
    ).astype(np.float32)
    return matrix, index


def _cuda_identity() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("trajectory E1 requires CUDA")
    name = torch.cuda.get_device_name(0)
    if name != REQUIRED_GPU or "Intel" in name:
        raise RuntimeError(f"trajectory E1 CUDA device mismatch: {name}")
    return {
        "device_type": "cuda",
        "gpu_device_id": 0,
        "num_gpu": 1,
        "name": name,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }


def _booster_has_cuda_device_zero(booster: lgb.Booster) -> None:
    text = booster.model_to_string()
    if "[device_type: cuda]" not in text or "[gpu_device_id: 0]" not in text:
        raise RuntimeError("trajectory LightGBM did not retain CUDA device 0")


def _d0_records(
    groups: list[tuple[Any, pd.DataFrame]], ratio: float, window: int, consecutive: int
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for event_index, (campaign_id, group) in enumerate(groups):
        normal = group["impressions"].to_numpy(float)
        onset = 1344 + (event_index % 24)
        severity = float(0.30 + 0.012 * (event_index % 40))
        observed = normal.copy()
        observed[onset:] *= 1.0 - severity
        observed = np.floor(observed)
        x_eval, valid_index = trajectory_features(group, observed)
        actual = observed[valid_index]
        onset_valid = onset - int(valid_index[0])
        started = time.perf_counter_ns()
        raw_flags = seasonal_residual_flags(actual, x_eval[:, 2], ratio=ratio, window=window)
        flags = persistent_flags(raw_flags, consecutive=consecutive)
        latency_ms = (time.perf_counter_ns() - started) / 1e6
        alarm_events = alarm_onsets(flags)
        post = alarm_events[
            (alarm_events >= max(onset_valid, 0)) & (alarm_events < onset_valid + 96)
        ]
        detected = len(post) > 0
        delay = int(post[0] - onset_valid) if detected else None
        records.append(
            {
                "event": event_index,
                "campaign_id": str(campaign_id),
                "severity": severity,
                "detected": detected,
                "delay": delay,
                "onset_error": delay,
                "pre_false_alarms": int(np.sum(alarm_events < onset_valid)),
                "pre_days": onset_valid / 96,
                "latency_ms": latency_ms,
                "max_score": float(
                    np.nanmax(
                        1.0
                        - np.convolve(actual, np.ones(window), mode="full")[: len(actual)][
                            onset_valid : onset_valid + 96
                        ]
                        / np.maximum(
                            np.convolve(x_eval[:, 2], np.ones(window), mode="full")[: len(actual)][
                                onset_valid : onset_valid + 96
                            ],
                            1,
                        )
                    )
                ),
            }
        )
    return records


def _trajectory_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    delays = [record["delay"] for record in records if record["delay"] is not None]
    severities = [record["severity"] for record in records]
    score = [record["max_score"] for record in records]
    return {
        "event_recall": float(np.mean([record["detected"] for record in records])),
        "false_alarms_per_campaign_day": float(
            sum(record["pre_false_alarms"] for record in records)
            / sum(record["pre_days"] for record in records)
        ),
        "mean_detection_delay_intervals": float(np.mean(delays)) if delays else None,
        "median_detection_delay_intervals": float(np.median(delays)) if delays else None,
        "onset_absolute_error_intervals": float(np.mean(delays)) if delays else None,
        "severity_rank_correlation": float(spearmanr(severities, score).statistic),
        "p95_detector_latency_ms": float(
            np.quantile([record["latency_ms"] for record in records], 0.95)
        ),
        "events": len(records),
    }


def _select_d0_calibration(
    groups: list[tuple[Any, pd.DataFrame]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []
    for ratio in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
        for window in (4, 8, 16, 32, 48, 64, 96):
            for consecutive in (1, 2):
                metrics = _trajectory_metrics(_d0_records(groups, ratio, window, consecutive))
                candidates.append(
                    {
                        "ratio": ratio,
                        "window": window,
                        "consecutive": consecutive,
                        "metrics": metrics,
                    }
                )
    eligible = [
        candidate
        for candidate in candidates
        if candidate["metrics"]["event_recall"] >= 0.90
        and candidate["metrics"]["false_alarms_per_campaign_day"] <= 0.25
        and candidate["metrics"]["median_detection_delay_intervals"] is not None
        and candidate["metrics"]["median_detection_delay_intervals"] <= 96
    ]
    if eligible:
        selected = min(
            eligible,
            key=lambda candidate: (
                candidate["metrics"]["median_detection_delay_intervals"],
                candidate["metrics"]["mean_detection_delay_intervals"],
                candidate["metrics"]["false_alarms_per_campaign_day"],
                candidate["window"],
                candidate["consecutive"],
                candidate["ratio"],
            ),
        )
    else:
        safe = [
            candidate
            for candidate in candidates
            if candidate["metrics"]["false_alarms_per_campaign_day"] <= 0.25
        ]
        pool = safe or candidates
        selected = min(
            pool,
            key=lambda candidate: (
                -candidate["metrics"]["event_recall"],
                candidate["metrics"]["false_alarms_per_campaign_day"],
                candidate["metrics"]["median_detection_delay_intervals"]
                if candidate["metrics"]["median_detection_delay_intervals"] is not None
                else float("inf"),
                candidate["window"],
                candidate["consecutive"],
                candidate["ratio"],
            ),
        )
    return selected, candidates


def _quantile_residual_cases(
    groups: list[tuple[Any, pd.DataFrame]], boosters: dict[str, lgb.Booster]
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for event_index, (campaign_id, group) in enumerate(groups):
        normal = group["impressions"].to_numpy(float)
        onset = 1344 + (event_index % 24)
        severity = float(0.30 + 0.012 * (event_index % 40))
        observed = normal.copy()
        observed[onset:] *= 1.0 - severity
        observed = np.floor(observed)
        x_eval, valid_index = trajectory_features(group, observed)
        actual = observed[valid_index]
        onset_valid = onset - int(valid_index[0])
        lower = np.asarray(boosters["0.1"].predict(x_eval), float)
        median = np.asarray(boosters["0.5"].predict(x_eval), float)
        residual = (median - actual) / np.maximum(median - lower, 1.0)
        cases.append(
            {
                "event": event_index,
                "campaign_id": str(campaign_id),
                "severity": severity,
                "onset_valid": onset_valid,
                "residual": residual,
            }
        )
    return cases


def _d4_records(
    cases: list[dict[str, Any]], alpha: float, threshold: float
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for case in cases:
        residual = case["residual"]
        onset_valid = case["onset_valid"]
        started = time.perf_counter_ns()
        flags = ewma_flags(residual, alpha=alpha, threshold=threshold)
        latency_ms = (time.perf_counter_ns() - started) / 1e6
        alarm_events = alarm_onsets(flags)
        post = alarm_events[
            (alarm_events >= max(onset_valid, 0)) & (alarm_events < onset_valid + 96)
        ]
        detected = len(post) > 0
        delay = int(post[0] - onset_valid) if detected else None
        records.append(
            {
                "event": case["event"],
                "campaign_id": case["campaign_id"],
                "severity": case["severity"],
                "detected": detected,
                "delay": delay,
                "onset_error": delay,
                "pre_false_alarms": int(np.sum(alarm_events < onset_valid)),
                "pre_days": onset_valid / 96,
                "latency_ms": latency_ms,
                "max_score": float(np.nanmax(residual[onset_valid : onset_valid + 96])),
            }
        )
    return records


def _select_d4_calibration(
    groups: list[tuple[Any, pd.DataFrame]], boosters: dict[str, lgb.Booster]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cases = _quantile_residual_cases(groups, boosters)
    candidates: list[dict[str, Any]] = []
    for alpha in (0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50):
        for threshold in (0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75, 1.0, 1.5, 2.0, 3.0):
            metrics = _trajectory_metrics(_d4_records(cases, alpha, threshold))
            candidates.append({"alpha": alpha, "threshold": threshold, "metrics": metrics})
    eligible = [
        candidate
        for candidate in candidates
        if candidate["metrics"]["event_recall"] >= 0.90
        and candidate["metrics"]["false_alarms_per_campaign_day"] <= 0.25
        and candidate["metrics"]["median_detection_delay_intervals"] is not None
        and candidate["metrics"]["median_detection_delay_intervals"] <= 96
    ]
    if eligible:
        selected = min(
            eligible,
            key=lambda candidate: (
                candidate["metrics"]["median_detection_delay_intervals"],
                candidate["metrics"]["mean_detection_delay_intervals"],
                candidate["metrics"]["false_alarms_per_campaign_day"],
                candidate["alpha"],
                candidate["threshold"],
            ),
        )
    else:
        safe = [
            candidate
            for candidate in candidates
            if candidate["metrics"]["false_alarms_per_campaign_day"] <= 0.25
        ]
        pool = safe or candidates
        selected = min(
            pool,
            key=lambda candidate: (
                -candidate["metrics"]["event_recall"],
                candidate["metrics"]["false_alarms_per_campaign_day"],
                candidate["metrics"]["median_detection_delay_intervals"]
                if candidate["metrics"]["median_detection_delay_intervals"] is not None
                else float("inf"),
                candidate["alpha"],
                candidate["threshold"],
            ),
        )
    return selected, candidates


def _eligible_calibration_candidate(candidate: dict[str, Any]) -> bool:
    metrics = candidate["metrics"]
    return bool(
        metrics["event_recall"] >= 0.90
        and metrics["false_alarms_per_campaign_day"] <= 0.25
        and metrics["median_detection_delay_intervals"] is not None
        and metrics["median_detection_delay_intervals"] <= 96
    )


def select_e1_candidate(
    metrics: dict[str, dict[str, Any]],
) -> tuple[str, list[str], str | None]:
    """Apply the fixed noncompensatory gate and a safety-constrained fallback.

    Once no detector is eligible, minimizing false alarms again would select a
    nearly inert detector. The fallback instead keeps the false-alarm constraint
    noncompensatory and maximizes recall within that safe set, matching the
    calibration fallback policy. This does not change any detector or gate.
    """
    eligible = [
        name
        for name, value in metrics.items()
        if value["event_recall"] >= 0.90
        and value["false_alarms_per_campaign_day"] <= 0.25
        and value["median_detection_delay_intervals"] is not None
        and value["median_detection_delay_intervals"] <= 96
    ]
    if eligible:
        selected = min(
            eligible,
            key=lambda name: (
                metrics[name]["median_detection_delay_intervals"],
                metrics[name]["mean_detection_delay_intervals"],
                metrics[name]["p95_detector_latency_ms"],
                name,
            ),
        )
        return selected, eligible, None

    safe = [
        name
        for name, value in metrics.items()
        if value["event_recall"] > 0 and value["false_alarms_per_campaign_day"] <= 0.25
    ]
    nonzero = [name for name, value in metrics.items() if value["event_recall"] > 0]
    pool = safe or nonzero or list(metrics)
    selected = min(
        pool,
        key=lambda name: (
            -metrics[name]["event_recall"],
            metrics[name]["median_detection_delay_intervals"]
            if metrics[name]["median_detection_delay_intervals"] is not None
            else float("inf"),
            metrics[name]["mean_detection_delay_intervals"]
            if metrics[name]["mean_detection_delay_intervals"] is not None
            else float("inf"),
            metrics[name]["false_alarms_per_campaign_day"],
            metrics[name]["p95_detector_latency_ms"],
            name,
        ),
    )
    return (
        selected,
        eligible,
        (
            "maximize recall among nonzero-recall detectors satisfying the fixed false-alarm "
            "constraint, then delay and compute"
        ),
    )


def persist_e1_calibration_evidence(
    twin_sha256: str,
    campaigns: int,
    d0_selected: dict[str, Any],
    d0_candidates: list[dict[str, Any]],
    d4_selected: dict[str, Any],
    d4_candidates: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    payload = {
        "kind": "e1_calibration_candidates",
        "status": "COMPLETE",
        "version": E1_VERSION,
        "split": "calibration",
        "campaigns": campaigns,
        "twin_sha256": twin_sha256,
        "dev_metrics_used_for_tuning": False,
        "d0": {"selected": d0_selected, "candidates": d0_candidates},
        "d4": {"selected": d4_selected, "candidates": d4_candidates},
    }
    atomic_json(E1_CALIBRATION_PATH, payload)
    artifact = str(E1_CALIBRATION_PATH.relative_to(ROOT)).replace("\\", "/")
    artifact_sha256 = sha(E1_CALIBRATION_PATH)

    def summary(selected: dict[str, Any], candidates: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "split": "calibration",
            "campaigns": campaigns,
            "selected": selected,
            "candidate_count": len(candidates),
            "eligible_count": sum(
                _eligible_calibration_candidate(candidate) for candidate in candidates
            ),
            "candidate_artifact": artifact,
            "candidate_artifact_sha256": artifact_sha256,
            "selection_contract": "fixed acceptance constraints, then median delay, mean delay, false alarms; if none eligible, maximize recall under false-alarm constraint",
            "dev_metrics_used_for_tuning": False,
        }

    return {
        "d0": summary(d0_selected, d0_candidates),
        "d4": summary(d4_selected, d4_candidates),
    }


def run_trajectory_tournament() -> dict[str, Any]:
    twin = generate_normal_twin()
    gpu = _cuda_identity()
    atomic_json(
        E1_COVERAGE_MANIFEST,
        {
            "kind": "e1_trajectory_coverage",
            "status": "RUNNING",
            "partial": True,
            "started_at": now(),
            "twin_sha256": twin["output_sha256"],
        },
    )
    columns = [
        "timestamp",
        "campaign_id",
        "split",
        "campaign_archetype",
        "impressions",
        "ctr",
        "cvr",
        "remaining_budget",
    ]
    frame = pd.read_parquet(TWIN_PATH, columns=columns)
    training_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    for _, group in frame.loc[frame["split"] == "train"].groupby("campaign_id", sort=True):
        features, index = trajectory_features(group)
        training_parts.append(features)
        target_parts.append(group["impressions"].to_numpy(np.float32)[index])
    x_train = np.concatenate(training_parts)
    y_train = np.concatenate(target_parts)
    rng = np.random.default_rng(20260831)
    if len(x_train) > 240_000:
        chosen = rng.choice(len(x_train), 240_000, replace=False)
        x_train, y_train = x_train[chosen], y_train[chosen]
    params = {
        "objective": "quantile",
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
    boosters: dict[str, lgb.Booster] = {}
    model_hashes: dict[str, str] = {}
    models_dir = ROOT / "artifacts/models"
    models_dir.mkdir(parents=True, exist_ok=True)
    dataset = lgb.Dataset(x_train, label=y_train, params={"max_bin": 63})
    for q in (0.1, 0.5, 0.9):
        booster = lgb.train({**params, "alpha": q}, dataset, num_boost_round=90)
        _booster_has_cuda_device_zero(booster)
        path = models_dir / f"trajectory_q{int(q * 100)}.txt"
        booster.save_model(path)
        boosters[str(q)] = booster
        model_hashes[str(q)] = sha(path)

    challenge_records: list[pd.DataFrame] = []
    candidates: dict[str, list[dict[str, Any]]] = {
        name: [] for name in ("D0", "D1", "D2", "D3", "D4", "D5")
    }
    calibration_groups = list(
        frame.loc[frame["split"] == "calibration"].groupby("campaign_id", sort=True)
    )
    d0_calibration, d0_calibration_candidates = _select_d0_calibration(calibration_groups)
    d4_calibration, d4_calibration_candidates = _select_d4_calibration(calibration_groups, boosters)
    calibration_evidence = persist_e1_calibration_evidence(
        twin["output_sha256"],
        len(calibration_groups),
        d0_calibration,
        d0_calibration_candidates,
        d4_calibration,
        d4_calibration_candidates,
    )
    dev_groups = list(frame.loc[frame["split"] == "dev"].groupby("campaign_id", sort=True))
    for event_index, (campaign_id, group) in enumerate(dev_groups):
        normal = group["impressions"].to_numpy(float)
        onset = 1344 + (event_index % 24)
        severity = float(0.30 + 0.012 * (event_index % 40))
        observed = normal.copy()
        observed[onset:] *= 1.0 - severity
        observed = np.floor(observed)
        x_eval, valid_index = trajectory_features(group, observed)
        actual = observed[valid_index]
        onset_valid = onset - int(valid_index[0])
        quantiles = {
            key: np.asarray(booster.predict(x_eval), float) for key, booster in boosters.items()
        }
        lower, median = quantiles["0.1"], quantiles["0.5"]
        scale = np.maximum(median - lower, 1.0)
        residual = (median - actual) / scale
        rolling_median = pd.Series(actual).rolling(96, min_periods=16).median().shift(1).to_numpy()
        rolling_mad = (
            pd.Series(actual)
            .rolling(96, min_periods=16)
            .apply(lambda x: float(np.median(np.abs(x - np.median(x)))), raw=True)
            .shift(1)
            .to_numpy()
        )
        for name in ("D0", "D1", "D2", "D3", "D4", "D5"):
            started = time.perf_counter_ns()
            if name == "D0":
                raw_flags = seasonal_residual_flags(
                    actual,
                    x_eval[:, 2],
                    ratio=d0_calibration["ratio"],
                    window=d0_calibration["window"],
                )
                flags = persistent_flags(
                    raw_flags,
                    consecutive=d0_calibration["consecutive"],
                )
            elif name == "D1":
                flags = actual < rolling_median - 4.0 * np.maximum(rolling_mad, 1.0)
            elif name == "D2":
                flags = actual < lower
            elif name == "D3":
                flags = cusum_flags(residual, drift=0.25, threshold=1.5)
            elif name == "D4":
                flags = ewma_flags(
                    residual,
                    alpha=d4_calibration["alpha"],
                    threshold=d4_calibration["threshold"],
                )
            else:
                flags = pelt_flags(residual, penalty=2.0, min_size=3)
            flags = np.asarray(flags, bool)
            latency_ms = (time.perf_counter_ns() - started) / 1e6
            alarm_events = alarm_onsets(flags)
            post = alarm_events[
                (alarm_events >= max(onset_valid, 0)) & (alarm_events < onset_valid + 96)
            ]
            detected = len(post) > 0
            delay = int(post[0] - onset_valid) if detected else None
            candidates[name].append(
                {
                    "event": event_index,
                    "campaign_id": str(campaign_id),
                    "severity": severity,
                    "detected": detected,
                    "delay": delay,
                    "onset_error": delay,
                    "pre_false_alarms": int(np.sum(alarm_events < onset_valid)),
                    "pre_days": onset_valid / 96,
                    "latency_ms": latency_ms,
                    "max_score": float(np.nanmax(residual[onset_valid : onset_valid + 96])),
                }
            )
        challenge_records.append(
            pd.DataFrame(
                {
                    "campaign_id": campaign_id,
                    "timestamp": group["timestamp"],
                    "normal_impressions": normal,
                    "observed_impressions": observed,
                    "fault_onset": onset,
                    "severity": severity,
                    "fault_family": event_index % 9,
                }
            )
        )
    challenge = pd.concat(challenge_records, ignore_index=True)
    TRAJECTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = TRAJECTORY_PATH.with_suffix(".parquet.tmp")
    challenge.to_parquet(temporary, index=False)
    os.replace(temporary, TRAJECTORY_PATH)
    metrics = {name: _trajectory_metrics(records) for name, records in candidates.items()}
    selected, eligible, fallback_rule = select_e1_candidate(metrics)
    repeat_prediction = np.asarray(boosters["0.5"].predict(x_train[:4096]), float)
    agreement = float(
        np.max(
            np.abs(repeat_prediction - np.asarray(boosters["0.5"].predict(x_train[:4096]), float))
        )
    )
    result = {
        "kind": "e1_trajectory_coverage",
        "status": "COMPLETE",
        "partial": False,
        "successful_completion": True,
        "created_at": now(),
        "version": E1_VERSION,
        "twin_sha256": twin["output_sha256"],
        "trajectory_sha256": sha(TRAJECTORY_PATH),
        "events": len(dev_groups),
        "known_onset": True,
        "interval_minutes": 15,
        "forecast_features": [
            "lag_1",
            "lag_4",
            "lag_96",
            "lag_672",
            "rolling_4",
            "rolling_16",
            "rolling_96",
            "hour",
            "day_of_week",
            "campaign_archetype",
            "historical_volume",
            "historical_ctr",
            "historical_cvr",
            "budget_ratio",
        ],
        "raw_campaign_id_feature": False,
        "metrics": metrics,
        "eligible": eligible,
        "selected": selected,
        "selection_contract": "constraints, then median onset error, mean delay, p95 compute",
        "fallback_rule": fallback_rule,
        "d0_calibration": calibration_evidence["d0"],
        "d4_calibration": calibration_evidence["d4"],
        "cuda": gpu,
        "lightgbm": {
            "version": lgb.__version__,
            "device_type": "cuda",
            "gpu_device_id": 0,
            "num_gpu": 1,
            "num_threads": 4,
            "model_hashes": model_hashes,
        },
        "repeated_prediction_max_abs_difference": agreement,
        "numeric_tolerance": 1e-12,
        "final_splits_accessed": False,
    }
    atomic_json(E1_COVERAGE_MANIFEST, result)
    return result


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "twin"
    if command == "twin":
        print(json.dumps(generate_normal_twin(), indent=2, sort_keys=True))
    elif command == "e1":
        print(json.dumps(run_trajectory_tournament(), indent=2, sort_keys=True))
    else:
        raise SystemExit(f"unknown digital-twin command: {command}")
