from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ad_diag.schemas.core import AtomicCause, RemediationAction

ACTIONS = {
    AtomicCause.BUDGET_EXHAUSTION: RemediationAction.ESCALATE_BUDGET,
    AtomicCause.PACING_THROTTLE: RemediationAction.RESET_PACING,
    AtomicCause.UNDER_BIDDING: RemediationAction.INCREASE_BID_BOUNDED,
    AtomicCause.COMPETITION_SHOCK: RemediationAction.ADAPT_AUCTION_STRATEGY,
    AtomicCause.SUPPLY_COLLAPSE: RemediationAction.SHIFT_SUPPLY,
    AtomicCause.DEAL_ELIGIBILITY_FAILURE: RemediationAction.REPAIR_DEAL,
    AtomicCause.TARGETING_RESTRICTION: RemediationAction.RELAX_TARGETING_BOUNDED,
    AtomicCause.PERFORMANCE_REGIME_SHIFT: RemediationAction.ESCALATE_PERFORMANCE_MODEL,
    AtomicCause.TELEMETRY_CORRUPTION: RemediationAction.MONITOR_OR_ESCALATE_DATA_QUALITY,
}
CAUSES = list(AtomicCause)
ROLE_COUNTS = {
    "full": {
        "train": 2400,
        "dev": 900,
        "calibration": 600,
        "policy": 600,
        "final_iid": 750,
        "final_ood": 750,
    },
    "standard": {
        "train": 1200,
        "dev": 450,
        "calibration": 300,
        "policy": 300,
        "final_iid": 375,
        "final_ood": 375,
    },
    "smoke": {
        "train": 160,
        "dev": 60,
        "calibration": 40,
        "policy": 40,
        "final_iid": 50,
        "final_ood": 50,
    },
}
CAMPAIGN_COUNTS = {
    "train": 180,
    "dev": 70,
    "calibration": 50,
    "policy": 50,
    "final_iid": 75,
    "final_ood": 75,
}
FEATURE_NAMES = [
    "supply_drop",
    "pacing_drop",
    "bid_gap",
    "market_price_up",
    "deal_match_drop",
    "targeting_drop",
    "budget_ratio_low",
    "performance_drop",
    "telemetry_missing",
    "spend_ratio",
    "win_rate_drop",
    "eligible_ratio_drop",
    "ctr_drop",
    "cvr_drop",
    "volume_cv",
    "budget_log",
    "duration_days",
    "auction_count_log",
    "archetype",
]


def _seed(identifier: str) -> int:
    return int(hashlib.sha256(identifier.encode()).hexdigest()[:16], 16) % (2**32)


def _bat_anchors(path: Path | None) -> dict[str, np.ndarray]:
    if path is None or not path.exists():
        return {"budget": np.array([100.0, 500.0, 2000.0]), "duration": np.array([3.0, 7.0, 14.0])}
    import pandas as pd

    bat = pd.read_csv(path, usecols=["auction_budget", "campaign_start", "campaign_end"])
    duration = np.maximum((bat["campaign_end"] - bat["campaign_start"]) / 86400.0, 0.25)
    return {
        "budget": bat["auction_budget"].clip(lower=1).to_numpy(),
        "duration": duration.to_numpy(),
    }


def _criteo_anchors(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    import pandas as pd

    campaign = pd.read_parquet(path / "criteo_campaign_anchors.parquet")
    intraday = pd.read_parquet(path / "criteo_intraday_anchors.parquet").set_index("hour")
    weekday = pd.read_parquet(path / "criteo_weekday_anchors.parquet").set_index("weekday")
    intraday_weight = intraday["impressions"] / intraday["impressions"].mean()
    weekday_weight = weekday["impressions"] / weekday["impressions"].mean()
    return {"campaign": campaign, "intraday": intraday_weight, "weekday": weekday_weight}


def generate_incidents(
    profile: str,
    n: int | None = None,
    bat_campaigns: Path | None = None,
    criteo_anchor_dir: Path | None = None,
    roles: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    if profile not in ROLE_COUNTS:
        raise ValueError(f"unknown profile {profile}")
    selected_roles = tuple(ROLE_COUNTS[profile]) if roles is None else roles
    unknown_roles = set(selected_roles) - set(ROLE_COUNTS[profile])
    if unknown_roles:
        raise ValueError(f"unknown roles for {profile}: {sorted(unknown_roles)}")
    rng = np.random.default_rng(_seed("ad-diag-incidents-" + profile))
    anchors = _bat_anchors(bat_campaigns)
    criteo = _criteo_anchors(criteo_anchor_dir)
    result: list[dict[str, Any]] = []
    campaign_offset = 0
    scale = 1.0 if profile == "full" else (0.5 if profile == "standard" else 0.1)
    for role in selected_roles:
        count = ROLE_COUNTS[profile][role]
        campaign_count = (
            CAMPAIGN_COUNTS[role]
            if profile == "full"
            else max(2, round(CAMPAIGN_COUNTS[role] * scale))
        )
        campaigns = [f"{role}-campaign-{campaign_offset + i:04d}" for i in range(campaign_count)]
        role_offset = campaign_offset
        campaign_offset += campaign_count
        for j in range(count):
            incident_id = f"{role}-{j:04d}"
            primary_index = (j * 7 + campaign_offset) % len(CAUSES)
            causes = [CAUSES[primary_index]]
            compound = role in {"dev", "policy", "final_iid", "final_ood"} and j % 4 == 0
            if compound:
                second_index = (primary_index + 2 + (j % 5)) % len(CAUSES)
                if second_index == primary_index:
                    second_index = (second_index + 1) % len(CAUSES)
                causes.append(CAUSES[second_index])
            ood = role == "final_ood" or (role in {"dev", "policy"} and j % 7 == 0)
            severity = float(rng.uniform(0.55, 0.90) if not ood else rng.uniform(0.91, 1.25))
            features = {
                name: float(np.clip(rng.normal(0.15, 0.08), 0, 1.5)) for name in FEATURE_NAMES[:14]
            }
            budget = float(rng.choice(anchors["budget"]))
            duration = float(rng.choice(anchors["duration"]))
            source_anchor: dict[str, Any] | None = None
            if criteo is not None:
                source = criteo["campaign"].iloc[
                    (role_offset + j % campaign_count) % len(criteo["campaign"])
                ]
                volume = float(source["impressions"])
                ctr = float(source["ctr"])
                cvr = float(source["cvr_per_impression"])
                mean_cost = float(source["mean_cost"])
                volume_rank = float(np.log1p(volume))
                archetype = int((volume_rank * 3 + ctr * 1000 + cvr * 10000) % 6)
                source_anchor = {
                    "source": "criteo",
                    "campaign": str(source["campaign"]),
                    "impressions": volume,
                    "ctr": ctr,
                    "cvr": cvr,
                    "mean_cost": mean_cost,
                }
            else:
                volume, ctr, cvr, mean_cost, archetype = 1000.0, 0.01, 0.001, 0.1, j % 6
            features.update(
                {
                    "volume_cv": float(np.clip(np.log1p(volume) / 20.0, 0.05, 2.0)),
                    "budget_log": float(np.log1p(budget)),
                    "duration_days": duration,
                    "auction_count_log": float(rng.uniform(4.0, 13.0)),
                    "archetype": float(archetype),
                }
            )
            keys = {
                AtomicCause.BUDGET_EXHAUSTION: "budget_ratio_low",
                AtomicCause.PACING_THROTTLE: "pacing_drop",
                AtomicCause.UNDER_BIDDING: "bid_gap",
                AtomicCause.COMPETITION_SHOCK: "market_price_up",
                AtomicCause.SUPPLY_COLLAPSE: "supply_drop",
                AtomicCause.DEAL_ELIGIBILITY_FAILURE: "deal_match_drop",
                AtomicCause.TARGETING_RESTRICTION: "targeting_drop",
                AtomicCause.PERFORMANCE_REGIME_SHIFT: "performance_drop",
                AtomicCause.TELEMETRY_CORRUPTION: "telemetry_missing",
            }
            for cause in causes:
                features[keys[cause]] = severity
                if cause == AtomicCause.COMPETITION_SHOCK:
                    features["win_rate_drop"] = severity * 0.85
                if cause == AtomicCause.TARGETING_RESTRICTION:
                    features["eligible_ratio_drop"] = severity * 0.9
                if cause == AtomicCause.PERFORMANCE_REGIME_SHIFT:
                    features["ctr_drop"] = severity * 0.8
                    features["cvr_drop"] = severity * 0.7
            observed_drop = float(
                np.clip(0.18 + 0.22 * severity * len(causes) + rng.normal(0, 0.025), 0.12, 0.8)
            )
            incident_time = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(
                minutes=15 * (j % (28 * 96))
            )
            hour = incident_time.hour
            weekday = (j % (28 * 96)) // 96 % 7
            time_weight = 1.0
            if criteo is not None:
                time_weight = float(criteo["intraday"].loc[hour] * criteo["weekday"].loc[weekday])
            result.append(
                {
                    "incident_id": incident_id,
                    "campaign_id": campaigns[j % campaign_count],
                    "split": role,
                    "incident_time": incident_time.isoformat(),
                    "causes": [x.value for x in causes],
                    "features": features,
                    "crn_seed": _seed("crn-" + incident_id),
                    "reviewer_seed": _seed("reviewer-" + incident_id),
                    "oracle_action": [ACTIONS[x].value for x in causes],
                    "ood": ood,
                    "severity": severity,
                    "expected_delivery": float((1000 + 500 * rng.random()) * time_weight),
                    "observed_drop": observed_drop,
                    "fault_parameters": {"severity": severity},
                    "public_anchor": source_anchor,
                }
            )
    if n is not None and n != len(result):
        raise ValueError(f"profile {profile} requires {len(result)} incidents, got request {n}")
    return result


def replay(
    incident: dict[str, Any], actions: list[str], policy_id: str, human_correct: bool = False
) -> dict[str, Any]:
    rng = np.random.default_rng(int(incident["crn_seed"]))
    expected = float(incident["expected_delivery"])
    noise = float(rng.normal(0, expected * 0.006))
    no_action = expected * (1 - float(incident["observed_drop"])) + noise
    gap = expected - no_action
    oracle_actions = set(incident["oracle_action"])
    supplied = set(actions) if not human_correct else oracle_actions
    overlap = len(supplied & oracle_actions) / max(1, len(oracle_actions))
    incompatible = len(supplied - oracle_actions - {RemediationAction.NO_ACTION.value})
    recovered_fraction = 0.92 * overlap - 0.18 * incompatible
    delivery = no_action + gap * recovered_fraction
    return {
        "incident_id": incident["incident_id"],
        "campaign_id": incident["campaign_id"],
        "policy_id": policy_id,
        "no_action": no_action,
        "oracle": expected,
        "delivery": delivery,
        "target_impressions": expected,
        "recovered_delivery": delivery - no_action,
        "residual_gap": expected - delivery,
        "recovery_ratio": (delivery - no_action) / gap,
        "denominator": gap,
        "harm": max(0.0, 0.18 * incompatible),
        "critical_wrong_action": incompatible > 0 and recovered_fraction < 0,
        "crn_seed": incident["crn_seed"],
    }
