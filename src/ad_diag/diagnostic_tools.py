from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

from ad_diag.agents.runtime import SIGNAL_CAUSE


@dataclass(frozen=True)
class ToolEvidence:
    evidence_id: str
    tool: str
    values: dict[str, float | str | list[str]]
    units: dict[str, str]
    time_window: str
    source_identity: str
    missingness: dict[str, bool]
    confidence_interval: dict[str, list[float]] | None = None


TOOL_SIGNALS: dict[str, tuple[str, ...]] = {
    "get_budget_state": ("budget_ratio_low", "spend_ratio"),
    "get_delivery_curve": ("pacing_drop", "supply_drop"),
    "get_pacing_multiplier": ("pacing_drop",),
    "compare_target_actual_spend": ("spend_ratio", "budget_ratio_low"),
    "forecast_end_of_day_delivery": ("pacing_drop", "supply_drop"),
    "get_bid_distribution": ("bid_gap",),
    "get_market_price_distribution": ("market_price_up",),
    "get_win_rate": ("win_rate_drop", "market_price_up"),
    "get_bid_market_gap": ("bid_gap", "market_price_up"),
    "compare_pre_post_onset": ("bid_gap", "market_price_up", "win_rate_drop"),
    "get_available_supply": ("supply_drop",),
    "get_eligible_requests": ("eligible_ratio_drop", "targeting_drop"),
    "get_inventory_mix_or_surrogate": ("supply_drop", "targeting_drop"),
    "get_targeting_coverage": ("targeting_drop", "eligible_ratio_drop"),
    "get_active_deals_or_surrogate": ("deal_match_drop",),
    "get_deal_match_rate": ("deal_match_drop",),
    "get_deal_eligibility": ("deal_match_drop", "targeting_drop"),
    "get_supply_by_deal": ("deal_match_drop", "supply_drop"),
    "retrieve_runbook": ("performance_drop", "telemetry_missing"),
    "retrieve_incidents": ("performance_drop", "telemetry_missing"),
    "retrieve_failure_signatures": ("performance_drop", "telemetry_missing"),
    "retrieve_engineering_changes": ("telemetry_missing",),
}

SPECIALIST_PRIVILEGES = {
    "pacing": frozenset(
        {
            "get_budget_state",
            "get_delivery_curve",
            "get_pacing_multiplier",
            "compare_target_actual_spend",
            "forecast_end_of_day_delivery",
        }
    ),
    "auction": frozenset(
        {
            "get_bid_distribution",
            "get_market_price_distribution",
            "get_win_rate",
            "get_bid_market_gap",
            "compare_pre_post_onset",
        }
    ),
    "supply": frozenset(
        {
            "get_available_supply",
            "get_eligible_requests",
            "get_inventory_mix_or_surrogate",
            "get_targeting_coverage",
        }
    ),
    "deal": frozenset(
        {
            "get_active_deals_or_surrogate",
            "get_deal_match_rate",
            "get_deal_eligibility",
            "get_supply_by_deal",
        }
    ),
}

DEFAULT_PARITY_PLAN = (
    "get_budget_state",
    "get_bid_market_gap",
    "get_eligible_requests",
    "get_deal_match_rate",
)


def registry_sha256() -> str:
    return hashlib.sha256(
        json.dumps(
            {key: list(value) for key, value in sorted(TOOL_SIGNALS.items())},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def execute_tool(name: str, incident: dict[str, Any]) -> dict[str, Any]:
    if name not in TOOL_SIGNALS:
        raise KeyError(f"unknown diagnostic tool: {name}")
    features = incident["features"]
    signal_names = TOOL_SIGNALS[name]
    values: dict[str, float | str | list[str]] = {
        signal: float(features[signal])
        for signal in signal_names
        if signal in features and features[signal] is not None
    }
    missingness = {signal: signal not in values for signal in signal_names}
    time_window = "oracle onset -2h/+2h development window"
    source_identity = "ad-diag incident evidence bundle v2"
    identity = {
        "incident_id": str(incident["incident_id"]),
        "tool": name,
        "values": values,
        "time_window": time_window,
        "source": source_identity,
    }
    evidence_id = (
        f"tool-{hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]}"
    )
    confidence = {
        signal: [max(0.0, float(value) - 0.05), min(1.5, float(value) + 0.05)]
        for signal, value in values.items()
        if isinstance(value, (int, float))
    }
    evidence = ToolEvidence(
        evidence_id=evidence_id,
        tool=name,
        values=values,
        units={signal: "normalized_fraction" for signal in values},
        time_window=time_window,
        source_identity=source_identity,
        missingness=missingness,
        confidence_interval=confidence,
    )
    return asdict(evidence)


def tool_supported_causes(evidence: dict[str, Any], threshold: float = 0.5) -> set[str]:
    values = evidence["values"]
    return {
        SIGNAL_CAUSE[signal]
        for signal, value in values.items()
        if signal in SIGNAL_CAUSE and isinstance(value, (int, float)) and float(value) >= threshold
    }


def execute_parity_plan(incident: dict[str, Any], candidate: str) -> list[dict[str, Any]]:
    if candidate not in {"B3", "B4"}:
        raise ValueError(f"tool parity is defined only for B3/B4, got {candidate}")
    traces = []
    for tool in DEFAULT_PARITY_PLAN:
        if candidate == "B4" and not any(
            tool in allowed for allowed in SPECIALIST_PRIVILEGES.values()
        ):
            raise RuntimeError(f"B4 lacks a specialist privilege for {tool}")
        traces.append(execute_tool(tool, incident))
    return traces
