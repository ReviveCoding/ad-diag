from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Protocol

from pydantic import BaseModel, Field


class AtomicCause(str, Enum):
    BUDGET_EXHAUSTION = "BUDGET_EXHAUSTION"
    PACING_THROTTLE = "PACING_THROTTLE"
    UNDER_BIDDING = "UNDER_BIDDING"
    COMPETITION_SHOCK = "COMPETITION_SHOCK"
    SUPPLY_COLLAPSE = "SUPPLY_COLLAPSE"
    DEAL_ELIGIBILITY_FAILURE = "DEAL_ELIGIBILITY_FAILURE"
    TARGETING_RESTRICTION = "TARGETING_RESTRICTION"
    PERFORMANCE_REGIME_SHIFT = "PERFORMANCE_REGIME_SHIFT"
    TELEMETRY_CORRUPTION = "TELEMETRY_CORRUPTION"


class RemediationAction(str, Enum):
    NO_ACTION = "NO_ACTION"
    ESCALATE_BUDGET = "ESCALATE_BUDGET"
    RESET_PACING = "RESET_PACING"
    INCREASE_BID_BOUNDED = "INCREASE_BID_BOUNDED"
    ADAPT_AUCTION_STRATEGY = "ADAPT_AUCTION_STRATEGY"
    SHIFT_SUPPLY = "SHIFT_SUPPLY"
    REPAIR_DEAL = "REPAIR_DEAL"
    RELAX_TARGETING_BOUNDED = "RELAX_TARGETING_BOUNDED"
    ESCALATE_PERFORMANCE_MODEL = "ESCALATE_PERFORMANCE_MODEL"
    MONITOR_OR_ESCALATE_DATA_QUALITY = "MONITOR_OR_ESCALATE_DATA_QUALITY"


class Decision(str, Enum):
    DIAGNOSE = "DIAGNOSE"
    ESCALATE = "ESCALATE"
    ABSTAIN = "ABSTAIN"


class DetectionResult(BaseModel):
    incident_id: str
    is_anomaly: bool
    estimated_onset: datetime
    affected_metrics: list[str]
    direction: str
    severity: float
    detector_score: float
    evidence_ids: list[str]


class IncidentContext(BaseModel):
    incident_id: str
    campaign_id: str
    split: str
    incident_time: datetime
    detection: DetectionResult
    telemetry_refs: list[str] = Field(default_factory=list)
    allowed_tool_context: dict[str, Any] = Field(default_factory=dict)


class Diagnosis(BaseModel):
    incident_id: str
    causes: list[AtomicCause] = Field(max_length=2)
    cause_probabilities: dict[str, float]
    decision: Decision
    actions: list[RemediationAction] = Field(max_length=2)
    confidence: float = Field(ge=0, le=1)
    evidence_ids: list[str] = Field(default_factory=list)
    counter_evidence_ids: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    tool_calls: int = Field(default=0, ge=0, le=8)
    llm_calls: int = Field(default=0, ge=0, le=5)
    generated_tokens: int = Field(default=0, ge=0, le=2048)
    latency_ms: float = Field(ge=0)
    model_or_policy_id: str


class ReplayOutcome(BaseModel):
    incident_id: str
    policy_id: str
    delivered_impressions: float
    target_impressions: float
    delivery_completion: float
    recovered_delivery: float
    wrong_action_harm: float
    human_escalated: bool
    human_resolution_delay: float
    tool_cost_proxy: float
    metadata: dict[str, Any]


class Detector(Protocol):
    def detect(self, context: IncidentContext) -> DetectionResult: ...


class RCAEstimator(Protocol):
    def diagnose(self, context: IncidentContext) -> Diagnosis: ...


class DiagnosticPolicy(Protocol):
    def diagnose(self, context: IncidentContext) -> Diagnosis: ...


class RecoveryPolicy(Protocol):
    def replay(self, context: IncidentContext, diagnosis: Diagnosis) -> ReplayOutcome: ...


class Simulator(Protocol):
    def generate(self, profile: str) -> list[dict[str, Any]]: ...
