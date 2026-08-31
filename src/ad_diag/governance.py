from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

FORBIDDEN_FEATURE_TOKENS = {
    "cause",
    "fault",
    "oracle",
    "future",
    "final_label",
    "resolution",
    "campaign_id",
}


def validate_feature_names(names: list[str]) -> None:
    leaking = sorted(
        name for name in names if any(token in name.lower() for token in FORBIDDEN_FEATURE_TOKENS)
    )
    if leaking:
        raise ValueError(f"forbidden model features: {leaking}")


def assert_campaign_disjoint(rows: list[dict[str, Any]]) -> None:
    by_split: dict[str, set[str]] = {}
    for row in rows:
        by_split.setdefault(str(row["split"]), set()).add(str(row["campaign_id"]))
    names = list(by_split)
    overlap = {
        f"{a}:{b}": sorted(by_split[a] & by_split[b])
        for i, a in enumerate(names)
        for b in names[i + 1 :]
        if by_split[a] & by_split[b]
    }
    if overlap:
        raise ValueError(f"campaign overlap: {overlap}")


def temporal_filter(items: list[dict[str, Any]], incident_time: datetime) -> list[dict[str, Any]]:
    visible = []
    for item in items:
        resolution_time = datetime.fromisoformat(str(item["resolution_time"]))
        valid_from = datetime.fromisoformat(str(item["valid_from"]))
        valid_to = datetime.fromisoformat(str(item["valid_to"])) if item.get("valid_to") else None
        if (
            resolution_time < incident_time
            and valid_from <= incident_time
            and (valid_to is None or incident_time < valid_to)
        ):
            visible.append(item)
    return visible


def stable_review_allocation(
    scores: list[float], incident_ids: list[str], capacity: float
) -> set[int]:
    count = int(len(scores) * capacity)
    ranked = sorted(range(len(scores)), key=lambda index: (scores[index], incident_ids[index]))
    return set(ranked[:count])


@dataclass
class ResourceBudget:
    max_tool_calls: int = 8
    max_llm_calls: int = 5
    max_generated_tokens: int = 2048
    tool_calls: int = 0
    llm_calls: int = 0
    generated_tokens: int = 0

    def consume_tool(self) -> None:
        self.tool_calls += 1
        if self.tool_calls > self.max_tool_calls:
            raise RuntimeError("tool budget exhausted")

    def consume_llm(self, tokens: int) -> None:
        self.llm_calls += 1
        self.generated_tokens += tokens
        if self.llm_calls > self.max_llm_calls or self.generated_tokens > self.max_generated_tokens:
            raise RuntimeError("LLM budget exhausted")


class SignatureStatus(str, Enum):
    CANDIDATE = "CANDIDATE"
    ACTIVE = "ACTIVE"
    DEGRADED = "DEGRADED"
    RETIRED = "RETIRED"


@dataclass
class Signature:
    signature_id: str
    fault_family: str
    support_count: int = 0
    outcomes: list[bool] = field(default_factory=list)
    status: SignatureStatus = SignatureStatus.CANDIDATE

    def observe(self, correct: bool) -> None:
        self.support_count += 1
        self.outcomes.append(correct)
        validation_precision = sum(self.outcomes) / len(self.outcomes)
        rolling = sum(self.outcomes[-5:]) / min(5, len(self.outcomes))
        if (
            self.status == SignatureStatus.CANDIDATE
            and self.support_count >= 5
            and validation_precision >= 0.80
        ):
            self.status = SignatureStatus.ACTIVE
        elif self.status == SignatureStatus.ACTIVE and rolling < 0.60:
            self.status = SignatureStatus.DEGRADED
        elif self.status == SignatureStatus.DEGRADED and rolling < 0.60:
            self.status = SignatureStatus.RETIRED


class FinalState(str, Enum):
    CREATED = "CREATED"
    STARTED = "STARTED"
    COMPLETED = "COMPLETED"
    TERMINAL_FAILURE = "TERMINAL_FAILURE"


@dataclass
class FinalTransaction:
    state: FinalState = FinalState.CREATED

    def start(self) -> None:
        if self.state != FinalState.CREATED:
            raise RuntimeError("transaction cannot start")
        self.state = FinalState.STARTED

    def complete(self) -> None:
        if self.state != FinalState.STARTED:
            raise RuntimeError("transaction cannot complete")
        self.state = FinalState.COMPLETED

    def fail(self) -> None:
        if self.state != FinalState.STARTED:
            raise RuntimeError("only STARTED may fail terminally")
        self.state = FinalState.TERMINAL_FAILURE

    def restart(self) -> None:
        raise RuntimeError("final transaction cannot silently restart")
