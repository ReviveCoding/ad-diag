"""B4 specialist boundaries. Only scoped observations cross the wire."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictFloat

from ad_diag.agents import runtime as b4
from ad_diag.simulator.core import FEATURE_NAMES

SCOPES = ("pacing", "auction", "supply", "deal")
COORDINATOR = "orchestrator"
# Derive the exposure policy from the frozen B4 implementation.
_FIELDS = {
    role: set(b4.incident_evidence({"features": dict.fromkeys(FEATURE_NAMES, 0.0)}, role))
    for role in SCOPES
}
_FIELDS[COORDINATOR] = set.union(*_FIELDS.values())


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    incident_id: str = Field(pattern=r"^(dev|policy)-[0-9]{4}$")
    # String on the wire: protobuf Struct represents JSON numbers as doubles.
    seed: str = Field(pattern=r"^(0|[1-9][0-9]{0,9})$")
    features: dict[str, StrictFloat]

    def check(self, role: str) -> None:
        if self.features.keys() != _FIELDS[role] or int(self.seed) >= 2**32:
            raise ValueError("unexpected signals or seed")

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> Observation:
        if row["split"] not in ("dev", "policy") or not row["incident_id"].startswith(
            row["split"] + "-"
        ):
            raise ValueError("only dev or policy observations are accepted")
        return cls(
            incident_id=row["incident_id"],
            seed=str(row["crn_seed"]),
            features={key: row["features"][key] for key in sorted(_FIELDS[COORDINATOR])},
        )

    def scoped(self, role: str) -> Observation:
        values = b4.incident_evidence({"features": self.features}, role)
        return self.model_copy(update={"features": values})


@dataclass(frozen=True)
class FrozenResponses:
    """Read-only, identity-bound B4 responses. Never generate or repair cache files."""

    root: Path
    model: b4.CacheOnlyQwen

    def resolve(
        self, obs: Observation, role: str, allowed: list[str], summary: list[dict[str, Any]] | None
    ) -> list[str]:
        # The two prompt templates are part of the hashed E4 contract. Identity
        # equality with native B4 cache entries is tested, including the empty case.
        if role == COORDINATOR:
            evidence: dict[str, Any] = {"specialists": summary}
            prompt = (
                "Return the minimal cause set from these evidence-validated specialist results as JSON. Allowed set="
                + json.dumps(allowed)
                + ". Specialists="
                + json.dumps(summary)
            )
            name, offset, tokens = "B4-orchestrator", 4, 48
        else:
            evidence = obs.features
            prompt = (
                b4.SIGNAL_MAP
                + f"You are the {role} specialist. Return only the minimal supported JSON cause set; return an empty list when the allowlist is empty. Evidence="
                + json.dumps(evidence, sort_keys=True)
                + ". Evidence-supported cause allowlist="
                + json.dumps(allowed)
            )
            name, offset, tokens = f"B4-specialist:{role}", SCOPES.index(role), 40
        identity = b4.request_identity(
            self.model.revision,
            prompt,
            evidence,
            obs.incident_id,
            name,
            int(obs.seed) + offset,
            tokens,
        )
        path = self.root / (b4.content_hash(identity) + ".json")
        if not path.is_file() or path.is_symlink():
            raise RuntimeError("missing B4 cache record")
        record = json.loads(path.read_bytes())
        if record.get("identity") != identity or not isinstance(record.get("text"), str):
            raise RuntimeError("invalid B4 response identity")
        return [cause for cause in b4.parse_causes(record["text"]) if cause in allowed]


def specialist(role: str, obs: Observation, cache: FrozenResponses | None) -> dict[str, Any]:
    obs.check(role)
    allowed = b4.supported_causes(obs.features)
    if not allowed:
        raise ValueError("no support for specialist invocation")
    causes = allowed if cache is None else cache.resolve(obs, role, allowed, None)
    return {"scope": role, "incident_id": obs.incident_id, "causes": causes}


def reconcile(
    obs: Observation, replies: list[dict[str, Any]], cache: FrozenResponses | None
) -> dict[str, Any]:
    summary = []
    expected = [s for s in SCOPES if b4.supported_causes(obs.scoped(s).features)]
    for role, reply in zip(expected, replies, strict=True):
        causes = reply.get("causes")
        if (
            reply.get("scope") != role
            or reply.get("incident_id") != obs.incident_id
            or not isinstance(causes, list)
            or not all(isinstance(x, str) for x in causes)
            or len(causes) != len(set(causes))
            or not set(causes).issubset(b4.supported_causes(obs.scoped(role).features))
        ):
            raise ValueError("invalid or unsupported specialist response")
        summary.append({"scope": role, "causes": causes})
    allowed = sorted({cause for item in summary for cause in item["causes"]})[:2]
    causes = (
        allowed if cache is None else cache.resolve(obs, COORDINATOR, allowed, summary) or allowed
    )
    return {
        "incident_id": obs.incident_id,
        "backend": "qwen-cache" if cache else "evidence",
        "specialists": summary,
        "causes": causes,
        "actions": b4.diagnosis_from_causes(causes),
    }
