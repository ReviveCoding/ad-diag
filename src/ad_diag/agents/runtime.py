from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Protocol

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ad_diag.governance import ResourceBudget
from ad_diag.schemas.core import AtomicCause
from ad_diag.simulator.core import ACTIONS
from ad_diag.util import atomic_json

MODEL_ID = "Qwen/Qwen3-4B"
PROMPT_SCHEMA_VERSION = "e4-prompt-v3"
EVALUATOR_SCHEMA_VERSION = "e4-evaluator-v2"
GENERATION_CONFIG = {
    "do_sample": True,
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "dtype": "bfloat16",
    "device": "cuda",
    "thinking": False,
}


class QwenRuntime(Protocol):
    revision: str
    runtime_identity: dict[str, Any]

    def generate_batch(
        self, prompts: list[str], seed: int, max_tokens: int
    ) -> list[tuple[str, int, float]]: ...


class CacheOnlyQwen:
    """Validate and reuse identity-bound Qwen cache records without loading weights."""

    def __init__(self, revision: str, runtime_identity: dict[str, Any]) -> None:
        if runtime_identity.get("model_revision") != revision:
            raise RuntimeError("cached Qwen runtime revision does not match the pinned revision")
        if runtime_identity.get("cuda_available") is not True:
            raise RuntimeError("cached Qwen runtime does not prove CUDA availability")
        if str(runtime_identity.get("device")) != "cuda:0":
            raise RuntimeError("cached Qwen runtime does not prove cuda:0 placement")
        if runtime_identity.get("gpu") != "NVIDIA GeForce RTX 4090 Laptop GPU":
            raise RuntimeError("cached Qwen runtime does not prove the pinned NVIDIA GPU")
        self.revision = revision
        self.runtime_identity = runtime_identity

    def generate_batch(
        self, prompts: list[str], seed: int, max_tokens: int
    ) -> list[tuple[str, int, float]]:
        del seed, max_tokens
        raise RuntimeError(
            f"identity-validated Qwen cache miss for {len(prompts)} request(s); "
            "a CUDA generation run is required"
        )


class LocalQwen:
    def __init__(self, model_path: str, revision: str) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("Qwen CUDA lock failed: torch.cuda.is_available() is false")
        self.model_path = model_path
        self.revision = revision
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, revision=revision)
        self.model: Any = AutoModelForCausalLM.from_pretrained(
            model_path, revision=revision, torch_dtype=torch.bfloat16, device_map="cuda"
        )
        self.model.eval()
        device = next(self.model.parameters()).device
        if device.type != "cuda":
            raise RuntimeError(f"Qwen CUDA lock failed: model device is {device}")
        self.runtime_identity = {
            "model_id": MODEL_ID,
            "model_revision": revision,
            "tokenizer_class": type(self.tokenizer).__name__,
            "tokenizer_revision": revision,
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "cuda_available": True,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device),
            "compute_capability": list(torch.cuda.get_device_capability(device)),
            "dtype": str(next(self.model.parameters()).dtype),
            "prompt_schema_version": PROMPT_SCHEMA_VERSION,
            "evaluator_schema_version": EVALUATOR_SCHEMA_VERSION,
            "generation_config": GENERATION_CONFIG,
        }

    def generate_batch(
        self, prompts: list[str], seed: int, max_tokens: int
    ) -> list[tuple[str, int, float]]:
        messages = [
            [
                {
                    "role": "system",
                    "content": "Return only compact JSON. Do not reveal chain-of-thought.",
                },
                {"role": "user", "content": prompt},
            ]
            for prompt in prompts
        ]
        rendered = []
        for item in messages:
            try:
                rendered.append(
                    self.tokenizer.apply_chat_template(
                        item, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                )
            except TypeError:
                rendered.append(
                    self.tokenizer.apply_chat_template(
                        item, tokenize=False, add_generation_prompt=True
                    )
                )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        inputs = self.tokenizer(rendered, return_tensors="pt", padding=True).to("cuda")
        torch.manual_seed(seed)
        started = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = self.model.generate(
                **inputs,
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                max_new_tokens=max_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        elapsed = (time.perf_counter() - started) * 1000
        width = inputs["input_ids"].shape[1]
        return [
            (
                str(self.tokenizer.decode(sequence[width:], skip_special_tokens=True)),
                int(sequence[width:].numel()),
                elapsed,
            )
            for sequence in output
        ]

    def generate(self, prompt: str, seed: int, max_tokens: int) -> tuple[str, int, float]:
        messages = [
            {
                "role": "system",
                "content": "Return only compact JSON. Do not reveal chain-of-thought.",
            },
            {"role": "user", "content": prompt},
        ]
        try:
            rendered = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            rendered = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        inputs = self.tokenizer(rendered, return_tensors="pt").to("cuda")
        torch.manual_seed(seed)
        started = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = self.model.generate(
                **inputs,
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                max_new_tokens=max_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = output[0, inputs["input_ids"].shape[1] :]
        return (
            str(self.tokenizer.decode(generated, skip_special_tokens=True)),
            int(generated.numel()),
            (time.perf_counter() - started) * 1000,
        )


def incident_evidence(incident: dict[str, Any], scope: str) -> dict[str, Any]:
    feature = incident["features"]
    allowed = {
        "pacing": ["pacing_drop", "spend_ratio", "budget_ratio_low"],
        "auction": ["bid_gap", "market_price_up", "win_rate_drop"],
        "supply": ["supply_drop", "eligible_ratio_drop", "targeting_drop"],
        "deal": ["deal_match_drop", "telemetry_missing"],
        "all": sorted(feature),
    }[scope]
    return {name: round(float(feature[name]), 4) for name in allowed}


def normalize_cause(value: object) -> str | None:
    label = re.sub(r"[^A-Z0-9]+", "_", str(value).strip().upper()).strip("_")
    aliases = {"UNDERBIDDING": "UNDER_BIDDING", "BUDGET_EXHAUSTED": "BUDGET_EXHAUSTION"}
    label = aliases.get(label, label)
    return label if label in {cause.value for cause in AtomicCause} else None


def extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    candidates = [cleaned, *re.findall(r"\{.*?\}", cleaned, flags=re.DOTALL)]
    for candidate in reversed(candidates):
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def parse_causes(text: str) -> list[str]:
    value = extract_json_object(text)
    raw = value.get("causes", value.get("candidate_causes", [])) if value else []
    if isinstance(raw, str):
        raw = [raw]
    found: list[str] = []
    if isinstance(raw, list):
        for item in raw:
            normalized = normalize_cause(item)
            if normalized and normalized not in found:
                found.append(normalized)
    if not found:
        found = [cause.value for cause in AtomicCause if cause.value in text.upper()]
    return found[:2]


def diagnosis_from_causes(causes: list[str]) -> list[str]:
    return [ACTIONS[AtomicCause(cause)].value for cause in causes]


def request_identity(
    model_revision: str,
    prompt: str,
    evidence: dict[str, Any],
    incident_id: str,
    role: str,
    seed: int,
    max_tokens: int,
) -> dict[str, Any]:
    return {
        "cache_schema_version": 2,
        "incident_id": incident_id,
        "model_id": MODEL_ID,
        "model_revision": model_revision,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "evidence_sha256": hashlib.sha256(
            json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "prompt_schema_version": PROMPT_SCHEMA_VERSION,
        "evaluator_schema_version": EVALUATOR_SCHEMA_VERSION,
        "generation_config": {**GENERATION_CONFIG, "seed": seed, "max_tokens": max_tokens},
        "role": role,
    }


def content_hash(identity: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _request(
    model_revision: str,
    prompt: str,
    evidence: dict[str, Any],
    incident_id: str,
    role: str,
    seed: int,
    max_tokens: int,
    **extra: Any,
) -> dict[str, Any]:
    identity = request_identity(
        model_revision, prompt, evidence, incident_id, role, seed, max_tokens
    )
    return {
        **extra,
        "prompt": prompt,
        "seed": seed,
        "max_tokens": max_tokens,
        "identity": identity,
        "key": content_hash(identity),
    }


SIGNAL_MAP = (
    "Signal map: budget_ratio_low->BUDGET_EXHAUSTION; pacing_drop->PACING_THROTTLE; "
    "bid_gap->UNDER_BIDDING; market_price_up/win_rate_drop->COMPETITION_SHOCK; "
    "supply_drop->SUPPLY_COLLAPSE; deal_match_drop->DEAL_ELIGIBILITY_FAILURE; "
    "targeting_drop/eligible_ratio_drop->TARGETING_RESTRICTION; "
    "performance_drop/ctr_drop/cvr_drop->PERFORMANCE_REGIME_SHIFT; "
    "telemetry_missing->TELEMETRY_CORRUPTION. Values near 0.1-0.3 are background. "
    "Select the minimal sufficient set: include a cause only when its mapped signal is strongly elevated; "
    "return one cause for one strong signature and two only for two independent strong signatures. "
)

SIGNAL_CAUSE = {
    "budget_ratio_low": "BUDGET_EXHAUSTION",
    "pacing_drop": "PACING_THROTTLE",
    "bid_gap": "UNDER_BIDDING",
    "market_price_up": "COMPETITION_SHOCK",
    "win_rate_drop": "COMPETITION_SHOCK",
    "supply_drop": "SUPPLY_COLLAPSE",
    "deal_match_drop": "DEAL_ELIGIBILITY_FAILURE",
    "targeting_drop": "TARGETING_RESTRICTION",
    "eligible_ratio_drop": "TARGETING_RESTRICTION",
    "performance_drop": "PERFORMANCE_REGIME_SHIFT",
    "ctr_drop": "PERFORMANCE_REGIME_SHIFT",
    "cvr_drop": "PERFORMANCE_REGIME_SHIFT",
    "telemetry_missing": "TELEMETRY_CORRUPTION",
}


def supported_causes(evidence: dict[str, Any], threshold: float = 0.5) -> list[str]:
    return sorted(
        {
            SIGNAL_CAUSE[name]
            for name, value in evidence.items()
            if name in SIGNAL_CAUSE and float(value) >= threshold
        }
    )[:2]


def _resolve_batched(
    model: QwenRuntime,
    requests: list[dict[str, Any]],
    cache_dir: Path,
    batch_size: int,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any] | None] = [None] * len(requests)
    pending: list[int] = []
    for index, request in enumerate(requests):
        path = cache_dir / f"{request['key']}.json"
        if path.exists():
            try:
                data = json.loads(path.read_text())
            except (json.JSONDecodeError, OSError):
                data = {}
            if (
                data.get("identity") == request["identity"]
                and isinstance(data.get("text"), str)
                and isinstance(data.get("tokens"), int)
                and isinstance(data.get("latency_ms"), (int, float))
            ):
                results[index] = {**data, "cache_hit": True}
                continue
        pending.append(index)
    for offset in range(0, len(pending), batch_size):
        indices = pending[offset : offset + batch_size]
        generated = model.generate_batch(
            [str(requests[index]["prompt"]) for index in indices],
            seed=int(requests[indices[0]]["seed"]),
            max_tokens=max(int(requests[index]["max_tokens"]) for index in indices),
        )
        for index, (text, tokens, latency_ms) in zip(indices, generated, strict=True):
            data = {
                "identity": requests[index]["identity"],
                "text": text,
                "tokens": tokens,
                "latency_ms": latency_ms,
            }
            atomic_json(cache_dir / f"{requests[index]['key']}.json", data)
            results[index] = {**data, "cache_hit": False}
    return [result for result in results if result is not None]


def _resolve_one(
    model: QwenRuntime,
    prompt: str,
    evidence: dict[str, Any],
    incident_id: str,
    role: str,
    seed: int,
    max_tokens: int,
    cache_dir: Path,
) -> dict[str, Any]:
    request = _request(model.revision, prompt, evidence, incident_id, role, seed, max_tokens)
    return _resolve_batched(model, [request], cache_dir, batch_size=1)[0]


def evaluate_agents_batched(
    model: QwenRuntime,
    incidents: list[dict[str, Any]],
    cache_dir: Path,
    batch_size: int = 16,
    include_b3: bool = True,
) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    b3_requests = []
    specialist_requests = []
    for incident_index, incident in enumerate(incidents):
        incident_id = str(incident["incident_id"])
        evidence = incident_evidence(incident, "all")
        supported = supported_causes(evidence)
        prompt = (
            SIGNAL_MAP
            + "Diagnose the minimal supported cause set. Return JSON causes/confidence. Evidence="
            + json.dumps(evidence, sort_keys=True)
            + ". Evidence-supported cause allowlist="
            + json.dumps(supported)
        )
        if include_b3:
            for call in range(1):
                seed = int(incident["crn_seed"]) + call
                b3_requests.append(
                    _request(
                        model.revision,
                        prompt,
                        evidence,
                        incident_id,
                        f"B3:{call}",
                        seed,
                        40,
                        incident_index=incident_index,
                        call=call,
                        supported=supported,
                    )
                )
        for specialist_index, scope in enumerate(("pacing", "auction", "supply", "deal")):
            scoped = incident_evidence(incident, scope)
            scoped_supported = supported_causes(scoped)
            specialist_prompt = (
                SIGNAL_MAP
                + f"You are the {scope} specialist. Return only the minimal supported JSON cause set; return an empty list when the allowlist is empty. Evidence="
                + json.dumps(scoped, sort_keys=True)
                + ". Evidence-supported cause allowlist="
                + json.dumps(scoped_supported)
            )
            if scoped_supported:
                specialist_requests.append(
                    _request(
                        model.revision,
                        specialist_prompt,
                        scoped,
                        incident_id,
                        f"B4-specialist:{scope}",
                        int(incident["crn_seed"]) + specialist_index,
                        40,
                        incident_index=incident_index,
                        scope=scope,
                        supported=scoped_supported,
                    )
                )
    b3_responses = _resolve_batched(model, b3_requests, cache_dir, batch_size)
    specialist_responses = _resolve_batched(model, specialist_requests, cache_dir, batch_size)
    b3_by_incident: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for request, response in zip(b3_requests, b3_responses, strict=True):
        b3_by_incident.setdefault(int(request["incident_index"]), []).append((request, response))
    specialists_by_incident: dict[int, list[dict[str, Any]]] = {
        index: [] for index in range(len(incidents))
    }
    for request, response in zip(specialist_requests, specialist_responses, strict=True):
        causes = [
            cause for cause in parse_causes(str(response["text"])) if cause in request["supported"]
        ]
        specialists_by_incident.setdefault(int(request["incident_index"]), []).append(
            {
                "scope": request["scope"],
                "causes": causes,
                "trace": str(response["text"])[:300],
                "cache_hit": response["cache_hit"],
                "tokens": response["tokens"],
                "latency_ms": response["latency_ms"],
            }
        )
    orchestrator_requests = []
    for index, incident in enumerate(incidents):
        summary = [
            {"scope": item["scope"], "causes": item["causes"]}
            for item in specialists_by_incident[index]
        ]
        supported = sorted({cause for item in summary for cause in item["causes"]})[:2]
        prompt = (
            "Return the minimal cause set from these evidence-validated specialist results as JSON. Allowed set="
            + json.dumps(supported)
            + ". Specialists="
            + json.dumps(summary)
        )
        orchestrator_requests.append(
            _request(
                model.revision,
                prompt,
                {"specialists": summary},
                str(incident["incident_id"]),
                "B4-orchestrator",
                int(incident["crn_seed"]) + 4,
                48,
                incident_index=index,
                supported=supported,
            )
        )
    orchestrator_responses = _resolve_batched(model, orchestrator_requests, cache_dir, batch_size)
    outputs = []
    for index, incident in enumerate(incidents):
        if include_b3:
            b3_pairs = b3_by_incident[index]
            votes = [
                cause
                for request, response in b3_pairs
                for cause in parse_causes(str(response["text"]))
                if cause in request["supported"]
            ]
            b3_causes = sorted(set(votes), key=lambda cause: (-votes.count(cause), cause))[:2]
            outputs.append(
                {
                    "incident_id": incident["incident_id"],
                    "candidate": "B3",
                    "causes": b3_causes,
                    "actions": diagnosis_from_causes(b3_causes),
                    "llm_calls": len(b3_pairs),
                    "tokens": sum(int(response["tokens"]) for _, response in b3_pairs),
                    "latency_ms": sum(float(response["latency_ms"]) for _, response in b3_pairs),
                    "tool_calls": 4,
                    "traces": [
                        {
                            "call": request["call"],
                            "cache_hit": response["cache_hit"],
                            "text": str(response["text"])[:300],
                        }
                        for request, response in b3_pairs
                    ],
                }
            )
        specialist = specialists_by_incident[index]
        response = orchestrator_responses[index]
        allowed = orchestrator_requests[index]["supported"]
        b4_causes = [cause for cause in parse_causes(str(response["text"])) if cause in allowed]
        if not b4_causes:
            b4_causes = allowed
        outputs.append(
            {
                "incident_id": incident["incident_id"],
                "candidate": "B4",
                "causes": b4_causes,
                "actions": diagnosis_from_causes(b4_causes),
                "llm_calls": len(specialist) + 1,
                "tokens": sum(int(item["tokens"]) for item in specialist) + int(response["tokens"]),
                "latency_ms": sum(float(item["latency_ms"]) for item in specialist)
                + float(response["latency_ms"]),
                "tool_calls": 4,
                "traces": specialist
                + [
                    {
                        "scope": "orchestrator",
                        "trace": str(response["text"])[:300],
                        "cache_hit": response["cache_hit"],
                    }
                ],
            }
        )
    return outputs


def monolithic(model: QwenRuntime, incident: dict[str, Any], cache_dir: Path) -> dict[str, Any]:
    evidence = incident_evidence(incident, "all")
    supported = supported_causes(evidence)
    prompt = (
        SIGNAL_MAP
        + "Diagnose up to two atomic causes from this evidence. Allowed causes: "
        + ",".join(c.value for c in AtomicCause)
        + ". Return JSON with causes and confidence. Evidence="
        + json.dumps(evidence, sort_keys=True)
        + ". Evidence-supported cause allowlist="
        + json.dumps(supported)
    )
    budget = ResourceBudget()
    traces = []
    votes: list[str] = []
    tokens = 0
    latency = 0.0
    for call in range(5):
        data = _resolve_one(
            model,
            prompt,
            evidence,
            str(incident["incident_id"]),
            f"B3:{call}",
            int(incident["crn_seed"]) + call,
            64,
            cache_dir,
        )
        text = str(data["text"])
        used = int(data["tokens"])
        elapsed = float(data["latency_ms"])
        hit = bool(data["cache_hit"])
        budget.consume_llm(used)
        votes.extend(cause for cause in parse_causes(text) if cause in supported)
        tokens += used
        latency += elapsed
        traces.append({"call": call, "cache_hit": hit, "text": text[:300]})
    ranked = sorted(set(votes), key=lambda cause: (-votes.count(cause), cause))[:2]
    return {
        "causes": ranked,
        "actions": diagnosis_from_causes(ranked),
        "confidence": min(1.0, len(votes) / 5),
        "llm_calls": budget.llm_calls,
        "tokens": tokens,
        "latency_ms": latency,
        "tool_calls": 4,
        "traces": traces,
    }


def multi_agent(model: QwenRuntime, incident: dict[str, Any], cache_dir: Path) -> dict[str, Any]:
    budget = ResourceBudget()
    specialist: list[dict[str, Any]] = []
    tokens = 0
    latency = 0.0
    for index, scope in enumerate(("pacing", "auction", "supply", "deal")):
        evidence = incident_evidence(incident, scope)
        supported = supported_causes(evidence)
        prompt = (
            SIGNAL_MAP
            + f"You are the {scope} specialist. Infer up to two causes only from evidence. Allowed causes: "
            + ",".join(c.value for c in AtomicCause)
            + ". Return JSON causes/confidence. Evidence="
            + json.dumps(evidence, sort_keys=True)
            + ". Evidence-supported cause allowlist="
            + json.dumps(supported)
        )
        data = _resolve_one(
            model,
            prompt,
            evidence,
            str(incident["incident_id"]),
            f"B4-specialist:{scope}",
            int(incident["crn_seed"]) + index,
            64,
            cache_dir,
        )
        text = str(data["text"])
        used = int(data["tokens"])
        elapsed = float(data["latency_ms"])
        hit = bool(data["cache_hit"])
        budget.consume_llm(used)
        tokens += used
        latency += elapsed
        specialist.append(
            {
                "scope": scope,
                "causes": [cause for cause in parse_causes(text) if cause in supported],
                "trace": text[:300],
                "cache_hit": hit,
            }
        )
    summary = json.dumps(
        [{"scope": item["scope"], "causes": item["causes"]} for item in specialist]
    )
    prompt = (
        SIGNAL_MAP
        + "You are an orchestrator. Reconcile these specialist JSON results. Return the minimal supported cause set as JSON. Allowed causes: "
        + ",".join(c.value for c in AtomicCause)
        + ". Specialists="
        + summary
    )
    data = _resolve_one(
        model,
        prompt,
        {"specialists": specialist},
        str(incident["incident_id"]),
        "B4-orchestrator",
        int(incident["crn_seed"]) + 4,
        128,
        cache_dir,
    )
    text = str(data["text"])
    used = int(data["tokens"])
    elapsed = float(data["latency_ms"])
    hit = bool(data["cache_hit"])
    budget.consume_llm(used)
    tokens += used
    latency += elapsed
    causes = parse_causes(text)
    supported_union = {cause for item in specialist for cause in item["causes"]}
    causes = [cause for cause in causes if cause in supported_union]
    if not causes:
        votes = [cause for item in specialist for cause in item["causes"]]
        causes = sorted(set(votes), key=lambda cause: (-votes.count(cause), cause))[:2]
    return {
        "causes": causes,
        "actions": diagnosis_from_causes(causes),
        "confidence": min(1.0, sum(bool(item["causes"]) for item in specialist) / 4),
        "llm_calls": budget.llm_calls,
        "tokens": tokens,
        "latency_ms": latency,
        "tool_calls": 4,
        "traces": specialist + [{"scope": "orchestrator", "trace": text[:300], "cache_hit": hit}],
    }
