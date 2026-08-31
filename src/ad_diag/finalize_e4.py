from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from ad_diag.agents.runtime import incident_evidence, supported_causes
from ad_diag.pipeline import CAUSES, EXP, MAN, load_incidents
from ad_diag.util import artifact_manifest, atomic_json, load_json


def main() -> None:
    frame = pd.read_parquet(EXP / "E4/agent_outputs.parquet")
    dev = load_incidents("full", {"dev"})
    incidents = {str(row["incident_id"]): row for row in dev}
    cause_index = {cause.value: index for index, cause in enumerate(CAUSES)}
    metrics: dict[str, object] = {
        "evaluation_incidents": frame["incident_id"].nunique(),
        "dev_coverage": frame["incident_id"].nunique() / len(dev),
        "model_id": "Qwen/Qwen3-4B",
        "revision": load_json(MAN / "model_downloads.json")["llm"]["revision"],
        "backend": "transformers_cuda_bf16",
        "inference_batch_size": 64,
        "resource_budget": {"max_llm_calls": 5, "max_tokens": 2048, "max_tool_calls": 8},
    }
    for candidate, group in frame.groupby("candidate"):
        truth: np.ndarray = np.zeros((len(group), len(CAUSES)), dtype=int)
        prediction = np.zeros_like(truth)
        supported_precision = []
        for row_index, (_, record) in enumerate(group.iterrows()):
            actual = set(json.loads(record["actual"]))
            predicted = set(json.loads(record["predicted"]))
            for cause in actual:
                truth[row_index, cause_index[cause]] = 1
            for cause in predicted:
                prediction[row_index, cause_index[cause]] = 1
            evidence_supported = set(
                supported_causes(incident_evidence(incidents[str(record["incident_id"])], "all"))
            )
            supported_precision.append(len(predicted & evidence_supported) / max(1, len(predicted)))
        compound = group["compound"].to_numpy(dtype=bool)
        ood = group["ood"].to_numpy(dtype=bool)
        metrics[str(candidate)] = {
            "exact_diagnosis_rate": float(group["correct"].mean()),
            "compound_f1_micro": float(
                f1_score(truth[compound], prediction[compound], average="micro", zero_division=0)
            )
            if compound.any()
            else None,
            "ood_f1_micro": float(
                f1_score(truth[ood], prediction[ood], average="micro", zero_division=0)
            )
            if ood.any()
            else None,
            "evidence_precision": float(np.mean(supported_precision)),
            "unsupported_evidence_rate": float(1 - np.mean(supported_precision)),
            "mean_llm_calls": float(group["llm_calls"].mean()),
            "mean_tokens": float(group["tokens"].mean()),
            "mean_tool_calls": float(group["tool_calls"].mean()),
            "p50_latency_ms": float(group["latency_ms"].quantile(0.50)),
            "p95_latency_ms": float(group["latency_ms"].quantile(0.95)),
        }
    reason = (
        "full development coverage is materialized, but deterministic tool calls are still proxy-counted "
        "and frozen RAG/tool evidence parity between B3 and B4 is not demonstrated"
    )
    atomic_json(
        EXP / "E4/result.json",
        artifact_manifest(
            "E4",
            "ITERATE",
            metrics=metrics,
            scope="all 900 non-final development incidents",
            reason=reason,
        ),
    )


if __name__ == "__main__":
    main()
