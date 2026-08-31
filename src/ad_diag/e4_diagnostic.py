from __future__ import annotations

import json
import re
from collections import Counter

import pandas as pd

from ad_diag.agents.runtime import parse_causes
from ad_diag.schemas.core import AtomicCause
from ad_diag.util import ROOT, atomic_json


def extract_json(text: str) -> dict[str, object] | None:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    candidates = [cleaned, *re.findall(r"\{.*?\}", cleaned, flags=re.DOTALL)]
    for candidate in reversed(candidates):
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def main() -> None:
    frame = pd.read_parquet(ROOT / "artifacts/experiments/E4/agent_outputs.parquet")
    report: dict[str, object] = {"rows": len(frame), "candidates": {}}
    candidate_reports: dict[str, object] = {}
    report["candidates"] = candidate_reports
    allowed = {cause.value for cause in AtomicCause}
    for candidate, group in frame.groupby("candidate"):
        traces_seen = valid_json = thinking = parser_nonempty = schema_label_outputs = 0
        label_counts: Counter[str] = Counter()
        examples: list[dict[str, object]] = []
        for _, row in group.iterrows():
            traces = json.loads(row["traces"])
            for trace in traces:
                text = str(trace.get("text", trace.get("trace", "")))
                traces_seen += 1
                thinking += int("<think>" in text.lower())
                parsed = parse_causes(text)
                parser_nonempty += int(bool(parsed))
                label_counts.update(parsed)
                value = extract_json(text)
                valid_json += int(value is not None)
                if value is not None:
                    labels = value.get("causes", value.get("candidate_causes", []))
                    if isinstance(labels, list) and all(
                        str(label).upper().replace("-", "_").replace(" ", "_") in allowed
                        for label in labels
                    ):
                        schema_label_outputs += 1
                if len(examples) < 5:
                    examples.append({"text": text, "legacy_parser": parsed, "json": value})
        candidate_reports[str(candidate)] = {
            "incidents": len(group),
            "exact": int(group["correct"].sum()),
            "empty_final_predictions": int((group["predicted"] == "[]").sum()),
            "traces": traces_seen,
            "valid_json_traces": valid_json,
            "thinking_traces": thinking,
            "legacy_parser_nonempty": parser_nonempty,
            "schema_label_outputs": schema_label_outputs,
            "parsed_label_counts": dict(label_counts),
            "examples": examples,
            "evaluated_examples": group[
                ["incident_id", "actual", "predicted", "correct", "compound", "ood"]
            ]
            .head(24)
            .to_dict(orient="records"),
        }
    atomic_json(ROOT / "artifacts/experiments/E4/diagnostic.json", report)


if __name__ == "__main__":
    main()
