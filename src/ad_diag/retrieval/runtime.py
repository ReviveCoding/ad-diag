from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from ad_diag.governance import temporal_filter


def load_corpus(root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    return records


def bm25ish_score(query: str, document: str) -> float:
    q = set(re.findall(r"[a-z_]+", query.lower()))
    d = set(re.findall(r"[a-z_]+", document.lower()))
    return len(q & d) / max(1, len(q))


def temporal_bm25(
    query: str, corpus: list[dict[str, Any]], incident_time: datetime, k: int = 5
) -> list[dict[str, Any]]:
    candidates = temporal_filter(corpus, incident_time)
    return sorted(
        candidates, key=lambda item: (-bm25ish_score(query, item["text"]), item["document_id"])
    )[:k]


def bm25_rank(query: str, corpus: list[dict[str, Any]], k: int = 5) -> list[dict[str, Any]]:
    return sorted(
        corpus, key=lambda item: (-bm25ish_score(query, item["text"]), item["document_id"])
    )[:k]


def dense_rank(
    query_embedding: np.ndarray,
    document_embeddings: np.ndarray,
    corpus: list[dict[str, Any]],
    k: int = 5,
) -> list[dict[str, Any]]:
    scores = document_embeddings @ query_embedding
    indices = np.argsort(-scores, kind="stable")[:k]
    return [corpus[int(index)] for index in indices]


def reciprocal_rank_fusion(
    rankings: list[list[dict[str, Any]]], k: int = 5, constant: int = 60
) -> list[dict[str, Any]]:
    scores: dict[str, float] = {}
    documents: dict[str, dict[str, Any]] = {}
    for ranking in rankings:
        for rank, document in enumerate(ranking, start=1):
            identifier = str(document["document_id"])
            documents[identifier] = document
            scores[identifier] = scores.get(identifier, 0.0) + 1.0 / (constant + rank)
    ordered = sorted(scores, key=lambda identifier: (-scores[identifier], identifier))[:k]
    return [documents[identifier] for identifier in ordered]
