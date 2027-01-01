from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .models import KnowledgeEntry

_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for run in _TOKEN_RE.findall(text.lower()):
        if run.isascii():
            tokens.append(run)
            continue
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[index : index + 2] for index in range(len(run) - 1))
    return tokens


def _rank_bm25(query: str, documents: list[str]) -> list[int]:
    tokenized = [tokenize(document) for document in documents]
    query_terms = set(tokenize(query))
    if not query_terms or not documents:
        return []
    document_frequency = Counter(term for terms in tokenized for term in set(terms))
    average_length = sum(map(len, tokenized)) / max(1, len(tokenized))
    scores: list[tuple[int, float]] = []
    for index, terms in enumerate(tokenized):
        frequencies = Counter(terms)
        score = 0.0
        for term in query_terms:
            frequency = frequencies[term]
            if not frequency:
                continue
            inverse = math.log(
                1
                + (len(documents) - document_frequency[term] + 0.5)
                / (document_frequency[term] + 0.5)
            )
            denominator = frequency + 1.5 * (1 - 0.75 + 0.75 * len(terms) / max(average_length, 1))
            score += inverse * frequency * 2.5 / denominator
        scores.append((index, score))
    return [
        index
        for index, score in sorted(scores, key=lambda item: item[1], reverse=True)
        if score > 0
    ]


@dataclass(frozen=True)
class RetrievalHit:
    entry: KnowledgeEntry
    score: float
    confidence: float


def hybrid_search(
    query: str,
    entries: list[KnowledgeEntry],
    limit: int = 4,
    semantic_ranking: list[tuple[int, float]] | None = None,
) -> list[RetrievalHit]:
    active = [entry for entry in entries if entry.enabled]
    if not active:
        return []
    documents = [
        " ".join([entry.title, entry.category, entry.content, *entry.keywords]) for entry in active
    ]
    lexical = _rank_bm25(query, documents)
    rrf: dict[int, float] = {}
    rankings = [lexical]
    if semantic_ranking:
        rankings.append([index for index, _ in semantic_ranking])
    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            rrf[index] = rrf.get(index, 0.0) + 1.0 / (60 + rank)
    if not rrf:
        return []
    ordered = sorted(rrf, key=rrf.get, reverse=True)[:limit]
    query_terms = set(tokenize(query))
    query_size = max(len(query_terms), 1)
    rrf_scale = max(1, len(rankings)) / 61
    semantic_scores = dict(semantic_ranking or [])
    hits: list[RetrievalHit] = []
    for index in ordered:
        document_terms = set(tokenize(documents[index]))
        coverage = len(query_terms & document_terms) / query_size
        semantic_score = semantic_scores.get(index, 0.0)
        if coverage < 0.2 and semantic_score < 0.48:
            continue
        confidence = min(1.0, 0.72 * coverage + 0.28 * min(1.0, rrf[index] / rrf_scale))
        if index in semantic_scores:
            confidence = max(confidence, max(0.0, min(1.0, semantic_score)))
        hits.append(
            RetrievalHit(
                entry=active[index],
                score=rrf[index],
                confidence=confidence,
            )
        )
    hits.sort(key=lambda hit: (hit.confidence, hit.score), reverse=True)
    return hits
