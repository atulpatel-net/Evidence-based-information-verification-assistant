"""Evidence deduplication, passage splitting, semantic ranking, and filtering.

Migrated from `Information_Verification_Input_Pipeline (1).ipynb`
(cells 148, 151, 155, 159, 163, 170, 202, 216).
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any
from urllib.parse import urlparse

import torch
from sentence_transformers import SentenceTransformer, util

from src.config import get_settings
from src.source_assessment import assess_source_credibility


_TIER_PRIORITY: dict[str, int] = {
    "Higher-authority candidate": 2,
    "Needs corroboration": 1,
    "Unverified": 1,
    "Limited reliability": 0,
    "Low-confidence": 0,
}


def filter_duplicate_evidence(
    evidence: list[dict[str, Any]],
    max_sources: int = 5,
) -> list[dict[str, Any]]:
    """Sort by source tier and Tavily score, removing duplicate URLs, near-duplicate content, and same-domain repeats."""
    unique_evidence: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    seen_domains: set[str] = set()

    def _sort_key(item: dict[str, Any]) -> tuple[int, float]:
        assessment = assess_source_credibility(item.get("url")).get(
            "assessment", "Unverified"
        )
        tier = _TIER_PRIORITY.get(assessment, 1)
        score = float(item.get("score") or 0)
        return (tier, score)

    sorted_evidence = sorted(
        evidence,
        key=_sort_key,
        reverse=True,
    )

    for item in sorted_evidence:
        url = str(item.get("url") or "")
        content = str(item.get("content") or "")

        domain = urlparse(url).netloc.lower().replace("www.", "")
        if not domain:
            continue

        if url in seen_urls:
            continue

        duplicate = False
        for existing in unique_evidence:
            existing_content = str(existing.get("content") or "")
            similarity = SequenceMatcher(
                None,
                content.lower(),
                existing_content.lower(),
            ).ratio()
            if similarity > 0.85:
                duplicate = True
                break

        if duplicate:
            continue

        # Prefer one result per domain
        if domain in seen_domains:
            continue

        unique_evidence.append(item)
        seen_urls.add(url)
        seen_domains.add(domain)

        if len(unique_evidence) >= max_sources:
            break

    return unique_evidence


def split_into_passages(
    evidence: list[dict[str, Any]],
    sentences_per_passage: int = 2,
) -> list[dict[str, Any]]:
    """Split retrieved evidence content into short passages while retaining metadata."""
    all_passages: list[dict[str, Any]] = []

    for item in evidence:
        content = str(item.get("content") or "").strip()
        if not content:
            continue

        # Split on newlines and Tavily ellipsis markers (`[...]`) so non-contiguous
        # snippet fragments are not fused into a single premise.
        paragraphs = [
            re.sub(r"^#+\s*", "", p).strip()
            for p in re.split(r"\n+|\[\.\.\.\]", content)
            if p.strip()
        ]
        paragraphs = [p for p in paragraphs if p]

        for paragraph in paragraphs:
            sentences = re.split(r"(?<=[.!?])\s+", paragraph)
            sentences = [s.strip() for s in sentences if s.strip()]

            for i in range(0, len(sentences), sentences_per_passage):
                passage_sentences = sentences[i : i + sentences_per_passage]
                passage_text = " ".join(passage_sentences)

                if len(passage_text) < 35:
                    continue

                all_passages.append(
                    {
                        "title": item.get("title"),
                        "url": item.get("url"),
                        "score": item.get("score"),
                        "source_type": item.get("source_type", "Unknown"),
                        "source_assessment": item.get("source_assessment", "Unverified"),
                        "source_reason": item.get("source_reason", ""),
                        "passage": passage_text,
                    }
                )

    return all_passages


class PassageRanker:
    """Lazy-loading wrapper around `sentence-transformers/all-MiniLM-L6-v2`."""

    def __init__(
        self,
        model_name: str | None = None,
        model: Any | None = None,
    ) -> None:
        self._model_name = model_name or get_settings().minilm_model_name
        self._model = model

    @property
    def model(self) -> Any:
        if self._model is None:
            try:
                self._model = SentenceTransformer(
                    self._model_name, local_files_only=True
                )
            except Exception:
                self._model = SentenceTransformer(self._model_name)
        return self._model

    def score(
        self,
        claim: str,
        passages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Score passage relevance to `claim` via cosine similarity."""
        if not passages:
            return []

        passage_texts = [item["passage"] for item in passages]
        with torch.inference_mode():
            claim_embedding = self.model.encode(
                claim, convert_to_tensor=True, show_progress_bar=False
            )
            passage_embeddings = self.model.encode(
                passage_texts, convert_to_tensor=True, show_progress_bar=False
            )
            similarities = util.cos_sim(claim_embedding, passage_embeddings)[0]

        scored_passages: list[dict[str, Any]] = []
        for item, similarity in zip(passages, similarities):
            result = item.copy()
            result["relevance_score"] = round(similarity.item(), 4)
            scored_passages.append(result)

        return sorted(
            scored_passages,
            key=lambda x: x["relevance_score"],
            reverse=True,
        )


def score_passage_relevance(
    claim: str,
    passages: list[dict[str, Any]],
    relevance_model: Any | None = None,
) -> list[dict[str, Any]]:
    """Score passages against `claim` using `PassageRanker`."""
    ranker = PassageRanker(model=relevance_model)
    return ranker.score(claim, passages)


def filter_relevant_passages(
    scored_passages: list[dict[str, Any]],
    min_score: float = 0.50,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition scored passages into relevant and discarded lists."""
    relevant_passages: list[dict[str, Any]] = []
    discarded_passages: list[dict[str, Any]] = []

    for item in scored_passages:
        if item["relevance_score"] >= min_score:
            relevant_passages.append(item)
        else:
            discarded_passages.append(item)

    return relevant_passages, discarded_passages


def enhance_relevance_scores(
    scored_passages: list[dict[str, Any]],
    claim: str,
) -> list[dict[str, Any]]:
    """Combine semantic similarity with lexical entity and number overlap heuristics."""
    claim_numbers = set(re.findall(r"\b\d+(?:,\d+)*(?:\.\d+)?\b", claim))
    claim_words = set(re.findall(r"\b[a-zA-Z]{3,}\b", claim.lower()))

    enhanced_passages: list[dict[str, Any]] = []

    for item in scored_passages:
        passage = item["passage"].lower()
        passage_numbers = set(re.findall(r"\b\d+(?:,\d+)*(?:\.\d+)?\b", passage))
        passage_words = set(re.findall(r"\b[a-zA-Z]{3,}\b", passage))

        matched_numbers = claim_numbers & passage_numbers
        matched_entities = claim_words & passage_words

        entity_score = len(matched_entities) / len(claim_words) if claim_words else 0
        number_score = (
            len(matched_numbers) / len(claim_numbers) if claim_numbers else 0
        )

        result = item.copy()
        result["entity_score"] = round(entity_score, 4)
        result["number_score"] = round(number_score, 4)
        result["enhanced_score"] = round(
            0.70 * item["relevance_score"] + 0.20 * entity_score + 0.10 * number_score,
            4,
        )
        enhanced_passages.append(result)

    return sorted(
        enhanced_passages,
        key=lambda x: x["enhanced_score"],
        reverse=True,
    )


_STOPWORDS: set[str] = {
    "the", "is", "a", "an", "in", "on", "at", "to",
    "of", "for", "and", "or", "was", "were", "has",
    "have", "had", "that", "this", "it", "by", "as",
    "from", "with", "be", "been", "are", "will",
}

_RELATION_TERMS: set[str] = {
    "offer", "offered", "offers", "provid", "give",
    "giv", "announc", "declar", "locat", "situat",
    "win", "lose", "ban", "launch", "approv",
    "reject", "claim", "report", "confirm",
}

_BOILERPLATE_MARKERS: tuple[str, ...] = (
    "official resources:",
    "find contact information",
    "all rights reserved",
    "privacy policy",
    "terms of service",
    "terms of use",
    "cookie policy",
    "table of contents",
    "subscribe to",
    "click here",
)


def _is_boilerplate(text: str) -> bool:
    lowered = text.lower()
    if any(marker in lowered for marker in _BOILERPLATE_MARKERS):
        return True
    if text.count(":") >= 3 and len(re.findall(r"[a-z\)][A-Z]", text)) >= 3:
        return True
    return False


def _tokenize_meaningful(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return {word for word in words if word not in _STOPWORDS and len(word) > 1}


def _extract_subject_tokens(text: str) -> set[str]:
    connector_words = {"of", "the", "for", "and"}
    raw_tokens = re.findall(r"[A-Za-z0-9]+", text)
    phrases: list[list[str]] = []
    current: list[str] = []

    for tok in raw_tokens:
        is_cap = tok[0].isupper() and len(tok) > 1
        if is_cap:
            current.append(tok)
        elif current and tok.lower() in connector_words:
            current.append(tok)
        else:
            while current and current[-1].lower() in connector_words:
                current.pop()
            if current:
                phrases.append(current)
                current = []
    while current and current[-1].lower() in connector_words:
        current.pop()
    if current:
        phrases.append(current)

    if not phrases:
        return set()

    first_phrase = phrases[0]
    cap_words = [w for w in first_phrase if w[0].isupper()]
    is_acronym = (
        len(cap_words) == 1 and cap_words[0].isupper() and len(cap_words[0]) >= 2
    )
    if len(cap_words) < 2 and not is_acronym:
        return set()

    subject_tokens = {w.lower() for w in cap_words if w.lower() not in _STOPWORDS}
    if len(cap_words) >= 2:
        initials = "".join(w[0].lower() for w in first_phrase if w[0].isupper())
        if len(initials) >= 2:
            subject_tokens.add(initials)
    return subject_tokens


def filter_candidate_passages(
    passages: list[dict[str, Any]],
    claim_text: str,
    *,
    deduplicate_exact: bool = True,
) -> list[dict[str, Any]]:
    """Apply deterministic boilerplate, lexical, subject, and relation filters before MiniLM encoding."""
    claim_tokens = _tokenize_meaningful(claim_text)
    subject_tokens = _extract_subject_tokens(claim_text)
    claim_relations = {
        word
        for word in claim_tokens
        if any(word.startswith(term) for term in _RELATION_TERMS)
    }

    filtered: list[dict[str, Any]] = []
    seen_normalized: set[str] = set()

    for item in passages:
        passage_text = str(item.get("passage") or "")
        if not passage_text or _is_boilerplate(passage_text):
            continue

        passage_tokens = _tokenize_meaningful(passage_text)
        overlap = claim_tokens.intersection(passage_tokens)
        if len(overlap) < 2:
            continue

        if subject_tokens and not subject_tokens.intersection(passage_tokens):
            continue

        if claim_relations:
            relation_overlap = any(
                any(word.startswith(term) for term in _RELATION_TERMS)
                for word in overlap
            )
            if not relation_overlap:
                continue

        if deduplicate_exact:
            norm_key = re.sub(r"\s+", " ", passage_text).strip().lower()
            if norm_key in seen_normalized:
                continue
            seen_normalized.add(norm_key)

        filtered.append(item)

    return filtered


def select_relevant_evidence(
    scored_passages: list[dict[str, Any]],
    claim_text: str,
    min_similarity: float = 0.40,
    max_passages: int = 20,
) -> list[dict[str, Any]]:
    """Select relevant passages using semantic threshold + term and relation overlap (cell 202)."""
    above_threshold = [
        item for item in scored_passages if item["relevance_score"] >= min_similarity
    ]
    selected = [
        item.copy()
        for item in filter_candidate_passages(
            above_threshold, claim_text, deduplicate_exact=False
        )
    ]
    selected.sort(key=lambda x: x["relevance_score"], reverse=True)
    return selected[:max_passages]


def deduplicate_passages(
    passages: list[dict[str, Any]],
    threshold: float = 0.85,
) -> list[dict[str, Any]]:
    """Remove near-duplicate passages using `SequenceMatcher` ratio."""
    unique_passages: list[dict[str, Any]] = []

    for item in passages:
        current_text = item["passage"].lower().strip()
        is_duplicate = False

        for existing in unique_passages:
            existing_text = existing["passage"].lower().strip()
            similarity = SequenceMatcher(None, current_text, existing_text).ratio()
            if similarity >= threshold:
                is_duplicate = True
                break

        if not is_duplicate:
            unique_passages.append(item)

    return unique_passages


def filter_direct_evidence(
    verification_results: list[dict[str, Any]],
    min_relevance: float = 0.40,
    min_length: int = 50,
) -> list[dict[str, Any]]:
    """Retain directional NLI passages (`SUPPORTED` / `REFUTED`) meeting length & relevance thresholds."""
    direct_evidence: list[dict[str, Any]] = []

    for item in verification_results:
        passage = item.get("passage", "").strip()
        prediction = item.get("prediction", item.get("verdict"))
        relevance = item.get("relevance_score", 0)

        if not passage or len(passage) < min_length:
            continue

        if relevance < min_relevance:
            continue

        if prediction not in ["SUPPORTED", "REFUTED"]:
            continue

        result = item.copy()
        result["prediction"] = prediction
        direct_evidence.append(result)

    return direct_evidence
