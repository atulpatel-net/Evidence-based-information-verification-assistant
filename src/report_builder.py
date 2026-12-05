"""Evidence package, explanation context, and verification report builders.

Migrated from `Information_Verification_Input_Pipeline (1).ipynb`
(cells 221, 234, 250).
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse


def build_evidence_package(
    claim: str,
    verification_results: list[dict[str, Any]],
    final_verification: dict[str, Any],
    max_passages_per_category: int = 5,
) -> dict[str, Any]:
    """Organize passage-level NLI results and aggregated summary into an evidence package."""
    evidence: dict[str, list[dict[str, Any]]] = {
        "SUPPORTED": [],
        "REFUTED": [],
        "NEI": [],
    }

    for item in verification_results:
        passage = (item.get("passage") or "").strip()
        if not passage:
            continue

        prediction = item.get("prediction", item.get("verdict", "NEI"))
        prediction = str(prediction).upper().strip()

        if prediction in {"SUPPORT", "ENTAILMENT"}:
            prediction = "SUPPORTED"
        elif prediction in {"REFUTE", "CONTRADICTION"}:
            prediction = "REFUTED"
        elif prediction not in {"SUPPORTED", "REFUTED", "NEI"}:
            prediction = "NEI"

        raw_url = str(item.get("url") or "")
        match = re.search(r"https?://[^\s\]]+", raw_url)
        url = match.group(0).rstrip(".,;") if match else None
        domain = (
            urlparse(url).netloc.lower().removeprefix("www.")
            if url
            else "Unknown"
        )

        evidence[prediction].append(
            {
                "passage": passage,
                "prediction": prediction,
                "title": item.get("title", "Untitled source"),
                "publisher": domain,
                "url": url,
                "probabilities": item.get("probabilities"),
                "relevance_score": item.get("relevance_score"),
                "source_assessment": item.get("source_assessment", "Unverified"),
            }
        )

    for category in evidence:
        unique: dict[str, dict[str, Any]] = {}
        for item in evidence[category]:
            key = re.sub(r"\s+", " ", item["passage"]).lower()
            unique[key] = item
        evidence[category] = list(unique.values())

    for category in evidence:
        evidence[category].sort(
            key=lambda x: (
                x["relevance_score"]
                if isinstance(x["relevance_score"], (int, float))
                else -1
            ),
            reverse=True,
        )
        evidence[category] = evidence[category][:max_passages_per_category]

    distinct_domains = final_verification.get(
        "distinct_publisher_domains",
        final_verification.get("total_independent_publishers", 0),
    )

    return {
        "claim": claim,
        "final_verdict": final_verification.get(
            "final_verdict", "INSUFFICIENT EVIDENCE"
        ),
        "evidence_strength": final_verification.get("evidence_strength", "UNKNOWN"),
        "publisher_summary": {
            "total_articles": final_verification.get("total_articles", 0),
            "distinct_publisher_domains": distinct_domains,
            "independence_status": (
                "Not established — distinct publisher domains do not prove "
                "independent reporting."
            ),
            "supporting_publishers": final_verification.get(
                "supporting_publishers", []
            ),
            "refuting_publishers": final_verification.get(
                "refuting_publishers", []
            ),
            "mixed_publishers": final_verification.get("mixed_publishers", []),
        },
        "evidence": evidence,
    }


def build_verification_report(
    evidence_package: dict[str, Any],
    explanation: Any = "",
) -> dict[str, Any]:
    """Build the structured verification report preserving per-verdict source entries."""
    report: dict[str, Any] = {
        "claim": evidence_package["claim"],
        "verdict": evidence_package["final_verdict"],
        "evidence_strength": evidence_package["evidence_strength"],
        "publisher_summary": evidence_package["publisher_summary"],
        "explanation": explanation,
        "sources": [],
    }

    url_verdicts: dict[str, set[str]] = {}
    for verdict, passages in evidence_package["evidence"].items():
        for item in passages:
            url = item.get("url")
            if url:
                url_verdicts.setdefault(url, set()).add(verdict)

    seen_url_verdicts: set[tuple[str, str]] = set()

    for verdict, passages in evidence_package["evidence"].items():
        for item in passages:
            url = item.get("url")
            if not url:
                continue

            key = (url, verdict)
            if key in seen_url_verdicts:
                continue

            seen_url_verdicts.add(key)
            verdicts_for_url = url_verdicts.get(url, {verdict})
            is_mixed = "SUPPORTED" in verdicts_for_url and "REFUTED" in verdicts_for_url

            report["sources"].append(
                {
                    "title": item.get("title"),
                    "publisher": item.get("publisher"),
                    "url": url,
                    "verdict": verdict,
                    "is_mixed_source": is_mixed,
                    "passage": item.get("passage"),
                    "source_assessment": item.get("source_assessment"),
                }
            )

    return report


def build_explanation_context(report: dict[str, Any]) -> dict[str, Any]:
    """Build the structured input context for explanation generation (cell 250)."""
    evidence_summary: dict[str, list[dict[str, Any]]] = {
        "supporting_articles": [],
        "refuting_articles": [],
        "insufficient_articles": [],
    }

    source_assessments: set[str] = set()
    mixed_sources_map: dict[str, dict[str, Any]] = {}

    for source in report.get("sources", []):
        assessment = source.get("source_assessment", "Unverified")
        source_assessments.add(str(assessment))

        article = {
            "title": source.get("title"),
            "publisher": source.get("publisher"),
            "passage": source.get("passage"),
            "source_assessment": assessment,
        }

        verdict = source.get("verdict")
        if verdict == "SUPPORTED":
            evidence_summary["supporting_articles"].append(article)
        elif verdict == "REFUTED":
            evidence_summary["refuting_articles"].append(article)
        else:
            evidence_summary["insufficient_articles"].append(article)

        url = source.get("url")
        if source.get("is_mixed_source") and url:
            entry = mixed_sources_map.setdefault(
                url,
                {
                    "url": url,
                    "publisher": source.get("publisher"),
                    "verdicts": [],
                },
            )
            if verdict and verdict not in entry["verdicts"]:
                entry["verdicts"].append(verdict)

    limitations = [
        "Distinct publisher domains do not establish independent reporting.",
        "The available evidence represents retrieved reporting, not absolute factual certainty.",
    ]
    if mixed_sources_map:
        limitations.insert(
            0,
            "At least one retrieved source URL contained both supporting and refuting passages.",
        )
    if any(s.lower() == "unverified" for s in source_assessments):
        limitations.insert(
            0, "Retrieved sources include assessments marked Unverified."
        )

    return {
        "claim": report["claim"],
        "verdict": report["verdict"],
        "evidence_strength": report["evidence_strength"],
        "evidence_summary": evidence_summary,
        "publisher_summary": report["publisher_summary"],
        "mixed_sources": list(mixed_sources_map.values()),
        "limitations": limitations,
    }
