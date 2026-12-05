"""Multi-stage evidence aggregation (passage -> article -> publisher domain).

Migrated from `Information_Verification_Input_Pipeline (1).ipynb` (cell 218, ec=75).

Important caveat:
`distinct_publisher_domains` counts distinct publisher domains only; domain
diversity does not establish independent ownership or independent reporting.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any
from urllib.parse import urlparse, urlunparse


def normalize_url(url: str | None) -> str | None:
    """Normalize a URL (including markdown-wrapped URLs) for article grouping."""
    if not url:
        return None

    text = str(url).strip()

    # Handle markdown-formatted URLs
    match = re.search(r"https?://[^\s\]]+", text)
    if not match:
        return None

    clean_url = match.group(0).rstrip(".,;")
    parsed = urlparse(clean_url)
    if not parsed.netloc:
        return None

    return urlunparse(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower().removeprefix("www."),
            parsed.path.rstrip("/"),
            "",
            "",
            "",
        )
    )


def normalize_prediction(prediction: str | None) -> str:
    """Normalize NLI prediction labels to `SUPPORTED`, `REFUTED`, or `NEI`."""
    normalized = str(prediction or "NEI").upper().strip()

    if normalized in {"SUPPORTED", "SUPPORT", "ENTAILMENT"}:
        return "SUPPORTED"
    if normalized in {"REFUTED", "REFUTE", "CONTRADICTION"}:
        return "REFUTED"
    return "NEI"


def normalize_source_assessment(assessment: str | None) -> str:
    """Normalize heuristic source credibility labels."""
    normalized = str(assessment or "Unverified").strip().lower()

    if normalized == "higher-authority candidate":
        return "Higher-authority candidate"
    if normalized in {"low-confidence", "limited reliability"}:
        return "Low-confidence"
    if normalized == "needs corroboration":
        return "Needs corroboration"
    return "Unverified"


def aggregate_source_results(
    verification_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Group passage-level NLI results by normalized article URL."""
    grouped_sources: dict[str, list[dict[str, str]]] = defaultdict(list)

    for item in verification_results:
        passage = (item.get("passage") or "").strip()
        if not passage:
            continue

        url = normalize_url(item.get("url"))
        # Do not combine records without identifiable URLs
        if not url:
            continue

        prediction = normalize_prediction(
            item.get("prediction", item.get("verdict"))
        )

        grouped_sources[url].append(
            {
                "passage": passage,
                "prediction": prediction,
                "source_assessment": normalize_source_assessment(
                    item.get("source_assessment")
                ),
            }
        )

    source_level_results: list[dict[str, Any]] = []

    for url, passages in grouped_sources.items():
        counts = {"SUPPORTED": 0, "REFUTED": 0, "NEI": 0}

        # Avoid duplicate passages within the same article
        unique_passages: dict[str, dict[str, str]] = {}
        for item in passages:
            passage_key = re.sub(r"\s+", " ", item["passage"]).lower()
            unique_passages[passage_key] = item

        deduped_passages = list(unique_passages.values())
        for item in deduped_passages:
            counts[item["prediction"]] += 1

        support = counts["SUPPORTED"]
        refute = counts["REFUTED"]

        if support > 0 and refute > 0:
            source_verdict = "MIXED"
        elif support > 0:
            source_verdict = "CONSISTENT_SUPPORT"
        elif refute > 0:
            source_verdict = "CONSISTENT_REFUTATION"
        else:
            source_verdict = "INSUFFICIENT_EVIDENCE"

        assessments = sorted(
            {item["source_assessment"] for item in deduped_passages}
        )
        domain = urlparse(url).netloc.lower().removeprefix("www.")

        source_level_results.append(
            {
                "url": url,
                "domain": domain,
                "passage_count": len(deduped_passages),
                "prediction_counts": counts,
                "source_verdict": source_verdict,
                "source_assessment": assessments,
            }
        )

    return source_level_results


def aggregate_claim_verdict(
    source_level_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate article-level results by publisher domain to produce a claim verdict."""
    publishers: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "support": False,
            "refute": False,
            "mixed": False,
            "articles": 0,
            "assessments": set(),
        }
    )

    for source in source_level_results:
        domain = source.get("domain")
        if not domain:
            continue

        domain = str(domain).lower().removeprefix("www.")
        publisher = publishers[domain]
        publisher["articles"] += 1

        assessments = source.get("source_assessment", ["Unverified"])
        for assessment in assessments:
            publisher["assessments"].add(normalize_source_assessment(assessment))

        verdict = source.get("source_verdict")
        if verdict == "CONSISTENT_SUPPORT":
            publisher["support"] = True
        elif verdict == "CONSISTENT_REFUTATION":
            publisher["refute"] = True
        elif verdict == "MIXED":
            publisher["mixed"] = True

    support_publishers: list[str] = []
    refute_publishers: list[str] = []
    mixed_publishers: list[str] = []

    for domain, data in publishers.items():
        if data["support"] and data["refute"]:
            mixed_publishers.append(domain)
        elif data["mixed"]:
            mixed_publishers.append(domain)
        elif data["support"]:
            support_publishers.append(domain)
        elif data["refute"]:
            refute_publishers.append(domain)

    # Final verdict decision: require corroboration beyond unverified/low-confidence sources alone
    reliable_support_publishers = [
        domain
        for domain in support_publishers
        if "Low-confidence" not in publishers[domain]["assessments"]
    ]
    reliable_refute_publishers = [
        domain
        for domain in refute_publishers
        if "Low-confidence" not in publishers[domain]["assessments"]
    ]
    has_higher_authority_support = any(
        "Higher-authority candidate" in publishers[domain]["assessments"]
        for domain in reliable_support_publishers
    )
    has_higher_authority_refute = any(
        "Higher-authority candidate" in publishers[domain]["assessments"]
        for domain in reliable_refute_publishers
    )

    if reliable_support_publishers and reliable_refute_publishers:
        final_verdict = "CONFLICTING EVIDENCE"
    elif mixed_publishers:
        final_verdict = "INSUFFICIENT EVIDENCE"
    elif len(reliable_support_publishers) >= 2 and has_higher_authority_support:
        final_verdict = "SUPPORTED"
    elif len(reliable_refute_publishers) >= 2 and has_higher_authority_refute:
        final_verdict = "REFUTED"
    else:
        final_verdict = "INSUFFICIENT EVIDENCE"

    publisher_details: dict[str, dict[str, Any]] = {}
    for domain, data in publishers.items():
        publisher_details[domain] = {
            "articles": data["articles"],
            "assessments": sorted(data["assessments"]),
            "support": data["support"],
            "refute": data["refute"],
            "mixed": data["mixed"],
        }

    return {
        "final_verdict": final_verdict,
        "supporting_publishers": support_publishers,
        "refuting_publishers": refute_publishers,
        "mixed_publishers": mixed_publishers,
        "distinct_publisher_domains": len(publishers),
        "publisher_details": publisher_details,
    }


def assess_evidence_strength(final_result: dict[str, Any]) -> dict[str, Any]:
    """Derive evidence strength from publisher-level heuristic source assessments."""
    details = final_result["publisher_details"]

    verified_candidates = 0
    unverified = 0
    low_confidence = 0

    for publisher in details.values():
        assessments = publisher["assessments"]
        if "Higher-authority candidate" in assessments:
            verified_candidates += 1
        elif "Low-confidence" in assessments:
            low_confidence += 1
        else:
            unverified += 1

    total = len(details)

    if total == 0:
        strength = "NO EVIDENCE"
    elif verified_candidates >= 2 and low_confidence == 0:
        strength = "MODERATE"
    elif verified_candidates >= 1:
        strength = "LIMITED"
    else:
        strength = "LOW"

    return {
        "evidence_strength": strength,
        "higher_authority_candidates": verified_candidates,
        "unverified_publishers": unverified,
        "low_confidence_publishers": low_confidence,
    }


def generate_final_verification_result(
    verification_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run source-level, publisher-domain, and evidence-strength aggregation."""
    source_level_results = aggregate_source_results(verification_results)
    final_result = aggregate_claim_verdict(source_level_results)
    evidence_assessment = assess_evidence_strength(final_result)

    return {
        "final_verdict": final_result["final_verdict"],
        "evidence_strength": evidence_assessment["evidence_strength"],
        "total_articles": len(source_level_results),
        "distinct_publisher_domains": final_result["distinct_publisher_domains"],
        "supporting_publishers": final_result["supporting_publishers"],
        "refuting_publishers": final_result["refuting_publishers"],
        "mixed_publishers": final_result["mixed_publishers"],
        "credibility_summary": {
            "higher_authority_candidates": evidence_assessment[
                "higher_authority_candidates"
            ],
            "unverified_publishers": evidence_assessment["unverified_publishers"],
            "low_confidence_publishers": evidence_assessment[
                "low_confidence_publishers"
            ],
        },
        "source_level_results": source_level_results,
        "publisher_details": final_result["publisher_details"],
    }
