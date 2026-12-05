"""Heuristic source credibility assessment.

Migrated from `Information_Verification_Input_Pipeline (1).ipynb` (cell 174).
Note: Domain suffixes and registry entries are heuristics, not a validated
editorial-independence or truth model.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

SOURCE_REGISTRY: dict[str, dict[str, str]] = {
    "rbi.org.in": {
        "type": "Official central bank",
        "assessment": "Higher-authority candidate",
        "reason": "Official Reserve Bank of India domain.",
    },
    "wikipedia.org": {
        "type": "Reference",
        "assessment": "Needs corroboration",
        "reason": "Collaboratively edited reference source.",
    },
    "brainly.com": {
        "type": "User-generated educational platform",
        "assessment": "Limited reliability",
        "reason": "Answers may be contributed by individual users.",
    },
    "gauthmath.com": {
        "type": "Educational answer platform",
        "assessment": "Needs corroboration",
        "reason": "Solutions may not have independent editorial verification.",
    },
    "instagram.com": {
        "type": "Social media",
        "assessment": "Limited reliability",
        "reason": "User-generated content; original evidence must be checked.",
    },
    "news.ycombinator.com": {
        "type": "Social / discussion forum",
        "assessment": "Limited reliability",
        "reason": "User-submitted links and comments; may include satire or unverified claims.",
    },
    "reddit.com": {
        "type": "Social / discussion forum",
        "assessment": "Limited reliability",
        "reason": "User-generated discussion threads; original evidence must be checked.",
    },
    "quora.com": {
        "type": "User-generated Q&A platform",
        "assessment": "Limited reliability",
        "reason": "User-contributed answers without independent editorial verification.",
    },
    "x.com": {
        "type": "Social media",
        "assessment": "Limited reliability",
        "reason": "User-generated content; original evidence must be checked.",
    },
    "twitter.com": {
        "type": "Social media",
        "assessment": "Limited reliability",
        "reason": "User-generated content; original evidence must be checked.",
    },
    "facebook.com": {
        "type": "Social media",
        "assessment": "Limited reliability",
        "reason": "User-generated content; original evidence must be checked.",
    },
}


def assess_source_credibility(url: str | None) -> dict[str, Any]:
    """Assess source domain using registry and suffix heuristics."""
    domain = urlparse(url or "").netloc.lower()
    domain = domain.removeprefix("www.")

    # Check manually registered domains and their subdomains.
    for registered_domain, details in SOURCE_REGISTRY.items():
        if domain == registered_domain or domain.endswith("." + registered_domain):
            return {
                "domain": domain,
                "source_type": details["type"],
                "assessment": details["assessment"],
                "reason": details["reason"],
            }

    # Official government domains.
    if (
        domain.endswith(".gov")
        or domain.endswith(".gov.in")
        or domain.endswith(".nic.in")
    ):
        return {
            "domain": domain,
            "source_type": "Government",
            "assessment": "Higher-authority candidate",
            "reason": "Official government domain; authority depends on the subject.",
        }

    # Academic institutions.
    if domain.endswith(".edu") or domain.endswith(".ac.in"):
        return {
            "domain": domain,
            "source_type": "Academic institution",
            "assessment": "Higher-authority candidate",
            "reason": "Academic domain; individual content still requires evaluation.",
        }

    # Commercial / unclassified websites.
    if domain:
        return {
            "domain": domain,
            "source_type": "Unclassified / potentially commercial",
            "assessment": "Unverified",
            "reason": "Publisher credibility and editorial standards have not been established.",
        }

    return {
        "domain": None,
        "source_type": "Unknown",
        "assessment": "Unverified",
        "reason": "A valid source domain could not be identified.",
    }
