"""Unit tests for Stage 6: `src.aggregation`.

Note: These tests use synthetic passage-level verification records to verify
aggregation rules, URL/domain grouping, and evidence strength logic. They do
NOT constitute an end-to-end pipeline run.
"""

from __future__ import annotations

from src.aggregation import (
    aggregate_source_results,
    assess_evidence_strength,
    generate_final_verification_result,
    normalize_prediction,
    normalize_source_assessment,
    normalize_url,
)


class TestNormalizationHelpers:
    def test_normalize_url_handles_markdown_www_and_trailing_slash(self) -> None:
        assert (
            normalize_url("[https://www.Example.COM/news/story/.]")
            == "https://example.com/news/story"
        )
        assert normalize_url("") is None
        assert normalize_url("not-a-url") is None

    def test_normalize_prediction_aliases(self) -> None:
        assert normalize_prediction("entailment") == "SUPPORTED"
        assert normalize_prediction("contradiction") == "REFUTED"
        assert normalize_prediction(None) == "NEI"
        assert normalize_prediction("other") == "NEI"

    def test_normalize_source_assessment_categories(self) -> None:
        assert (
            normalize_source_assessment("Higher-authority candidate")
            == "Higher-authority candidate"
        )
        assert normalize_source_assessment("low-confidence") == "Low-confidence"
        assert normalize_source_assessment("Limited reliability") == "Low-confidence"
        assert (
            normalize_source_assessment("Needs corroboration")
            == "Needs corroboration"
        )
        assert normalize_source_assessment("Something else") == "Unverified"


class TestAggregationVerdicts:
    def test_two_supporting_domains_yields_supported(self) -> None:
        records = [
            {
                "url": "https://www.pib.gov.in/release/1",
                "passage": "The Ministry confirmed the policy took effect in May.",
                "prediction": "SUPPORTED",
                "source_assessment": "Higher-authority candidate",
            },
            {
                "url": "https://reuters.com/world/india/policy",
                "passage": "Official filings show the policy started in May.",
                "prediction": "SUPPORTED",
                "source_assessment": "Higher-authority candidate",
            },
        ]

        res = generate_final_verification_result(records)
        assert res["final_verdict"] == "SUPPORTED"
        assert res["evidence_strength"] == "MODERATE"
        assert res["total_articles"] == 2
        assert res["distinct_publisher_domains"] == 2
        assert sorted(res["supporting_publishers"]) == ["pib.gov.in", "reuters.com"]

    def test_single_supporting_domain_yields_insufficient_evidence(self) -> None:
        records = [
            {
                "url": "https://news1.com/article-1",
                "passage": "First article from news1 supporting the claim.",
                "prediction": "SUPPORTED",
                "source_assessment": "Unverified",
            },
            {
                "url": "https://www.news1.com/article-2",
                "passage": "Second article from same domain news1 supporting the claim.",
                "prediction": "SUPPORTED",
                "source_assessment": "Unverified",
            },
        ]

        res = generate_final_verification_result(records)
        assert res["final_verdict"] == "INSUFFICIENT EVIDENCE"
        assert res["evidence_strength"] == "LOW"
        assert res["total_articles"] == 2
        assert res["distinct_publisher_domains"] == 1

    def test_two_refuting_domains_yields_refuted(self) -> None:
        records = [
            {
                "url": "https://factcheck1.org/check",
                "passage": "Official records show the claim is false.",
                "prediction": "REFUTED",
                "source_assessment": "Higher-authority candidate",
            },
            {
                "url": "https://news2.com/debunk",
                "passage": "Authorities denied the viral statement.",
                "prediction": "REFUTED",
                "source_assessment": "Unverified",
            },
        ]

        res = generate_final_verification_result(records)
        assert res["final_verdict"] == "REFUTED"
        assert res["evidence_strength"] == "LIMITED"
        assert sorted(res["refuting_publishers"]) == ["factcheck1.org", "news2.com"]

    def test_conflicting_domains_yields_conflicting_evidence(self) -> None:
        records = [
            {
                "url": "https://support-site.com/a",
                "passage": "Report says the proposal was approved.",
                "prediction": "SUPPORTED",
                "source_assessment": "Unverified",
            },
            {
                "url": "https://refute-site.com/b",
                "passage": "Spokesperson says the proposal was rejected.",
                "prediction": "REFUTED",
                "source_assessment": "Unverified",
            },
        ]

        res = generate_final_verification_result(records)
        assert res["final_verdict"] == "CONFLICTING EVIDENCE"
        assert res["supporting_publishers"] == ["support-site.com"]
        assert res["refuting_publishers"] == ["refute-site.com"]

    def test_two_unverified_supporting_domains_yield_insufficient_evidence(
        self,
    ) -> None:
        records = [
            {
                "url": "https://blog1.com/post",
                "passage": "Blog 1 claims the policy is active.",
                "prediction": "SUPPORTED",
                "source_assessment": "Unverified",
            },
            {
                "url": "https://blog2.com/post",
                "passage": "Blog 2 also claims the policy is active.",
                "prediction": "SUPPORTED",
                "source_assessment": "Unverified",
            },
        ]

        res = generate_final_verification_result(records)
        assert res["final_verdict"] == "INSUFFICIENT EVIDENCE"
        assert res["evidence_strength"] == "LOW"
        assert res["credibility_summary"]["unverified_publishers"] == 2

    def test_two_low_confidence_supporting_domains_yield_insufficient_evidence(
        self,
    ) -> None:
        records = [
            {
                "url": "https://reddit.com/r/news/1",
                "passage": "Reddit user claims the policy is active.",
                "prediction": "SUPPORTED",
                "source_assessment": "Limited reliability",
            },
            {
                "url": "https://x.com/user/status/2",
                "passage": "X post claims the policy is active.",
                "prediction": "SUPPORTED",
                "source_assessment": "Limited reliability",
            },
        ]

        res = generate_final_verification_result(records)
        assert res["final_verdict"] == "INSUFFICIENT EVIDENCE"
        assert res["evidence_strength"] == "LOW"
        assert res["credibility_summary"]["low_confidence_publishers"] == 2

    def test_higher_authority_plus_low_confidence_does_not_yield_supported(
        self,
    ) -> None:
        records = [
            {
                "url": "https://www.rbi.org.in/press/1",
                "passage": "RBI circular confirms the policy.",
                "prediction": "SUPPORTED",
                "source_assessment": "Higher-authority candidate",
            },
            {
                "url": "https://reddit.com/r/india/2",
                "passage": "Reddit post repeats the RBI circular.",
                "prediction": "SUPPORTED",
                "source_assessment": "Limited reliability",
            },
        ]

        res = generate_final_verification_result(records)
        assert res["final_verdict"] == "INSUFFICIENT EVIDENCE"
        assert res["evidence_strength"] == "LIMITED"
        assert res["credibility_summary"]["low_confidence_publishers"] == 1

    def test_low_confidence_supporting_does_not_create_conflict_against_reliable_refuters(
        self,
    ) -> None:
        records = [
            {
                "url": "https://facebook.com/post/1",
                "passage": "Social post appears to support.",
                "prediction": "SUPPORTED",
                "source_assessment": "Limited reliability",
            },
            {
                "url": "https://www.pib.gov.in/release/1",
                "passage": "Official government record refutes the claim.",
                "prediction": "REFUTED",
                "source_assessment": "Higher-authority candidate",
            },
            {
                "url": "https://reuters.com/factcheck/1",
                "passage": "News report refutes the claim.",
                "prediction": "REFUTED",
                "source_assessment": "Higher-authority candidate",
            },
        ]
        res = generate_final_verification_result(records)
        assert res["final_verdict"] == "REFUTED"
        assert res["evidence_strength"] == "LIMITED"

    def test_low_confidence_refuting_does_not_create_conflict_against_reliable_supporters(
        self,
    ) -> None:
        records = [
            {
                "url": "https://reddit.com/r/news/1",
                "passage": "Forum comment disputes the claim.",
                "prediction": "REFUTED",
                "source_assessment": "Limited reliability",
            },
            {
                "url": "https://www.rbi.org.in/press/1",
                "passage": "RBI circular confirms the policy.",
                "prediction": "SUPPORTED",
                "source_assessment": "Higher-authority candidate",
            },
            {
                "url": "https://www.pib.gov.in/press/2",
                "passage": "PIB release confirms the policy.",
                "prediction": "SUPPORTED",
                "source_assessment": "Higher-authority candidate",
            },
        ]
        res = generate_final_verification_result(records)
        assert res["final_verdict"] == "SUPPORTED"
        assert res["evidence_strength"] == "LIMITED"

    def test_only_low_confidence_evidence_yields_insufficient_evidence(self) -> None:
        records = [
            {
                "url": "https://facebook.com/post/1",
                "passage": "Facebook post supports.",
                "prediction": "SUPPORTED",
                "source_assessment": "Limited reliability",
            },
            {
                "url": "https://x.com/user/2",
                "passage": "X post refutes.",
                "prediction": "REFUTED",
                "source_assessment": "Limited reliability",
            },
        ]
        res = generate_final_verification_result(records)
        assert res["final_verdict"] == "INSUFFICIENT EVIDENCE"
        assert res["evidence_strength"] == "LOW"

    def test_mixed_passages_within_article_yields_insufficient_evidence(self) -> None:
        records = [
            {
                "url": "https://site1.com/story",
                "passage": "First passage supports the claim.",
                "prediction": "SUPPORTED",
                "source_assessment": "Unverified",
            },
            {
                "url": "https://site1.com/story",
                "passage": "Second passage refutes the claim.",
                "prediction": "REFUTED",
                "source_assessment": "Unverified",
            },
            {
                "url": "https://site2.com/story",
                "passage": "Another domain supports the claim.",
                "prediction": "SUPPORTED",
                "source_assessment": "Unverified",
            },
        ]

        res = generate_final_verification_result(records)
        assert res["final_verdict"] == "INSUFFICIENT EVIDENCE"
        assert res["mixed_publishers"] == ["site1.com"]
        assert res["supporting_publishers"] == ["site2.com"]

    def test_nei_only_and_empty_records(self) -> None:
        nei_res = generate_final_verification_result(
            [
                {
                    "url": "https://site1.com/a",
                    "passage": "Background information only.",
                    "prediction": "NEI",
                    "source_assessment": "Unverified",
                }
            ]
        )
        assert nei_res["final_verdict"] == "INSUFFICIENT EVIDENCE"
        assert nei_res["evidence_strength"] == "LOW"

        empty_res = generate_final_verification_result([])
        assert empty_res["final_verdict"] == "INSUFFICIENT EVIDENCE"
        assert empty_res["evidence_strength"] == "NO EVIDENCE"
        assert empty_res["distinct_publisher_domains"] == 0

    def test_deduplicates_identical_passages_and_skips_missing_urls(self) -> None:
        records = [
            {
                "url": "https://site1.com/a",
                "passage": "Same   passage text.",
                "prediction": "SUPPORTED",
            },
            {
                "url": "https://site1.com/a",
                "passage": "same passage text.",
                "prediction": "SUPPORTED",
            },
            {
                "url": None,
                "passage": "No URL should be ignored.",
                "prediction": "REFUTED",
            },
        ]
        sources = aggregate_source_results(records)
        assert len(sources) == 1
        assert sources[0]["passage_count"] == 1
        assert sources[0]["prediction_counts"] == {
            "SUPPORTED": 1,
            "REFUTED": 0,
            "NEI": 0,
        }


class TestAssessEvidenceStrength:
    def test_no_evidence_when_publisher_details_empty(self) -> None:
        res = assess_evidence_strength({"publisher_details": {}})
        assert res == {
            "evidence_strength": "NO EVIDENCE",
            "higher_authority_candidates": 0,
            "unverified_publishers": 0,
            "low_confidence_publishers": 0,
        }

    def test_low_strength_with_unverified_and_low_confidence_publishers(self) -> None:
        res = assess_evidence_strength(
            {
                "publisher_details": {
                    "blog1.com": {"assessments": ["Unverified"]},
                    "social.com": {"assessments": ["Low-confidence"]},
                }
            }
        )
        assert res == {
            "evidence_strength": "LOW",
            "higher_authority_candidates": 0,
            "unverified_publishers": 1,
            "low_confidence_publishers": 1,
        }

    def test_limited_strength_with_one_higher_authority_candidate(self) -> None:
        res = assess_evidence_strength(
            {
                "publisher_details": {
                    "pib.gov.in": {"assessments": ["Higher-authority candidate"]},
                    "news1.com": {"assessments": ["Unverified"]},
                }
            }
        )
        assert res == {
            "evidence_strength": "LIMITED",
            "higher_authority_candidates": 1,
            "unverified_publishers": 1,
            "low_confidence_publishers": 0,
        }

    def test_limited_strength_when_two_higher_authority_but_low_confidence_present(
        self,
    ) -> None:
        res = assess_evidence_strength(
            {
                "publisher_details": {
                    "pib.gov.in": {"assessments": ["Higher-authority candidate"]},
                    "mit.edu": {"assessments": ["Higher-authority candidate"]},
                    "rumor.example": {"assessments": ["Low-confidence"]},
                }
            }
        )
        assert res == {
            "evidence_strength": "LIMITED",
            "higher_authority_candidates": 2,
            "unverified_publishers": 0,
            "low_confidence_publishers": 1,
        }

    def test_moderate_strength_requires_two_higher_authority_and_zero_low_confidence(
        self,
    ) -> None:
        res = assess_evidence_strength(
            {
                "publisher_details": {
                    "pib.gov.in": {"assessments": ["Higher-authority candidate"]},
                    "mit.edu": {
                        "assessments": ["Higher-authority candidate", "Unverified"]
                    },
                    "news1.com": {"assessments": ["Unverified"]},
                }
            }
        )
        assert res == {
            "evidence_strength": "MODERATE",
            "higher_authority_candidates": 2,
            "unverified_publishers": 1,
            "low_confidence_publishers": 0,
        }

    def test_evidence_strength_remains_independent_of_claim_verdict(self) -> None:
        # CONFLICTING EVIDENCE verdict can still have LOW evidence strength
        conflicting_low = generate_final_verification_result(
            [
                {
                    "url": "https://blog1.com/post",
                    "passage": "Claim is true according to blog1.",
                    "prediction": "SUPPORTED",
                    "source_assessment": "Unverified",
                },
                {
                    "url": "https://blog2.com/post",
                    "passage": "Claim is false according to blog2.",
                    "prediction": "REFUTED",
                    "source_assessment": "Unverified",
                },
            ]
        )
        assert conflicting_low["final_verdict"] == "CONFLICTING EVIDENCE"
        assert conflicting_low["evidence_strength"] == "LOW"

        # INSUFFICIENT EVIDENCE verdict can still have MODERATE evidence strength
        insufficient_moderate = generate_final_verification_result(
            [
                {
                    "url": "https://pib.gov.in/release",
                    "passage": "Related government announcement without direct entailment.",
                    "prediction": "NEI",
                    "source_assessment": "Higher-authority candidate",
                },
                {
                    "url": "https://mit.edu/study",
                    "passage": "Related academic study without direct entailment.",
                    "prediction": "NEI",
                    "source_assessment": "Higher-authority candidate",
                },
            ]
        )
        assert insufficient_moderate["final_verdict"] == "INSUFFICIENT EVIDENCE"
        assert insufficient_moderate["evidence_strength"] == "MODERATE"
