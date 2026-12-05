"""Unit tests for Stage 7: `src.explanation` and `src.report_builder`.

Note: Qwen-dependent tests use `MockQwenService` (`is_mock=True`) to verify
prompt construction, JSON parsing, validation rules, and fallback behavior.
They do NOT constitute real Qwen2.5-3B-Instruct inference validation.
"""

from __future__ import annotations

import json

import pytest

from src.aggregation import generate_final_verification_result
from src.explanation import (
    REQUIRED_KEYS,
    build_explanation_prompt,
    create_verified_explanation,
    generate_fallback_explanation,
    generate_qwen_explanation,
    validate_qwen_explanation,
)
from src.qwen_service import MockQwenService
from src.report_builder import (
    build_evidence_package,
    build_explanation_context,
    build_verification_report,
)


def _sample_context(evidence_strength: str = "LOW") -> dict:
    return {
        "claim": "Samajwadi Party initially offered Congress 26 seats.",
        "verdict": "SUPPORTED",
        "evidence_strength": evidence_strength,
        "evidence_summary": {
            "supporting_articles": [
                {
                    "title": "Seat talks update",
                    "publisher": "news1.com",
                    "passage": "Samajwadi Party offered Congress 26 seats in UP talks.",
                    "source_assessment": "Unverified",
                },
                {
                    "title": "UP alliance report",
                    "publisher": "news2.com",
                    "passage": "Reports say SP initially offered 26 seats to Congress.",
                    "source_assessment": "Unverified",
                },
            ],
            "refuting_articles": [],
            "insufficient_articles": [],
        },
        "publisher_summary": {
            "total_articles": 2,
            "distinct_publisher_domains": 2,
            "independence_status": (
                "Not established — distinct publisher domains do not prove "
                "independent reporting."
            ),
            "supporting_publishers": ["news1.com", "news2.com"],
            "refuting_publishers": [],
            "mixed_publishers": [],
        },
        "limitations": [
            "Retrieved sources include assessments marked Unverified.",
            "Distinct publisher domains do not establish independent reporting.",
        ],
    }


def _valid_explanation() -> dict[str, str]:
    return {
        "summary": "The claim received a SUPPORTED verdict with LOW evidence strength.",
        "supporting_evidence": (
            "Both news1.com and news2.com report that Samajwadi Party initially "
            "offered Congress 26 seats."
        ),
        "contradicting_evidence": (
            "No contradicting evidence was found in the retrieved material."
        ),
        "reasoning": (
            "The retrieved passages match the entity, party, and 26-seat figure in the claim."
        ),
        "limitations": (
            "Evidence strength is LOW because the sources are marked Unverified, "
            "and distinct domains do not prove independent reporting."
        ),
        "conclusion": (
            "The verdict is SUPPORTED, though evidence strength remains LOW."
        ),
    }


class TestExplanationPromptAndGeneration:
    def test_build_explanation_prompt_includes_rules_and_context(self) -> None:
        ctx = _sample_context()
        prompt = build_explanation_prompt(ctx)
        assert "The supplied verdict is final. Never change it." in prompt
        assert "Different publisher domains do not prove independent reporting." in prompt
        assert "Samajwadi Party initially offered Congress 26 seats." in prompt
        assert "explicitly cite every publisher name" in prompt
        assert "supplied evidence_strength label" in prompt

    def test_build_explanation_prompt_checklist_includes_all_publishers(self) -> None:
        ctx = _sample_context()
        ctx["evidence_summary"]["supporting_articles"].append(
            {
                "title": "Social post",
                "publisher": "instagram.com",
                "passage": "Post text.",
                "source_assessment": "Limited reliability",
            }
        )
        ctx["evidence_summary"]["refuting_articles"].append(
            {
                "title": "Counter article",
                "publisher": "testbook.com",
                "passage": "Counter text.",
                "source_assessment": "Unverified",
            }
        )
        prompt = build_explanation_prompt(ctx)
        assert "PUBLISHER CITATION CHECKLIST" in prompt
        assert "news1.com, news2.com, instagram.com" in prompt
        assert "testbook.com" in prompt

    @pytest.mark.parametrize("strength", ["LOW", "MODERATE", "HIGH"])
    def test_build_explanation_prompt_reflects_dynamic_evidence_strength(
        self, strength: str
    ) -> None:
        ctx = _sample_context(strength)
        prompt = build_explanation_prompt(ctx)
        assert (
            f'Evidence strength label that MUST appear verbatim in "summary" or "limitations": {strength}'
            in prompt
        )

    def test_generate_qwen_explanation_extracts_json_from_mock(self) -> None:
        payload = _valid_explanation()
        mock_qwen = MockQwenService(
            responder=lambda _m, _t: f"Here is the JSON:\n{json.dumps(payload)}"
        )
        assert mock_qwen.is_mock is True

        result = generate_qwen_explanation(_sample_context(), mock_qwen)
        assert result == payload
        assert mock_qwen.call_history[0]["max_new_tokens"] == 700

    def test_generate_qwen_explanation_raises_on_invalid_json(self) -> None:
        mock_qwen = MockQwenService(responder=lambda _m, _t: "Not JSON at all.")
        with pytest.raises(ValueError, match="valid JSON object"):
            generate_qwen_explanation(_sample_context(), mock_qwen)


class TestValidateQwenExplanation:
    def test_valid_explanation_passes(self) -> None:
        is_valid, errors = validate_qwen_explanation(
            _valid_explanation(), _sample_context("LOW")
        )
        assert is_valid is True
        assert errors == []

    def test_moderate_strength_does_not_fail_on_overconfident_check(self) -> None:
        ctx = _sample_context("MODERATE")
        is_valid, errors = validate_qwen_explanation(_valid_explanation(), ctx)
        assert is_valid is True
        assert errors == []

    def test_rejects_missing_keys_and_non_dict(self) -> None:
        ok, errs = validate_qwen_explanation("plain text", _sample_context())
        assert ok is False and "not a JSON dictionary" in errs[0]

        partial = _valid_explanation()
        del partial["conclusion"]
        ok2, errs2 = validate_qwen_explanation(partial, _sample_context())
        assert ok2 is False
        assert "Missing or unexpected JSON keys." in errs2

    def test_rejects_overconfident_language_when_low_strength(self) -> None:
        bad = _valid_explanation()
        bad["summary"] = "The evidence strongly supports and conclusively confirms the claim."
        ok, errs = validate_qwen_explanation(bad, _sample_context("LOW"))
        assert ok is False
        assert any("Overconfident statement detected" in e for e in errs)

    def test_rejects_unsupported_independence_and_unknown_domains(self) -> None:
        bad = _valid_explanation()
        bad["reasoning"] = "Independent reporting is established across outlets."
        bad["supporting_evidence"] = (
            "news1.com, news2.com, and fabricated.org report the offer."
        )
        ok, errs = validate_qwen_explanation(bad, _sample_context("LOW"))
        assert ok is False
        assert "Unsupported independent-reporting claim." in errs
        assert any("Unrecognized publisher/domain references" in e for e in errs)

    def test_rejects_missing_low_evidence_strength_acknowledgment(self) -> None:
        bad = {
            "summary": "The claim received a SUPPORTED verdict.",
            "supporting_evidence": "news1.com and news2.com report the offer.",
            "contradicting_evidence": "No contradicting evidence was found in the retrieved material.",
            "reasoning": "The passages align with the claim.",
            "limitations": "Sources are marked Unverified and domains do not prove independence.",
            "conclusion": "The verdict is SUPPORTED.",
        }
        ok, errs = validate_qwen_explanation(bad, _sample_context("LOW"))
        assert ok is False
        assert "LOW evidence strength must be acknowledged." in errs

    def test_rejects_missing_absent_contradiction_statement(self) -> None:
        bad = _valid_explanation()
        bad["contradicting_evidence"] = "Nothing else."
        ok, errs = validate_qwen_explanation(bad, _sample_context("LOW"))
        assert ok is False
        assert "Missing statement about absent contradicting evidence." in errs


class TestFallbackAndCreateVerifiedExplanation:
    def test_generate_fallback_explanation_has_six_required_keys(self) -> None:
        fb = generate_fallback_explanation(_sample_context("LOW"))
        assert set(fb.keys()) == REQUIRED_KEYS
        assert "SUPPORTED" in fb["summary"]
        assert "LOW" in fb["summary"]
        assert "news1.com" in fb["supporting_evidence"]
        assert "No contradicting evidence was found" in fb["contradicting_evidence"]

    def test_fallback_explanation_communicates_claim_evidence_and_limitations(
        self,
    ) -> None:
        ctx = {
            "claim": "Sample claim about an office.",
            "verdict": "INSUFFICIENT EVIDENCE",
            "evidence_strength": "LOW",
            "evidence_summary": {
                "supporting_articles": [],
                "refuting_articles": [
                    {
                        "title": "Profile",
                        "publisher": "example.org",
                        "passage": "Official profile states a different person holds the office.",
                        "source_assessment": "Unverified",
                    }
                ],
                "insufficient_articles": [],
            },
            "publisher_summary": {"independence_status": "Not established"},
            "limitations": [
                "Retrieved sources include assessments marked Unverified."
            ],
        }
        fb = generate_fallback_explanation(ctx)
        assert "Sample claim about an office." in fb["summary"]
        assert "example.org" in fb["reasoning"]
        assert "Official profile states a different person holds the office." in fb["reasoning"]
        assert "Unverified" in fb["limitations"]
        assert "INSUFFICIENT EVIDENCE" in fb["conclusion"]

    def test_create_verified_explanation_uses_qwen_when_valid(self) -> None:
        mock_qwen = MockQwenService(
            responder=lambda _m, _t: json.dumps(_valid_explanation())
        )
        res = create_verified_explanation(_sample_context("LOW"), mock_qwen)
        assert res["generation_method"] == "Qwen"
        assert res["validation_status"] == "Passed"
        assert res["validation_errors"] == []

    def test_create_verified_explanation_falls_back_on_invalid_json(self) -> None:
        mock_qwen = MockQwenService(responder=lambda _m, _t: "invalid json")
        res = create_verified_explanation(_sample_context("LOW"), mock_qwen)
        assert res["generation_method"] == "Python Fallback"
        assert res["validation_status"] == "Fallback"
        assert set(res["explanation"].keys()) == REQUIRED_KEYS

    def test_create_verified_explanation_falls_back_on_overconfident_qwen(self) -> None:
        bad = _valid_explanation()
        bad["summary"] = "This strongly supports the claim."
        mock_qwen = MockQwenService(responder=lambda _m, _t: json.dumps(bad))

        res = create_verified_explanation(_sample_context("LOW"), mock_qwen)
        assert res["generation_method"] == "Python Fallback"
        assert res["validation_status"] == "Fallback"
        assert any("Overconfident statement detected" in e for e in res["validation_errors"])

    def test_create_verified_explanation_falls_back_when_no_qwen_service(self) -> None:
        res = create_verified_explanation(_sample_context("LOW"), qwen_service=None)
        assert res["generation_method"] == "Python Fallback"
        assert res["validation_status"] == "Fallback"

    def test_create_verified_explanation_records_exception_in_validation_errors(
        self,
    ) -> None:
        def failing_responder(_m, _t):
            raise RuntimeError("Colab endpoint timeout")

        mock_qwen = MockQwenService(responder=failing_responder)
        res = create_verified_explanation(_sample_context("LOW"), mock_qwen)
        assert res["generation_method"] == "Python Fallback"
        assert res["validation_status"] == "Fallback"
        assert res["validation_errors"] == [
            "Qwen generation failed: Colab endpoint timeout"
        ]


class TestReportBuilder:
    def test_builds_package_report_and_explanation_context(self) -> None:
        verification_results = [
            {
                "title": "Article A",
                "url": "https://www.news1.com/a",
                "passage": "Samajwadi Party offered Congress 26 seats.",
                "prediction": "SUPPORTED",
                "relevance_score": 0.88,
                "probabilities": {"REFUTED": 0.01, "SUPPORTED": 0.98, "NEI": 0.01},
                "source_assessment": "Unverified",
            }
        ]
        final_ver = {
            "final_verdict": "INSUFFICIENT EVIDENCE",
            "evidence_strength": "LOW",
            "total_articles": 1,
            "distinct_publisher_domains": 1,
            "supporting_publishers": ["news1.com"],
            "refuting_publishers": [],
            "mixed_publishers": [],
        }

        pkg = build_evidence_package("Claim", verification_results, final_ver)
        assert pkg["publisher_summary"]["distinct_publisher_domains"] == 1
        assert "Not established" in pkg["publisher_summary"]["independence_status"]

        report = build_verification_report(pkg, explanation="pending")
        assert report["verdict"] == "INSUFFICIENT EVIDENCE"
        assert len(report["sources"]) == 1
        assert report["sources"][0]["publisher"] == "news1.com"

        ctx = build_explanation_context(report)
        assert ctx["verdict"] == "INSUFFICIENT EVIDENCE"
        assert len(ctx["evidence_summary"]["supporting_articles"]) == 1
        assert any("Unverified" in lim for lim in ctx["limitations"])

    def test_preserves_mixed_source_url_supporting_and_refuting_in_report_and_context(
        self,
    ) -> None:
        verification_results = [
            {
                "title": "RBI Question",
                "url": "https://testbook.com/rbi-mcq",
                "passage": "The headquarters of RBI is located in Mumbai.",
                "prediction": "SUPPORTED",
                "relevance_score": 0.93,
                "source_assessment": "Unverified",
            },
            {
                "title": "RBI Question",
                "url": "https://testbook.com/rbi-mcq",
                "passage": "Another supporting line from the same URL.",
                "prediction": "SUPPORTED",
                "relevance_score": 0.80,
                "source_assessment": "Unverified",
            },
            {
                "title": "RBI Question",
                "url": "https://testbook.com/rbi-mcq",
                "passage": "Option B says New Delhi.",
                "prediction": "REFUTED",
                "relevance_score": 0.65,
                "source_assessment": "Unverified",
            },
        ]

        final_ver = generate_final_verification_result(verification_results)
        assert final_ver["final_verdict"] == "INSUFFICIENT EVIDENCE"
        assert final_ver["mixed_publishers"] == ["testbook.com"]

        pkg = build_evidence_package(
            "The Reserve Bank of India is headquartered in Mumbai.",
            verification_results,
            final_ver,
        )
        report = build_verification_report(pkg)

        assert len(report["sources"]) == 2
        assert [s["verdict"] for s in report["sources"]] == ["SUPPORTED", "REFUTED"]
        assert all(s["is_mixed_source"] is True for s in report["sources"])

        ctx = build_explanation_context(report)
        assert len(ctx["evidence_summary"]["supporting_articles"]) == 1
        assert len(ctx["evidence_summary"]["refuting_articles"]) == 1
        assert len(ctx["mixed_sources"]) == 1
        assert ctx["mixed_sources"][0]["verdicts"] == ["SUPPORTED", "REFUTED"]
        assert any("both supporting and refuting" in lim for lim in ctx["limitations"])

        fb = generate_fallback_explanation(ctx)
        assert "Option B says New Delhi." in fb["contradicting_evidence"]
        assert "No contradicting evidence" not in fb["contradicting_evidence"]
