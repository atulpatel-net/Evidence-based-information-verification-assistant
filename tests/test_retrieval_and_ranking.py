"""Unit tests for Stage 4: evidence_retriever, evidence_ranker, and source_assessment.

Note: `TavilyEvidenceClient` and `score_passage_relevance` tests use mocked
Tavily responses and a mocked SentenceTransformer embedder so tests run offline
without API calls or model downloads. They do NOT constitute live Tavily
retrieval validation.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch

from src.evidence_ranker import (
    PassageRanker,
    deduplicate_passages,
    enhance_relevance_scores,
    filter_candidate_passages,
    filter_direct_evidence,
    filter_duplicate_evidence,
    filter_relevant_passages,
    score_passage_relevance,
    select_relevant_evidence,
    split_into_passages,
)
from src.evidence_retriever import TavilyEvidenceClient, retrieve_evidence
from src.source_assessment import assess_source_credibility


class TestTavilyEvidenceRetriever:
    def test_requires_api_key_when_not_configured(self, monkeypatch) -> None:
        monkeypatch.setenv("TAVILY_API_KEY", "")
        with pytest.raises(ValueError, match="TAVILY_API_KEY is not configured"):
            TavilyEvidenceClient()

    def test_retrieve_evidence_normalizes_mocked_tavily_results(self) -> None:
        mock_client = MagicMock()
        mock_client.search.return_value = {
            "results": [
                {
                    "title": "Sample Article",
                    "url": "https://example.com/article",
                    "content": "Samajwadi Party offered Congress 26 seats.",
                    "score": 0.91,
                    "raw_content": "ignored",
                }
            ]
        }

        results = retrieve_evidence(
            "Samajwadi Party offered Congress 26 seats",
            max_results=3,
            tavily_client=mock_client,
        )

        mock_client.search.assert_called_once_with(
            query="Samajwadi Party offered Congress 26 seats",
            max_results=3,
        )
        assert results == [
            {
                "title": "Sample Article",
                "url": "https://example.com/article",
                "content": "Samajwadi Party offered Congress 26 seats.",
                "score": 0.91,
            }
        ]

    def test_retrieve_evidence_handles_empty_results(self) -> None:
        mock_client = MagicMock()
        mock_client.search.return_value = {"results": []}

        assert retrieve_evidence("Some claim", tavily_client=mock_client) == []


class TestEvidenceDeduplicationAndSplitting:
    def test_filter_duplicate_evidence_sorts_dedupes_url_domain_and_content(
        self,
    ) -> None:
        raw = [
            {
                "title": "Low score",
                "url": "https://www.news1.com/a",
                "content": "Samajwadi Party offered Congress 26 seats in UP.",
                "score": 0.5,
            },
            {
                "title": "High score",
                "url": "https://news1.com/b",
                "content": "Different article from same domain news1.",
                "score": 0.95,
            },
            {
                "title": "Near duplicate content",
                "url": "https://news2.com/a",
                "content": "Different article from same domain news1!",
                "score": 0.90,
            },
            {
                "title": "Distinct domain & content",
                "url": "https://news3.com/a",
                "content": "The Election Commission announced polling dates.",
                "score": 0.80,
            },
            {
                "title": "Invalid URL",
                "url": "not-a-url",
                "content": "Should be skipped because domain is empty.",
                "score": 0.99,
            },
        ]

        filtered = filter_duplicate_evidence(raw, max_sources=5)
        urls = [item["url"] for item in filtered]
        assert urls == ["https://news1.com/b", "https://news3.com/a"]

    def test_split_into_passages_preserves_metadata_and_drops_short_passages(
        self,
    ) -> None:
        evidence = [
            {
                "title": "Report",
                "url": "https://example.gov.in/report",
                "score": 0.88,
                "source_type": "Government",
                "source_assessment": "Higher-authority candidate",
                "source_reason": "Official government domain",
                "content": (
                    "Short.\n\n"
                    "The Ministry of Finance released the annual economic survey today. "
                    "GDP growth was projected at 6.5 percent for the fiscal year."
                ),
            }
        ]

        passages = split_into_passages(evidence, sentences_per_passage=2)
        assert len(passages) == 1
        assert passages[0]["url"] == "https://example.gov.in/report"
        assert passages[0]["source_assessment"] == "Higher-authority candidate"
        assert "annual economic survey today" in passages[0]["passage"]


class TestRelevanceScoringAndSelection:
    def test_score_passage_relevance_with_mocked_embedder(self) -> None:
        mock_model = MagicMock()
        mock_model.encode.side_effect = [
            torch.tensor([1.0, 0.0]),
            torch.tensor([[0.2, 0.98], [0.95, 0.31]]),
        ]
        passages = [
            {"passage": "Unrelated passage about weather conditions in Delhi."},
            {"passage": "Relevant passage matching the claim closely."},
        ]

        scored = score_passage_relevance(
            "Relevant claim",
            passages,
            relevance_model=mock_model,
        )

        assert scored[0]["passage"].startswith("Relevant passage")
        assert scored[0]["relevance_score"] > scored[1]["relevance_score"]

    def test_score_passage_relevance_empty_list(self) -> None:
        assert score_passage_relevance("Claim", [], relevance_model=MagicMock()) == []

    def test_filter_relevant_passages_splits_by_threshold(self) -> None:
        scored = [
            {"passage": "High", "relevance_score": 0.72},
            {"passage": "Low", "relevance_score": 0.35},
        ]
        relevant, discarded = filter_relevant_passages(scored, min_score=0.50)
        assert len(relevant) == 1 and relevant[0]["passage"] == "High"
        assert len(discarded) == 1 and discarded[0]["passage"] == "Low"

    def test_enhance_relevance_scores_rewards_entity_and_number_matches(self) -> None:
        scored = [
            {
                "passage": "Congress received an offer of 17 seats in the state.",
                "relevance_score": 0.75,
            },
            {
                "passage": "Samajwadi Party offered Congress 26 seats in the talks.",
                "relevance_score": 0.75,
            },
        ]
        enhanced = enhance_relevance_scores(
            scored, "Samajwadi Party offered Congress 26 seats."
        )
        assert "26 seats" in enhanced[0]["passage"]
        assert enhanced[0]["number_score"] == 1.0
        assert enhanced[0]["enhanced_score"] > enhanced[1]["enhanced_score"]

    def test_select_relevant_evidence_enforces_overlap_and_relation_match(self) -> None:
        claim = "Samajwadi Party offered Congress 26 seats."
        scored = [
            {
                "passage": "Samajwadi Party offered Congress 26 seats during alliance talks.",
                "relevance_score": 0.82,
            },
            {
                "passage": "Samajwadi Party and Congress held alliance talks in Lucknow.",
                "relevance_score": 0.85,  # lacks relation verb 'offer*'
            },
            {
                "passage": "Samajwadi Party offered seats.",
                "relevance_score": 0.25,  # below min_similarity
            },
        ]
        selected = select_relevant_evidence(
            scored, claim, min_similarity=0.40, max_passages=20
        )
        assert len(selected) == 1
        assert "offered" in selected[0]["passage"]

    def test_deduplicate_passages_removes_near_duplicates(self) -> None:
        passages = [
            {"passage": "The Reserve Bank kept the repo rate unchanged at 6.5%."},
            {"passage": "The Reserve Bank kept the repo rate unchanged at 6.5 percent."},
            {"passage": "Inflation eased to 4.8 percent in the latest quarter."},
        ]
        unique = deduplicate_passages(passages, threshold=0.85)
        assert len(unique) == 2

    def test_filter_direct_evidence_keeps_directional_long_passages(self) -> None:
        results = [
            {
                "passage": "A" * 60,
                "prediction": "SUPPORTED",
                "relevance_score": 0.65,
            },
            {
                "passage": "B" * 60,
                "verdict": "REFUTED",
                "relevance_score": 0.55,
            },
            {
                "passage": "C" * 60,
                "prediction": "NEI",
                "relevance_score": 0.90,
            },
            {
                "passage": "Too short",
                "prediction": "SUPPORTED",
                "relevance_score": 0.90,
            },
        ]
        direct = filter_direct_evidence(results, min_relevance=0.40, min_length=50)
        assert len(direct) == 2
        assert [d["prediction"] for d in direct] == ["SUPPORTED", "REFUTED"]


class TestSourceAssessment:
    def test_registered_domain_and_subdomain(self) -> None:
        res = assess_source_credibility("https://en.wikipedia.org/wiki/India")
        assert res["domain"] == "en.wikipedia.org"
        assert res["source_type"] == "Reference"
        assert res["assessment"] == "Needs corroboration"

    def test_government_and_academic_suffixes(self) -> None:
        gov = assess_source_credibility("https://www.pib.gov.in/PressRelease.aspx")
        assert gov["source_type"] == "Government"
        assert gov["assessment"] == "Higher-authority candidate"

        edu = assess_source_credibility("https://iitb.ac.in/research")
        assert edu["source_type"] == "Academic institution"
        assert edu["assessment"] == "Higher-authority candidate"

    def test_unclassified_and_invalid_urls(self) -> None:
        commercial = assess_source_credibility("https://www.example.com/news")
        assert commercial["assessment"] == "Unverified"

        unknown = assess_source_credibility("")
        assert unknown["domain"] is None
        assert unknown["source_type"] == "Unknown"
        assert unknown["assessment"] == "Unverified"

    def test_nic_in_and_forum_domains_assessed_appropriately(self) -> None:
        nic = assess_source_credibility("https://presidentofindia.nic.in/")
        assert nic["source_type"] == "Government"
        assert nic["assessment"] == "Higher-authority candidate"

        hn = assess_source_credibility("https://news.ycombinator.com/item?id=40459959")
        assert hn["assessment"] == "Limited reliability"

    def test_split_into_passages_splits_ellipsis_fragments(self) -> None:
        evidence = [
            {
                "title": "Test",
                "url": "https://example.com/a",
                "content": (
                    "The President's role is [...] # President of india\n"
                    "Droupadi Murmu is the President of India, while Narendra Modi is Prime Minister."
                ),
            }
        ]
        passages = split_into_passages(evidence)
        texts = [p["passage"] for p in passages]
        assert len(texts) == 1
        assert "Droupadi Murmu is the President of India" in texts[0]
        assert "[...]" not in texts[0]

    def test_filter_duplicate_evidence_prefers_higher_authority_over_forums(self) -> None:
        raw = [
            {
                "title": "Forum joke",
                "url": "https://news.ycombinator.com/item?id=1",
                "content": "Forum joke content about India.",
                "score": 0.95,
            },
            {
                "title": "Official portal",
                "url": "https://www.pmindia.gov.in/en/",
                "content": "Official Prime Minister of India portal.",
                "score": 0.70,
            },
        ]
        filtered = filter_duplicate_evidence(raw, max_sources=1)
        assert len(filtered) == 1
        assert filtered[0]["url"] == "https://www.pmindia.gov.in/en/"

    def test_rbi_official_domain_trusted_and_lookalikes_rejected(self) -> None:
        official = assess_source_credibility("https://www.rbi.org.in/Scripts/AboutUsDisplay.aspx")
        assert official["domain"] == "rbi.org.in"
        assert official["assessment"] == "Higher-authority candidate"

        subdomain = assess_source_credibility("https://circulars.rbi.org.in/doc")
        assert subdomain["assessment"] == "Higher-authority candidate"

        lookalike1 = assess_source_credibility("https://fake-rbi.org.in/news")
        assert lookalike1["assessment"] == "Unverified"

        lookalike2 = assess_source_credibility("https://rbi.org.in.evil.com/phish")
        assert lookalike2["assessment"] == "Unverified"

    def test_select_relevant_evidence_filters_subject_and_boilerplate(self) -> None:
        claim = "Narendra Modi is the President of India."
        scored = [
            {
                "passage": "Prime Minister Narendra Modi leads the government of India.",
                "relevance_score": 0.85,
            },
            {
                "passage": "PM Modi addressed Parliament in India today.",
                "relevance_score": 0.78,
            },
            {
                "passage": "Droupadi Murmu is the President of India.",
                "relevance_score": 0.80,  # shares 'president' & 'india', lacks subject 'Modi'/'Narendra'
            },
            {
                "passage": "Legislature:Speaker:Om BirlaOfficial Resources:Government Directory: Find contact info for President of India Profile.",
                "relevance_score": 0.75,  # boilerplate directory
            },
        ]
        selected = select_relevant_evidence(scored, claim, min_similarity=0.40)
        texts = [p["passage"] for p in selected]
        assert len(texts) == 2
        assert "Narendra Modi" in texts[0]
        assert "PM Modi" in texts[1]

    def test_select_relevant_evidence_supports_acronym_alias_and_non_entity_claims(
        self,
    ) -> None:
        rbi_claim = "The Reserve Bank of India is the central bank of India."
        rbi_scored = [
            {
                "passage": "The RBI serves as the central bank of India.",
                "relevance_score": 0.85,
            }
        ]
        assert len(select_relevant_evidence(rbi_scored, rbi_claim)) == 1

        plain_claim = "Water boils at 100 degrees Celsius at sea level."
        plain_scored = [
            {
                "passage": "At sea level, pure water boils at 100 degrees Celsius.",
                "relevance_score": 0.90,
            }
        ]
        assert len(select_relevant_evidence(plain_scored, plain_claim)) == 1

    def test_prefiltering_produces_identical_selected_evidence_with_fewer_encodes(
        self,
    ) -> None:
        claim = "Narendra Modi is the President of India."
        passages = [
            {
                "title": "Valid 1",
                "url": "https://www.pib.gov.in/1",
                "passage": "Prime Minister Narendra Modi leads the government of India.",
                "source_assessment": "Higher-authority candidate",
            },
            {
                "title": "Valid 1 Dup",
                "url": "https://blog.example.com/1",
                "passage": "Prime Minister   Narendra Modi leads the government of India.",
                "source_assessment": "Unverified",
            },
            {
                "title": "Off-subject",
                "url": "https://example.com/2",
                "passage": "Droupadi Murmu is the President of India.",
                "source_assessment": "Unverified",
            },
            {
                "title": "Boilerplate",
                "url": "https://example.com/3",
                "passage": "Official Resources: Find contact information for the President of India.",
                "source_assessment": "Unverified",
            },
            {
                "title": "Valid 2",
                "url": "https://example.com/4",
                "passage": "PM Modi addressed Parliament in India today.",
                "source_assessment": "Unverified",
            },
        ]

        candidates = filter_candidate_passages(passages, claim)
        assert len(passages) == 5
        assert len(candidates) == 2
        assert candidates[0]["url"] == "https://www.pib.gov.in/1"

        # Assign identical scores in both paths and verify identical final selection
        score_map = {
            "Prime Minister Narendra Modi leads the government of India.": 0.85,
            "Prime Minister   Narendra Modi leads the government of India.": 0.85,
            "Droupadi Murmu is the President of India.": 0.80,
            "Official Resources: Find contact information for the President of India.": 0.75,
            "PM Modi addressed Parliament in India today.": 0.78,
        }
        full_scored = [{**p, "relevance_score": score_map[p["passage"]]} for p in passages]
        pre_scored = [{**p, "relevance_score": score_map[p["passage"]]} for p in candidates]

        full_selected = deduplicate_passages(select_relevant_evidence(full_scored, claim))
        pre_selected = deduplicate_passages(select_relevant_evidence(pre_scored, claim))
        assert pre_selected == full_selected

    def test_passage_ranker_uses_local_cache_first_and_hides_progress_bar(self) -> None:
        with patch("src.evidence_ranker.SentenceTransformer") as mock_st:
            mock_model = mock_st.return_value
            mock_model.encode.side_effect = [
                torch.tensor([1.0, 0.0]),
                torch.tensor([[0.9, 0.1]]),
            ]
            ranker = PassageRanker()
            scored = ranker.score("Claim", [{"passage": "Evidence passage."}])

        assert len(scored) == 1
        mock_st.assert_called_once_with(
            "sentence-transformers/all-MiniLM-L6-v2", local_files_only=True
        )
        assert mock_model.encode.call_args_list[0].kwargs["show_progress_bar"] is False
        assert mock_model.encode.call_args_list[1].kwargs["show_progress_bar"] is False
