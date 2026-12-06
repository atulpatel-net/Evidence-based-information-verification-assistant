"""Integration tests for Stage 8: `src.pipeline.verify_input`.

Note: All tests in this file inject mock services (`MockQwenService`, mocked
Tavily client, mocked `PassageRanker` embedder, and mocked `DebertaVerifier`)
to verify end-to-end orchestration, empty-evidence handling, fallback behavior,
and per-claim error isolation offline. They do NOT test live Tavily, live
Colab Qwen, or live MiniLM downloads.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from src.evidence_ranker import PassageRanker
from src.pipeline import PIPELINE_STAGES, _resolve_deberta_verifier, verify_input
from src.qwen_service import MockQwenService
from src.verifier import DebertaVerifier, HttpDebertaVerifier


class _FakeEncodedInputs(dict):
    def to(self, _device: str) -> "_FakeEncodedInputs":
        return self


def _build_mock_deberta(logits: list[list[float]]) -> DebertaVerifier:
    mock_tok = MagicMock(
        return_value=_FakeEncodedInputs({"input_ids": torch.tensor([[1, 2, 3]])})
    )
    mock_mod = MagicMock(return_value=SimpleNamespace(logits=torch.tensor(logits)))
    return DebertaVerifier(model=mock_mod, tokenizer=mock_tok, device="cpu")


def _build_mock_ranker() -> PassageRanker:
    mock_embedder = MagicMock()
    mock_embedder.encode.side_effect = [
        torch.tensor([1.0, 0.0]),
        torch.tensor([[0.95, 0.1], [0.92, 0.15]]),
    ]
    return PassageRanker(model=mock_embedder)


class TestPipelineIntegration:
    def test_full_pipeline_supported_with_qwen_explanation(self) -> None:
        claim = "Samajwadi Party initially offered Congress 26 seats."

        def qwen_responder(messages, _max_tokens):
            sys_msg = messages[0]["content"]
            if "Extract independently checkable factual claims" in sys_msg:
                return claim
            return json.dumps(
                {
                    "summary": "The claim received a SUPPORTED verdict with LIMITED evidence strength.",
                    "supporting_evidence": (
                        "Both pib.gov.in and news2.com report that Samajwadi Party "
                        "initially offered Congress 26 seats."
                    ),
                    "contradicting_evidence": (
                        "No contradicting evidence was found in the retrieved material."
                    ),
                    "reasoning": (
                        "The passages match the Samajwadi Party, Congress, and 26-seat details."
                    ),
                    "limitations": (
                        "Evidence strength is LIMITED because one source is Unverified "
                        "and distinct domains do not prove independent reporting."
                    ),
                    "conclusion": (
                        "The verdict is SUPPORTED with LIMITED evidence strength."
                    ),
                }
            )

        mock_qwen = MockQwenService(responder=qwen_responder)
        mock_tavily = MagicMock()
        mock_tavily.search.return_value = {
            "results": [
                {
                    "title": "UP Talks Update",
                    "url": "https://www.pib.gov.in/up-talks",
                    "content": (
                        "Samajwadi Party initially offered Congress 26 seats during "
                        "the Uttar Pradesh alliance talks."
                    ),
                    "score": 0.91,
                },
                {
                    "title": "Alliance Report",
                    "url": "https://news2.com/alliance",
                    "content": (
                        "Party sources confirmed Samajwadi Party offered Congress 26 seats "
                        "in the initial seat-sharing proposal."
                    ),
                    "score": 0.87,
                },
            ]
        }

        result = verify_input(
            "text",
            "Samajwadi Party initially offered Congress 26 seats.",
            qwen_service=mock_qwen,
            tavily_client=mock_tavily,
            passage_ranker=_build_mock_ranker(),
            deberta_verifier=_build_mock_deberta([[0.05, 4.5, 0.05]]),
        )

        assert result["status"] == "completed"
        assert result["language"] == "en"
        assert result["claims"] == [claim]
        assert len(result["claim_results"]) == 1

        cr = result["claim_results"][0]
        assert cr["status"] == "verified"
        assert cr["verdict"] == "SUPPORTED"
        assert cr["evidence_strength"] == "LIMITED"
        assert cr["report"]["explanation_metadata"]["generation_method"] == "Qwen"
        assert cr["report"]["explanation_metadata"]["validation_status"] == "Passed"
        assert len(cr["report"]["sources"]) == 2

    def test_hinglish_pipeline_falls_back_when_qwen_explanation_invalid(self) -> None:
        def qwen_responder(messages, _max_tokens):
            sys_msg = messages[0]["content"]
            if "multilingual translation assistant" in sys_msg:
                return "The RBI kept the repo rate unchanged at 6.5 percent."
            if "Extract independently checkable factual claims" in sys_msg:
                return "The RBI kept the repo rate unchanged at 6.5 percent."
            # Invalid non-JSON explanation triggers Python Fallback
            return "Invalid explanation format"

        mock_qwen = MockQwenService(responder=qwen_responder)
        mock_tavily = MagicMock()
        mock_tavily.search.return_value = {"results": []}

        result = verify_input(
            "text",
            "RBI ne repo rate 6.5 percent par barkarar rakha hai.",
            qwen_service=mock_qwen,
            tavily_client=mock_tavily,
            passage_ranker=PassageRanker(model=MagicMock()),
            deberta_verifier=_build_mock_deberta([[0.1, 0.1, 4.0]]),
        )

        assert result["status"] == "completed"
        assert result["language"] == "hinglish"
        assert (
            result["normalized_text"]
            == "The RBI kept the repo rate unchanged at 6.5 percent."
        )
        cr = result["claim_results"][0]
        assert cr["verdict"] == "INSUFFICIENT EVIDENCE"
        assert cr["evidence_strength"] == "NO EVIDENCE"
        assert (
            cr["report"]["explanation_metadata"]["generation_method"]
            == "Python Fallback"
        )
        assert "No contradicting evidence was found" in (
            cr["report"]["explanation"]["contradicting_evidence"]
        )

    def test_empty_claims_returns_no_claims_extracted(self) -> None:
        mock_qwen = MockQwenService(responder=lambda _m, _t: "   \n  ")
        mock_tavily = MagicMock()

        result = verify_input(
            "text",
            "Hello, hope you are having a great day!",
            qwen_service=mock_qwen,
            tavily_client=mock_tavily,
            passage_ranker=PassageRanker(model=MagicMock()),
            deberta_verifier=_build_mock_deberta([[0.0, 0.0, 1.0]]),
        )

        assert result["status"] == "no_claims_extracted"
        assert result["claims"] == []
        assert result["claim_results"] == []
        mock_tavily.search.assert_not_called()

    def test_service_failure_does_not_become_factual_verdict(self) -> None:
        def qwen_responder(messages, _max_tokens):
            sys_msg = messages[0]["content"]
            if "Extract independently checkable factual claims" in sys_msg:
                return "Claim A.\nClaim B."
            return "Invalid"

        mock_qwen = MockQwenService(responder=qwen_responder)
        mock_tavily = MagicMock()
        mock_tavily.search.side_effect = [
            RuntimeError("Tavily API timeout"),
            {"results": []},
        ]

        result = verify_input(
            "text",
            "Claim A. Claim B.",
            qwen_service=mock_qwen,
            tavily_client=mock_tavily,
            passage_ranker=PassageRanker(model=MagicMock()),
            deberta_verifier=_build_mock_deberta([[0.0, 0.0, 1.0]]),
        )

        assert result["status"] == "partial_failure"
        assert len(result["claim_results"]) == 2
        assert result["claim_results"][0]["status"] == "error"
        assert result["claim_results"][0]["verdict"] is None
        assert "Tavily API timeout" in result["claim_results"][0]["error"]
        assert result["claim_results"][1]["status"] == "verified"
        assert result["claim_results"][1]["verdict"] == "INSUFFICIENT EVIDENCE"

    def test_progress_callback_emits_ordered_events_for_all_stages(self) -> None:
        events: list[dict] = []
        mock_qwen = MockQwenService(
            responder=lambda msgs, _t: (
                "The RBI kept the repo rate unchanged at 6.5 percent."
                if "Extract independently checkable factual claims" in msgs[0]["content"]
                else "Invalid JSON"
            )
        )
        mock_tavily = MagicMock()
        mock_tavily.search.return_value = {"results": []}

        result = verify_input(
            "text",
            "The RBI kept the repo rate unchanged at 6.5 percent.",
            qwen_service=mock_qwen,
            tavily_client=mock_tavily,
            passage_ranker=PassageRanker(model=MagicMock()),
            deberta_verifier=_build_mock_deberta([[0.1, 0.1, 4.0]]),
            progress_callback=events.append,
        )

        assert result["status"] == "completed"
        expected_ids = [stage_id for stage_id, _ in PIPELINE_STAGES]
        in_progress_ids = [e["stage_id"] for e in events if e["status"] == "in_progress"]
        completed_ids = [e["stage_id"] for e in events if e["status"] == "completed"]
        assert in_progress_ids == expected_ids
        assert completed_ids == expected_ids
        assert all(
            e["claim_index"] == 1 and e["total_claims"] == 1
            for e in events
            if e["stage_index"] >= 4
        )

    def test_progress_callback_emits_skipped_when_no_claims_extracted(self) -> None:
        events: list[dict] = []
        mock_qwen = MockQwenService(responder=lambda _m, _t: "   ")

        result = verify_input(
            "text",
            "Hello there!",
            qwen_service=mock_qwen,
            tavily_client=MagicMock(),
            passage_ranker=PassageRanker(model=MagicMock()),
            deberta_verifier=_build_mock_deberta([[0.0, 0.0, 1.0]]),
            progress_callback=events.append,
        )

        assert result["status"] == "no_claims_extracted"
        skipped_ids = [e["stage_id"] for e in events if e["status"] == "skipped"]
        assert skipped_ids == [stage_id for stage_id, _ in PIPELINE_STAGES[3:]]

    def test_progress_callback_emits_failed_and_continues_multi_claim(self) -> None:
        events: list[dict] = []
        mock_qwen = MockQwenService(
            responder=lambda msgs, _t: (
                "Claim one.\nClaim two."
                if "Extract independently checkable factual claims" in msgs[0]["content"]
                else "Invalid JSON"
            )
        )
        mock_tavily = MagicMock()
        mock_tavily.search.side_effect = [
            RuntimeError("Tavily network error"),
            {"results": []},
        ]

        result = verify_input(
            "text",
            "Claim one. Claim two.",
            qwen_service=mock_qwen,
            tavily_client=mock_tavily,
            passage_ranker=PassageRanker(model=MagicMock()),
            deberta_verifier=_build_mock_deberta([[0.0, 0.0, 1.0]]),
            progress_callback=events.append,
        )

        assert result["status"] == "partial_failure"
        failed_events = [e for e in events if e["status"] == "failed"]
        assert len(failed_events) == 1
        assert failed_events[0]["stage_id"] == "evidence_retrieval"
        assert failed_events[0]["claim_index"] == 1
        assert failed_events[0]["total_claims"] == 2
        assert any(
            e["stage_id"] == "report_generation"
            and e["status"] == "completed"
            and e["claim_index"] == 2
            for e in events
        )

    def test_deduplicates_passages_before_max_passages_limit(self) -> None:
        claim = "The Reserve Bank of India is the central bank of India."
        mock_qwen = MockQwenService(
            responder=lambda msgs, _t: (
                claim
                if "Extract independently checkable factual claims" in msgs[0]["content"]
                else "Invalid JSON"
            )
        )
        mock_tavily = MagicMock()
        mock_tavily.search.return_value = {
            "results": [
                {
                    "title": "RBI Official",
                    "url": "https://www.rbi.org.in/about",
                    "content": (
                        "The Reserve Bank of India is the central bank of India and manages monetary policy."
                    ),
                    "score": 0.95,
                },
                {
                    "title": "Duplicate Blog",
                    "url": "https://blog.example.com/rbi",
                    "content": (
                        "The Reserve Bank of India is the central bank of India and manages monetary policy!\n\n"
                        "It was established in 1935 as the central bank of India."
                    ),
                    "score": 0.70,
                },
            ]
        }

        mock_embedder = MagicMock()
        mock_embedder.encode.side_effect = [
            torch.tensor([1.0, 0.0]),
            torch.tensor([[0.95, 0.1], [0.90, 0.15], [0.80, 0.2]]),
        ]

        result = verify_input(
            "text",
            claim,
            qwen_service=mock_qwen,
            tavily_client=mock_tavily,
            passage_ranker=PassageRanker(model=mock_embedder),
            deberta_verifier=_build_mock_deberta([[0.05, 4.5, 0.05]]),
            max_passages=2,
        )

        cr = result["claim_results"][0]
        passages = cr["report"]["sources"]
        assert len(passages) == 2
        assert passages[0]["publisher"] == "rbi.org.in"
        assert passages[1]["publisher"] == "blog.example.com"

    def test_resolve_deberta_verifier_selects_http_or_local_fallback(
        self, monkeypatch
    ) -> None:
        monkeypatch.setenv("DEBERTA_API_URL", "https://remote-deberta.example.com")
        monkeypatch.setenv("DEBERTA_API_KEY", "remote-deberta-key")
        resolved_remote = _resolve_deberta_verifier(None)
        assert isinstance(resolved_remote, HttpDebertaVerifier)
        assert resolved_remote.api_url == "https://remote-deberta.example.com"
        assert resolved_remote.api_key == "remote-deberta-key"

        monkeypatch.setenv("DEBERTA_API_URL", "")
        resolved_local = _resolve_deberta_verifier(None)
        assert isinstance(resolved_local, DebertaVerifier)

        injected = HttpDebertaVerifier(
            api_url="https://custom.example.com",
            api_key="custom-key",
        )
        assert _resolve_deberta_verifier(injected) is injected

    def test_verify_input_accepts_injected_http_deberta_verifier(self) -> None:
        claim = "The Reserve Bank of India is the central bank of India."
        mock_qwen = MockQwenService(
            responder=lambda msgs, _t: (
                claim
                if "Extract independently checkable factual claims" in msgs[0]["content"]
                else "Invalid JSON"
            )
        )
        mock_tavily = MagicMock()
        mock_tavily.search.return_value = {
            "results": [
                {
                    "title": "RBI Official",
                    "url": "https://www.rbi.org.in/about",
                    "content": "The Reserve Bank of India is the central bank of India.",
                    "score": 0.95,
                },
                {
                    "title": "PIB Release",
                    "url": "https://www.pib.gov.in/rbi",
                    "content": "Official government records confirm that the Reserve Bank of India acts as the monetary authority and central bank of India.",
                    "score": 0.90,
                },
            ]
        }

        mock_embedder = MagicMock()
        mock_embedder.encode.side_effect = [
            torch.tensor([1.0, 0.0]),
            torch.tensor([[0.95, 0.1], [0.92, 0.12]]),
        ]

        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {
            "prediction": "SUPPORTED",
            "probabilities": {"REFUTED": 0.001, "SUPPORTED": 0.998, "NEI": 0.001},
        }

        mock_session = MagicMock()
        mock_session.post.return_value = mock_resp

        http_verifier = HttpDebertaVerifier(
            api_url="https://remote-deberta.example.com",
            api_key="test-key",
            session=mock_session,
        )
        mock_resp.json.return_value = {
            "results": [
                {
                    "prediction": "SUPPORTED",
                    "probabilities": {"REFUTED": 0.001, "SUPPORTED": 0.998, "NEI": 0.001},
                },
                {
                    "prediction": "SUPPORTED",
                    "probabilities": {"REFUTED": 0.001, "SUPPORTED": 0.998, "NEI": 0.001},
                },
            ]
        }
        result = verify_input(
            "text",
            claim,
            qwen_service=mock_qwen,
            tavily_client=mock_tavily,
            passage_ranker=PassageRanker(model=mock_embedder),
            deberta_verifier=http_verifier,
        )

        assert result["status"] == "completed"
        assert result["claim_results"][0]["verdict"] == "SUPPORTED"
        assert result["claim_results"][0]["evidence_strength"] == "MODERATE"
        assert mock_session.post.call_count == 1
        assert mock_session.post.call_args.args[0].endswith("/verify_batch")

    def test_pipeline_prefilters_boilerplate_and_off_subject_before_minilm(self) -> None:
        claim = "Narendra Modi is the President of India."
        mock_qwen = MockQwenService(
            responder=lambda msgs, _t: (
                claim
                if "Extract independently checkable factual claims" in msgs[0]["content"]
                else "Invalid JSON"
            )
        )
        mock_tavily = MagicMock()
        mock_tavily.search.return_value = {
            "results": [
                {
                    "title": "Official Profile",
                    "url": "https://www.pib.gov.in/pm",
                    "content": (
                        "Narendra Modi is the Prime Minister of India.\n\n"
                        "Droupadi Murmu is the President of India.\n\n"
                        "Official Resources: Find contact information for the President of India."
                    ),
                    "score": 0.95,
                }
            ]
        }

        mock_embedder = MagicMock()
        # Only 1 of the 3 passages survives pre-filtering
        mock_embedder.encode.side_effect = [
            torch.tensor([1.0, 0.0]),
            torch.tensor([[0.92, 0.1]]),
        ]

        result = verify_input(
            "text",
            claim,
            qwen_service=mock_qwen,
            tavily_client=mock_tavily,
            passage_ranker=PassageRanker(model=mock_embedder),
            deberta_verifier=_build_mock_deberta([[4.5, 0.05, 0.05]]),
        )

        # Second encode call should receive only the 1 valid passage, not all 3
        encoded_passages = mock_embedder.encode.call_args_list[1].args[0]
        assert encoded_passages == ["Narendra Modi is the Prime Minister of India."]
        assert len(result["claim_results"][0]["report"]["sources"]) == 1

    def test_pipeline_batches_per_claim_and_preserves_order_and_local_compat(
        self,
    ) -> None:
        mock_qwen = MockQwenService(
            responder=lambda msgs, _t: (
                "Alpha policy started in 2025.\nBeta policy started in 2026."
                if "Extract independently checkable factual claims" in msgs[0]["content"]
                else "Invalid JSON"
            )
        )
        mock_tavily = MagicMock()
        mock_tavily.search.side_effect = [
            {
                "results": [
                    {
                        "title": "Alpha RBI",
                        "url": "https://www.rbi.org.in/alpha",
                        "content": "Alpha policy started in 2025 according to RBI.",
                        "score": 0.95,
                    },
                    {
                        "title": "Alpha PIB",
                        "url": "https://www.pib.gov.in/alpha",
                        "content": "PIB confirms Alpha policy started in 2025.",
                        "score": 0.90,
                    },
                ]
            },
            {
                "results": [
                    {
                        "title": "Beta PIB",
                        "url": "https://www.pib.gov.in/beta",
                        "content": "Official release states Beta policy started in 2026.",
                        "score": 0.92,
                    }
                ]
            },
        ]

        mock_embedder = MagicMock()
        mock_embedder.encode.side_effect = [
            torch.tensor([1.0, 0.0]),
            torch.tensor([[0.95, 0.1], [0.90, 0.1]]),
            torch.tensor([1.0, 0.0]),
            torch.tensor([[0.93, 0.1]]),
        ]

        mock_resp_1 = MagicMock()
        mock_resp_1.raise_for_status.return_value = None
        mock_resp_1.json.return_value = {
            "results": [
                {
                    "prediction": "SUPPORTED",
                    "probabilities": {"REFUTED": 0.01, "SUPPORTED": 0.98, "NEI": 0.01},
                },
                {
                    "prediction": "SUPPORTED",
                    "probabilities": {"REFUTED": 0.02, "SUPPORTED": 0.96, "NEI": 0.02},
                },
            ]
        }
        mock_resp_2 = MagicMock()
        mock_resp_2.raise_for_status.return_value = None
        mock_resp_2.json.return_value = {
            "results": [
                {
                    "prediction": "REFUTED",
                    "probabilities": {"REFUTED": 0.94, "SUPPORTED": 0.04, "NEI": 0.02},
                }
            ]
        }
        mock_session = MagicMock()
        mock_session.post.side_effect = [mock_resp_1, mock_resp_2]

        http_verifier = HttpDebertaVerifier(
            api_url="https://remote-deberta.example.com",
            api_key="test-key",
            session=mock_session,
        )

        res = verify_input(
            "text",
            "Alpha policy started in 2025. Beta policy started in 2026.",
            qwen_service=mock_qwen,
            tavily_client=mock_tavily,
            passage_ranker=PassageRanker(model=mock_embedder),
            deberta_verifier=http_verifier,
        )

        # Two claims -> two separate /verify_batch calls (never mixed)
        assert mock_session.post.call_count == 2
        assert len(mock_session.post.call_args_list[0].kwargs["json"]["items"]) == 2
        assert len(mock_session.post.call_args_list[1].kwargs["json"]["items"]) == 1
        assert res["claim_results"][0]["verdict"] == "SUPPORTED"
        assert res["claim_results"][1]["verdict"] == "INSUFFICIENT EVIDENCE"
        assert res["claim_results"][1]["verification_results"][0]["prediction"] == "REFUTED"
