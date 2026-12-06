"""Unit tests for Stage 3: QwenService, language_processor, and claim_extractor.

Note: Qwen-dependent tests here use `MockQwenService` (`is_mock=True`) to
verify interface contracts, prompt preservation, and parsing logic. They do
NOT constitute real Qwen2.5-3B-Instruct model validation.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import requests

from src.claim_extractor import (
    CLAIM_EXTRACTION_SYSTEM_PROMPT,
    extract_claims,
    extract_claims_list,
    parse_claims,
)
from src.language_processor import (
    TRANSLATION_SYSTEM_PROMPT,
    detect_language,
    normalize_language,
    translate_hinglish_to_english,
)
from src.qwen_service import HttpQwenService, MockQwenService


class TestDetectLanguage:
    def test_empty_and_whitespace_return_unknown(self) -> None:
        assert detect_language("") == "unknown"
        assert detect_language("   \n\t ") == "unknown"

    def test_punctuation_only_returns_unknown(self) -> None:
        assert detect_language("12345 !!! ???") == "unknown"

    def test_english_text_detected_as_en(self) -> None:
        assert (
            detect_language(
                "The Reserve Bank of India kept the repo rate unchanged at 6.5 percent."
            )
            == "en"
        )

    def test_devanagari_only_detected_as_hi(self) -> None:
        assert detect_language("सरकार ने नई योजना की घोषणा की है।") == "hi"

    def test_mixed_devanagari_and_latin_detected_as_hinglish(self) -> None:
        assert detect_language("RBI ने repo rate 6.5% रखा है।") == "hinglish"

    def test_romanized_hindi_detected_as_hinglish(self) -> None:
        assert detect_language("Sarkar ne naya kanoon pass kiya hai.") == "hinglish"


class TestNormalizeLanguage:
    def test_english_unchanged_without_calling_qwen(self) -> None:
        mock_qwen = MockQwenService()
        assert mock_qwen.is_mock is True

        text = "The committee submitted its report on 12 May 2025."
        result = normalize_language(text, qwen_service=mock_qwen)

        assert result == {
            "original_text": text,
            "normalized_text": text,
            "language": "en",
        }
        assert len(mock_qwen.call_history) == 0

    def test_hinglish_uses_translation_prompt_and_mock_output(self) -> None:
        mock_qwen = MockQwenService(
            responder=lambda msgs, tokens: (
                "The government announced a new scheme on 15 August 2024."
            )
        )
        assert mock_qwen.is_mock is True

        raw = "Sarkar ne 15 August 2024 ko nayi yojana announce ki hai."
        result = normalize_language(raw, qwen_service=mock_qwen)

        assert result["original_text"] == raw
        assert result["language"] == "hinglish"
        assert (
            result["normalized_text"]
            == "The government announced a new scheme on 15 August 2024."
        )
        assert len(mock_qwen.call_history) == 1
        call = mock_qwen.call_history[0]
        assert call["max_new_tokens"] == 150
        assert call["messages"][0]["content"] == TRANSLATION_SYSTEM_PROMPT
        assert call["messages"][1]["content"] == raw

    def test_hindi_requires_qwen_service(self) -> None:
        with pytest.raises(ValueError, match="qwen_service is required"):
            normalize_language("सरकार ने नई घोषणा की।", qwen_service=None)

    def test_unknown_language_returned_unchanged(self) -> None:
        result = normalize_language("   ")
        assert result == {
            "original_text": "   ",
            "normalized_text": "   ",
            "language": "unknown",
        }

    def test_translate_hinglish_to_english_strips_output(self) -> None:
        mock_qwen = MockQwenService(responder=lambda _m, _t: "  Clean English text. \n")
        assert translate_hinglish_to_english("Kuch text hai", mock_qwen) == "Clean English text."


class TestClaimExtraction:
    def test_extract_claims_preserves_prompt_and_max_tokens(self) -> None:
        mock_qwen = MockQwenService(
            responder=lambda _m, _t: (
                "Samajwadi Party initially offered Congress 26 seats.\n"
                "Congress did not accept the 26-seat offer."
            )
        )
        assert mock_qwen.is_mock is True

        text = "Samajwadi Party initially offered Congress 26 seats, which Congress rejected."
        raw_claims = extract_claims(text, mock_qwen)

        assert len(mock_qwen.call_history) == 1
        call = mock_qwen.call_history[0]
        assert call["max_new_tokens"] == 700
        assert call["messages"][0]["content"] == CLAIM_EXTRACTION_SYSTEM_PROMPT
        assert call["messages"][1]["content"] == text
        assert "26 seats" in raw_claims

    def test_parse_claims_splits_and_drops_blank_lines(self) -> None:
        claims = parse_claims("  Claim one. \n\n  Claim two.  \n   \n")
        assert claims == ["Claim one.", "Claim two."]

    def test_extract_claims_list_handles_empty_output(self) -> None:
        mock_qwen = MockQwenService(responder=lambda _m, _t: "   \n  ")
        assert extract_claims_list("No factual claims here.", mock_qwen) == []


class TestHttpQwenServiceConfig:
    def test_rejects_empty_api_url(self) -> None:
        with pytest.raises(ValueError, match="QWEN_API_URL is not configured"):
            HttpQwenService("")

    def test_sends_bearer_token_and_parses_text(self) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"text": "  Connected cleanly.  "}
        mock_resp.raise_for_status.return_value = None
        mock_session = MagicMock(spec=requests.Session)
        mock_session.post.return_value = mock_resp

        svc = HttpQwenService(
            "https://example.trycloudflare.com/",
            api_key="secret-test-key",
            timeout=30,
            session=mock_session,
        )
        out = svc.generate_chat(
            [{"role": "user", "content": "Hello"}],
            max_new_tokens=64,
        )

        assert out == "Connected cleanly."
        mock_session.post.assert_called_once_with(
            "https://example.trycloudflare.com/generate",
            json={"messages": [{"role": "user", "content": "Hello"}], "max_new_tokens": 64},
            headers={"Authorization": "Bearer secret-test-key"},
            timeout=30,
        )

    def test_reuses_session_across_multiple_requests(self) -> None:
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.side_effect = [{"text": "First"}, {"text": "Second"}]

        with patch("src.qwen_service.requests.Session") as mock_session_cls:
            mock_session = mock_session_cls.return_value
            mock_session.post.return_value = mock_resp
            svc = HttpQwenService(
                "https://example.trycloudflare.com",
                api_key="test-key",
            )
            assert svc.generate_chat([{"role": "user", "content": "1"}]) == "First"
            assert svc.generate_chat([{"role": "user", "content": "2"}]) == "Second"
            mock_session_cls.assert_called_once()
            assert mock_session.post.call_count == 2
            svc.close()
            mock_session.close.assert_called_once()

    def test_handles_timeout_and_http_errors_without_exposing_key(self) -> None:
        mock_session = MagicMock(spec=requests.Session)
        svc = HttpQwenService(
            "https://example.trycloudflare.com",
            api_key="super-secret-do-not-leak",
            timeout=10,
            session=mock_session,
        )
        mock_session.post.side_effect = requests.Timeout("timed out")
        with pytest.raises(RuntimeError, match="timed out after 10s") as exc_info:
            svc.generate_chat([{"role": "user", "content": "Hi"}])
        assert "super-secret-do-not-leak" not in str(exc_info.value)

        bad_resp = MagicMock()
        bad_resp.status_code = 401
        mock_session.post.side_effect = requests.HTTPError(response=bad_resp)
        with pytest.raises(RuntimeError, match="HTTP 401") as exc_info2:
            svc.generate_chat([{"role": "user", "content": "Hi"}])
        assert "super-secret-do-not-leak" not in str(exc_info2.value)

    def test_requires_non_empty_api_key_before_request(self) -> None:
        mock_session = MagicMock(spec=requests.Session)
        svc = HttpQwenService(
            "https://example.trycloudflare.com",
            api_key="   ",
            session=mock_session,
        )
        with pytest.raises(ValueError, match="QWEN_API_KEY is not configured"):
            svc.generate_chat([{"role": "user", "content": "Hi"}])
        mock_session.post.assert_not_called()

    def test_rejects_invalid_json_response(self) -> None:
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.side_effect = ValueError("Expecting value")
        mock_session = MagicMock(spec=requests.Session)
        mock_session.post.return_value = mock_resp

        svc = HttpQwenService(
            "https://example.trycloudflare.com",
            api_key="test-key",
            session=mock_session,
        )
        with pytest.raises(RuntimeError, match="not valid JSON"):
            svc.generate_chat([{"role": "user", "content": "Hi"}])

    @pytest.mark.parametrize(
        "payload,expected_match",
        [
            (["not", "a", "dict"], "expected a JSON object"),
            ({"wrong_key": "hello"}, "non-empty string"),
            ({"text": 123}, "non-empty string"),
            ({"text": "   "}, "non-empty string"),
        ],
    )
    def test_rejects_malformed_json_payloads(
        self, payload: object, expected_match: str
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = payload
        mock_session = MagicMock(spec=requests.Session)
        mock_session.post.return_value = mock_resp

        svc = HttpQwenService(
            "https://example.trycloudflare.com",
            api_key="test-key",
            session=mock_session,
        )
        with pytest.raises(RuntimeError, match=expected_match):
            svc.generate_chat([{"role": "user", "content": "Hi"}])
