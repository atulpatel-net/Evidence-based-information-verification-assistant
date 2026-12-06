"""Unit and real-checkpoint smoke tests for Stage 5: `src.verifier`."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import requests
import torch

import src.verifier as verifier_module
from src.config import get_settings
from src.verifier import (
    LABELS,
    DebertaVerifier,
    HttpDebertaVerifier,
    verify_claim_evidence,
)


class _FakeEncodedInputs(dict):
    def to(self, _device: str) -> "_FakeEncodedInputs":
        return self


class TestDebertaVerifierUnit:
    def test_lazy_loading_does_not_load_on_init(self) -> None:
        verifier = DebertaVerifier()
        assert verifier.is_loaded is False
        assert verifier.device == "cpu"
        assert verifier.max_length == 384

    def test_preserves_label_mapping_constants(self) -> None:
        assert LABELS == {0: "REFUTED", 1: "SUPPORTED", 2: "NEI"}

    def test_preserves_evidence_first_claim_second_and_output_format(self) -> None:
        mock_tokenizer = MagicMock(
            return_value=_FakeEncodedInputs(
                {
                    "input_ids": torch.tensor([[1, 2, 3]]),
                    "attention_mask": torch.tensor([[1, 1, 1]]),
                }
            )
        )
        # Logits strongly favor index 1 (SUPPORTED)
        mock_model = MagicMock(
            return_value=SimpleNamespace(logits=torch.tensor([[0.1, 4.0, 0.2]]))
        )

        label, probs = verify_claim_evidence(
            claim="The treaty was signed in 2020.",
            evidence="Official records confirm the treaty was signed in 2020.",
            model=mock_model,
            tokenizer=mock_tokenizer,
            device="cpu",
        )

        mock_tokenizer.assert_called_once_with(
            "Official records confirm the treaty was signed in 2020.",
            "The treaty was signed in 2020.",
            truncation="only_first",
            max_length=384,
            return_tensors="pt",
        )
        assert label == "SUPPORTED"
        assert set(probs.keys()) == {"REFUTED", "SUPPORTED", "NEI"}
        assert probs["SUPPORTED"] > probs["REFUTED"]
        assert probs["SUPPORTED"] > probs["NEI"]
        assert abs(sum(probs.values()) - 1.0) < 0.01

    @pytest.mark.parametrize(
        ("logits", "expected_label"),
        [
            ([[5.0, 0.0, 0.0]], "REFUTED"),
            ([[0.0, 5.0, 0.0]], "SUPPORTED"),
            ([[0.0, 0.0, 5.0]], "NEI"),
        ],
    )
    def test_label_mapping_for_all_three_classes(
        self, logits: list[list[float]], expected_label: str
    ) -> None:
        mock_tokenizer = MagicMock(
            return_value=_FakeEncodedInputs({"input_ids": torch.tensor([[1, 2]])})
        )
        mock_model = MagicMock(
            return_value=SimpleNamespace(logits=torch.tensor(logits))
        )

        verifier = DebertaVerifier(model=mock_model, tokenizer=mock_tokenizer)
        label, _ = verifier.verify("Claim", "Evidence")
        assert label == expected_label

    def test_missing_checkpoint_raises_file_not_found(self, tmp_path: Path) -> None:
        verifier = DebertaVerifier(model_path=tmp_path / "nonexistent_checkpoint")
        with pytest.raises(FileNotFoundError, match="checkpoint directory not found"):
            verifier.verify("Some claim", "Some evidence")

    @pytest.mark.parametrize(
        ("claim", "evidence"),
        [
            (123, "Evidence"),
            ("Claim", None),
        ],
    )
    def test_non_string_inputs_raise_type_error(self, claim, evidence) -> None:
        verifier = DebertaVerifier(model=MagicMock(), tokenizer=MagicMock())
        with pytest.raises(TypeError, match="must be strings"):
            verifier.verify(claim, evidence)

    @pytest.mark.parametrize(
        ("claim", "evidence"),
        [
            ("", "Valid evidence"),
            ("   ", "Valid evidence"),
            ("Valid claim", ""),
            ("Valid claim", "   \n "),
        ],
    )
    def test_empty_claim_or_evidence_raises_value_error(
        self, claim: str, evidence: str
    ) -> None:
        verifier = DebertaVerifier(model=MagicMock(), tokenizer=MagicMock())
        with pytest.raises(ValueError, match="must not be empty"):
            verifier.verify(claim, evidence)


class TestDebertaCheckpointSmoke:
    def test_real_checkpoint_loads_and_runs_cpu_inference(self) -> None:
        model_path = get_settings().deberta_model_path
        if not model_path.exists():
            pytest.skip(f"Checkpoint not found at {model_path}")

        verifier = DebertaVerifier(model_path=model_path, device="cpu")
        assert verifier.is_loaded is False

        verifier.load()
        assert verifier.is_loaded is True

        # Supported example
        sup_label, sup_probs = verifier.verify(
            claim="The Eiffel Tower is located in Paris.",
            evidence="The Eiffel Tower is a wrought-iron lattice tower in Paris, France.",
        )
        assert sup_label == "SUPPORTED"
        assert set(sup_probs.keys()) == {"REFUTED", "SUPPORTED", "NEI"}

        # Refuted example
        ref_label, ref_probs = verifier.verify(
            claim="The Eiffel Tower is located in Berlin.",
            evidence="The Eiffel Tower is a wrought-iron lattice tower in Paris, France.",
        )
        assert ref_label == "REFUTED"

        # Unrelated NEI smoke check (assert valid 3-class structure; note known
        # notebook caveat that non-entailing pairs can still receive SUPPORTED)
        nei_label, nei_probs = verifier.verify(
            claim="The Eiffel Tower is located in Paris.",
            evidence="Bananas are a good source of potassium and dietary fiber.",
        )
        assert nei_label in {"REFUTED", "SUPPORTED", "NEI"}
        assert set(nei_probs.keys()) == {"REFUTED", "SUPPORTED", "NEI"}
        assert abs(sum(nei_probs.values()) - 1.0) < 0.01

        # Long evidence truncation test (>384 tokens)
        long_evidence = ("Background context about geography. " * 150) + (
            "The Eiffel Tower is located in Paris, France."
        )
        long_label, long_probs = verifier.verify(
            claim="The Eiffel Tower is located in Paris.",
            evidence=long_evidence,
        )
        assert long_label in {"REFUTED", "SUPPORTED", "NEI"}
        assert set(long_probs.keys()) == {"REFUTED", "SUPPORTED", "NEI"}


class TestHttpDebertaVerifierUnit:
    def test_rejects_empty_api_url(self) -> None:
        with pytest.raises(ValueError, match="DEBERTA_API_URL is not configured"):
            HttpDebertaVerifier(api_url="")

    def test_requires_non_empty_api_key_before_request(self) -> None:
        mock_session = MagicMock(spec=requests.Session)
        verifier = HttpDebertaVerifier(
            api_url="https://example.trycloudflare.com",
            api_key="   ",
            session=mock_session,
        )
        with pytest.raises(ValueError, match="DEBERTA_API_KEY is not configured"):
            verifier.verify("Claim", "Evidence")
        mock_session.post.assert_not_called()

    def test_validates_claim_and_evidence_inputs(self) -> None:
        verifier = HttpDebertaVerifier(
            api_url="https://example.trycloudflare.com",
            api_key="secret-key",
        )
        with pytest.raises(TypeError, match="must be strings"):
            verifier.verify(123, "Evidence")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="must not be empty"):
            verifier.verify("   ", "Evidence")
        with pytest.raises(ValueError, match="must not be empty"):
            verifier.verify("Claim", "")

    def test_sends_bearer_token_and_parses_response(self) -> None:
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {
            "prediction": "SUPPORTED",
            "probabilities": {"REFUTED": 0.0008, "SUPPORTED": 0.9992, "NEI": 0.0},
        }
        mock_session = MagicMock(spec=requests.Session)
        mock_session.post.return_value = mock_resp

        verifier = HttpDebertaVerifier(
            api_url="https://example.trycloudflare.com/",
            api_key="secret-test-key",
            timeout=30,
            session=mock_session,
        )
        label, probs = verifier.verify("Claim text", "Evidence text")

        assert label == "SUPPORTED"
        assert probs == {"REFUTED": 0.0008, "SUPPORTED": 0.9992, "NEI": 0.0}
        mock_session.post.assert_called_once_with(
            "https://example.trycloudflare.com/verify",
            json={"claim": "Claim text", "evidence": "Evidence text"},
            headers={"Authorization": "Bearer secret-test-key"},
            timeout=30,
        )

    def test_reuses_session_across_multiple_requests(self) -> None:
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {
            "prediction": "SUPPORTED",
            "probabilities": {"REFUTED": 0.01, "SUPPORTED": 0.98, "NEI": 0.01},
        }

        with patch("src.verifier.requests.Session") as mock_session_cls:
            mock_session = mock_session_cls.return_value
            mock_session.post.return_value = mock_resp
            verifier = HttpDebertaVerifier(
                api_url="https://example.trycloudflare.com",
                api_key="test-key",
            )
            verifier.verify("Claim 1", "Evidence 1")
            verifier.verify("Claim 2", "Evidence 2")
            mock_session_cls.assert_called_once()
            assert mock_session.post.call_count == 2
            verifier.close()
            mock_session.close.assert_called_once()

    def test_handles_timeout_http_and_connection_errors_without_exposing_key(self) -> None:
        mock_session = MagicMock(spec=requests.Session)
        verifier = HttpDebertaVerifier(
            api_url="https://example.trycloudflare.com",
            api_key="super-secret-do-not-leak",
            timeout=15,
            session=mock_session,
        )
        mock_session.post.side_effect = requests.Timeout("timed out")
        with pytest.raises(RuntimeError, match="timed out after 15s") as exc_info:
            verifier.verify("Claim", "Evidence")
        assert "super-secret-do-not-leak" not in str(exc_info.value)

        bad_resp = MagicMock()
        bad_resp.status_code = 502
        mock_session.post.side_effect = requests.HTTPError(response=bad_resp)
        with pytest.raises(RuntimeError, match="HTTP 502") as exc_info2:
            verifier.verify("Claim", "Evidence")
        assert "super-secret-do-not-leak" not in str(exc_info2.value)

        mock_session.post.side_effect = requests.ConnectionError("unreachable")
        with pytest.raises(RuntimeError, match="connection error") as exc_info3:
            verifier.verify("Claim", "Evidence")
        assert "super-secret-do-not-leak" not in str(exc_info3.value)

    def test_rejects_invalid_json_response(self) -> None:
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.side_effect = ValueError("Expecting value")
        mock_session = MagicMock(spec=requests.Session)
        mock_session.post.return_value = mock_resp

        verifier = HttpDebertaVerifier(
            api_url="https://example.trycloudflare.com",
            api_key="test-key",
            session=mock_session,
        )
        with pytest.raises(RuntimeError, match="not valid JSON"):
            verifier.verify("Claim", "Evidence")

    @pytest.mark.parametrize(
        ("payload", "expected_match"),
        [
            (["not", "a", "dict"], "expected a JSON object"),
            ({"probabilities": {"REFUTED": 0.1, "SUPPORTED": 0.8, "NEI": 0.1}}, "prediction"),
            ({"prediction": "UNKNOWN", "probabilities": {"REFUTED": 0.1, "SUPPORTED": 0.8, "NEI": 0.1}}, "prediction"),
            ({"prediction": "SUPPORTED", "probabilities": {"REFUTED": 0.1}}, "probabilities"),
            ({"prediction": "SUPPORTED", "probabilities": {"REFUTED": "bad", "SUPPORTED": 0.8, "NEI": 0.1}}, "numeric"),
        ],
    )
    def test_rejects_malformed_payloads(
        self, payload: object, expected_match: str
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = payload
        mock_session = MagicMock(spec=requests.Session)
        mock_session.post.return_value = mock_resp

        verifier = HttpDebertaVerifier(
            api_url="https://example.trycloudflare.com",
            api_key="test-key",
            session=mock_session,
        )
        with pytest.raises(RuntimeError, match=expected_match):
            verifier.verify("Claim", "Evidence")

    def test_verify_batch_sends_payload_and_preserves_order(self) -> None:
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {
            "results": [
                {
                    "prediction": "SUPPORTED",
                    "probabilities": {"REFUTED": 0.01, "SUPPORTED": 0.98, "NEI": 0.01},
                },
                {
                    "prediction": "REFUTED",
                    "probabilities": {"REFUTED": 0.95, "SUPPORTED": 0.03, "NEI": 0.02},
                },
            ]
        }
        mock_session = MagicMock(spec=requests.Session)
        mock_session.post.return_value = mock_resp

        verifier = HttpDebertaVerifier(
            api_url="https://example.trycloudflare.com/",
            api_key="batch-secret",
            timeout=30,
            session=mock_session,
        )
        results = verifier.verify_batch(
            [("Claim 1", "Evidence 1"), ("Claim 2", "Evidence 2")],
            batch_size=8,
        )

        assert results == [
            ("SUPPORTED", {"REFUTED": 0.01, "SUPPORTED": 0.98, "NEI": 0.01}),
            ("REFUTED", {"REFUTED": 0.95, "SUPPORTED": 0.03, "NEI": 0.02}),
        ]
        mock_session.post.assert_called_once_with(
            "https://example.trycloudflare.com/verify_batch",
            json={
                "items": [
                    {"claim": "Claim 1", "evidence": "Evidence 1"},
                    {"claim": "Claim 2", "evidence": "Evidence 2"},
                ],
                "batch_size": 8,
            },
            headers={"Authorization": "Bearer batch-secret"},
            timeout=30,
        )

    def test_verify_batch_empty_list_skips_http(self) -> None:
        mock_session = MagicMock(spec=requests.Session)
        verifier = HttpDebertaVerifier(
            api_url="https://example.trycloudflare.com",
            api_key="batch-secret",
            session=mock_session,
        )
        assert verifier.verify_batch([]) == []
        mock_session.post.assert_not_called()

    def test_verify_batch_falls_back_to_individual_verify_on_batch_failure(self) -> None:
        bad_batch_resp = MagicMock()
        bad_batch_resp.status_code = 404

        single_resp_1 = MagicMock()
        single_resp_1.raise_for_status.return_value = None
        single_resp_1.json.return_value = {
            "prediction": "SUPPORTED",
            "probabilities": {"REFUTED": 0.02, "SUPPORTED": 0.96, "NEI": 0.02},
        }
        single_resp_2 = MagicMock()
        single_resp_2.raise_for_status.return_value = None
        single_resp_2.json.return_value = {
            "prediction": "NEI",
            "probabilities": {"REFUTED": 0.1, "SUPPORTED": 0.1, "NEI": 0.8},
        }

        mock_session = MagicMock(spec=requests.Session)
        mock_session.post.side_effect = [
            requests.HTTPError(response=bad_batch_resp),
            single_resp_1,
            single_resp_2,
        ]

        verifier = HttpDebertaVerifier(
            api_url="https://example.trycloudflare.com",
            api_key="batch-secret",
            session=mock_session,
        )
        results = verifier.verify_batch(
            [("Claim A", "Evidence A"), ("Claim B", "Evidence B")]
        )

        assert results == [
            ("SUPPORTED", {"REFUTED": 0.02, "SUPPORTED": 0.96, "NEI": 0.02}),
            ("NEI", {"REFUTED": 0.1, "SUPPORTED": 0.1, "NEI": 0.8}),
        ]
        assert mock_session.post.call_args_list[0].args[0].endswith("/verify_batch")
        assert mock_session.post.call_args_list[1].args[0].endswith("/verify")
        assert mock_session.post.call_args_list[2].args[0].endswith("/verify")

    def test_verify_batch_falls_back_on_malformed_batch_response(self) -> None:
        malformed_batch_resp = MagicMock()
        malformed_batch_resp.raise_for_status.return_value = None
        malformed_batch_resp.json.return_value = {"results": [{"prediction": "SUPPORTED"}]}

        single_resp = MagicMock()
        single_resp.raise_for_status.return_value = None
        single_resp.json.return_value = {
            "prediction": "REFUTED",
            "probabilities": {"REFUTED": 0.9, "SUPPORTED": 0.05, "NEI": 0.05},
        }

        mock_session = MagicMock(spec=requests.Session)
        mock_session.post.side_effect = [malformed_batch_resp, single_resp]

        verifier = HttpDebertaVerifier(
            api_url="https://example.trycloudflare.com",
            api_key="batch-secret",
            session=mock_session,
        )
        results = verifier.verify_batch([("Claim X", "Evidence X")])
        assert results == [
            ("REFUTED", {"REFUTED": 0.9, "SUPPORTED": 0.05, "NEI": 0.05})
        ]
