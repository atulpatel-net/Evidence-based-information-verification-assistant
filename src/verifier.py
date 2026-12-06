"""Local three-class DeBERTa NLI verifier.

Migrated from `Information_Verification_Input_Pipeline (1).ipynb` (cells 186, 189).
Preserves:
- Checkpoint: `models/three_class_verifier_final`
- Label mapping: `0 = REFUTED`, `1 = SUPPORTED`, `2 = NEI`
- Pair order: evidence first, claim second (`truncation="only_first"`, `max_length=384`)
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import requests
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import get_settings

logger = logging.getLogger(__name__)

LABELS: dict[int, str] = {
    0: "REFUTED",
    1: "SUPPORTED",
    2: "NEI",
}
_VALID_LABELS: set[str] = set(LABELS.values())


class DebertaVerifier:
    """Lazy-loading CPU/device wrapper for the trained three-class DeBERTa verifier."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        max_length: int | None = None,
        device: str = "cpu",
        model: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        settings = get_settings()
        self.model_path: Path = (
            Path(model_path) if model_path is not None else settings.deberta_model_path
        )
        self.max_length: int = (
            max_length if max_length is not None else settings.deberta_max_length
        )
        self.device: str = device
        self._model = model
        self._tokenizer = tokenizer

    @property
    def is_loaded(self) -> bool:
        """Return True when both model and tokenizer are loaded in memory."""
        return self._model is not None and self._tokenizer is not None

    def load(self) -> None:
        """Load tokenizer and model from local checkpoint if not already loaded."""
        if self.is_loaded:
            return

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"DeBERTa checkpoint directory not found: {self.model_path}"
            )

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_path),
                local_files_only=True,
            )
        except AttributeError:
            # Checkpoints saved with transformers 5.x store `extra_special_tokens`
            # as a list, whereas transformers 4.x expects a dict.
            tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_path),
                local_files_only=True,
                extra_special_tokens={},
            )
        model = AutoModelForSequenceClassification.from_pretrained(
            str(self.model_path),
            local_files_only=True,
        )

        # Validate preserved 3-class label mapping if present in config
        id2label = getattr(model.config, "id2label", None) or {}
        for idx, expected_label in LABELS.items():
            configured = id2label.get(idx) if idx in id2label else id2label.get(str(idx))
            if configured is not None and configured != expected_label:
                raise ValueError(
                    f"Unexpected label mapping for id {idx}: "
                    f"expected {expected_label!r}, got {configured!r}"
                )

        model.to(self.device)
        model.eval()
        self._tokenizer = tokenizer
        self._model = model

    def verify(self, claim: str, evidence: str) -> tuple[str, dict[str, float]]:
        """Verify `claim` against `evidence` (evidence first, claim second)."""
        if not isinstance(claim, str) or not isinstance(evidence, str):
            raise TypeError("Both claim and evidence must be strings.")
        if not claim.strip():
            raise ValueError("Claim must not be empty.")
        if not evidence.strip():
            raise ValueError("Evidence must not be empty.")

        self.load()

        inputs = self._tokenizer(
            evidence,
            claim,
            truncation="only_first",
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self._model(**inputs)

        probabilities = torch.softmax(outputs.logits, dim=-1)[0]
        predicted_id = int(torch.argmax(probabilities).item())

        return (
            LABELS[predicted_id],
            {LABELS[i]: round(probabilities[i].item(), 4) for i in range(3)},
        )


def verify_claim_evidence(
    claim: str,
    evidence: str,
    model: Any | None = None,
    tokenizer: Any | None = None,
    device: str = "cpu",
    verifier: DebertaVerifier | None = None,
) -> tuple[str, dict[str, float]]:
    """Verify a claim-evidence pair using an injected or lazy-loaded `DebertaVerifier`."""
    if verifier is not None:
        return verifier.verify(claim, evidence)

    instance = DebertaVerifier(device=device, model=model, tokenizer=tokenizer)
    return instance.verify(claim, evidence)


class HttpDebertaVerifier:
    """HTTP client for a Colab-hosted DeBERTa three-class NLI API endpoint."""

    def __init__(
        self,
        api_url: str | None = None,
        api_key: str | None = None,
        timeout: int = 60,
        session: requests.Session | None = None,
    ) -> None:
        resolved_url = (
            api_url
            if api_url is not None
            else (os.getenv("DEBERTA_API_URL", "").strip() or get_settings().qwen_api_url)
        )
        self.api_url = resolved_url.strip().rstrip("/")
        if not self.api_url:
            raise ValueError(
                "DEBERTA_API_URL is not configured. Set it in .env when connecting to Colab."
            )

        resolved_key = (
            api_key
            if api_key is not None
            else (os.getenv("DEBERTA_API_KEY", "").strip() or get_settings().qwen_api_key)
        )
        self.api_key = resolved_key.strip()
        self.timeout = timeout
        self._session = session if session is not None else requests.Session()

    def close(self) -> None:
        """Close the underlying HTTP session."""
        self._session.close()

    @staticmethod
    def _validate_pair(claim: str, evidence: str) -> None:
        if not isinstance(claim, str) or not isinstance(evidence, str):
            raise TypeError("Both claim and evidence must be strings.")
        if not claim.strip():
            raise ValueError("Claim must not be empty.")
        if not evidence.strip():
            raise ValueError("Evidence must not be empty.")

    @staticmethod
    def _parse_prediction_item(data: Any) -> tuple[str, dict[str, float]]:
        if not isinstance(data, dict):
            raise RuntimeError(
                "Invalid response from DeBERTa API: expected a JSON object."
            )

        prediction = data.get("prediction")
        if not isinstance(prediction, str) or prediction not in _VALID_LABELS:
            raise RuntimeError(
                "Invalid response from DeBERTa API: invalid or missing 'prediction'."
            )

        raw_probs = data.get("probabilities")
        if not isinstance(raw_probs, dict) or not _VALID_LABELS.issubset(raw_probs.keys()):
            raise RuntimeError(
                "Invalid response from DeBERTa API: invalid or missing 'probabilities'."
            )

        probabilities: dict[str, float] = {}
        for label in LABELS.values():
            val = raw_probs[label]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise RuntimeError(
                    f"Invalid response from DeBERTa API: probability for {label!r} must be numeric."
                )
            probabilities[label] = round(float(val), 4)

        return prediction, probabilities

    def _post_json(self, endpoint: str, payload: dict[str, Any]) -> Any:
        if not self.api_key:
            raise ValueError(
                "DEBERTA_API_KEY is not configured. Set it in .env when connecting to Colab."
            )

        headers = {"Authorization": f"Bearer {self.api_key}"}

        try:
            response = self._session.post(
                f"{self.api_url}{endpoint}",
                json=payload,
                headers=headers,
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.Timeout as exc:
            raise RuntimeError(
                f"DeBERTa API request timed out after {self.timeout}s."
            ) from exc
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "error"
            raise RuntimeError(f"DeBERTa API returned HTTP {status}.") from exc
        except requests.RequestException as exc:
            raise RuntimeError(
                "DeBERTa API request failed due to a connection error."
            ) from exc

        try:
            return response.json()
        except ValueError as exc:
            raise RuntimeError(
                "Invalid response from DeBERTa API: response is not valid JSON."
            ) from exc

    def verify(self, claim: str, evidence: str) -> tuple[str, dict[str, float]]:
        """Verify `claim` against `evidence` via the remote `/verify` endpoint."""
        self._validate_pair(claim, evidence)
        data = self._post_json("/verify", {"claim": claim, "evidence": evidence})
        return self._parse_prediction_item(data)

    def verify_batch(
        self,
        items: Sequence[tuple[str, str] | dict[str, Any]],
        batch_size: int = 8,
    ) -> list[tuple[str, dict[str, float]]]:
        """Verify multiple `(claim, evidence)` pairs via `/verify_batch` with `/verify` fallback."""
        if not items:
            return []

        normalized_items: list[dict[str, str]] = []
        for entry in items:
            if isinstance(entry, dict):
                claim = entry.get("claim")
                evidence = entry.get("evidence")
            elif isinstance(entry, (tuple, list)) and len(entry) == 2:
                claim, evidence = entry
            else:
                raise TypeError(
                    "Each batch item must be a (claim, evidence) pair or {'claim': ..., 'evidence': ...} dict."
                )
            self._validate_pair(claim, evidence)
            normalized_items.append({"claim": claim, "evidence": evidence})

        try:
            data = self._post_json(
                "/verify_batch",
                {"items": normalized_items, "batch_size": batch_size},
            )
            if not isinstance(data, dict):
                raise RuntimeError(
                    "Invalid response from DeBERTa API: expected a JSON object."
                )
            raw_results = data.get("results")
            if not isinstance(raw_results, list) or len(raw_results) != len(normalized_items):
                raise RuntimeError(
                    "Invalid response from DeBERTa API: 'results' must match input item count."
                )
            return [self._parse_prediction_item(item) for item in raw_results]
        except RuntimeError as exc:
            logger.warning(
                "DeBERTa batch endpoint failed (%s); falling back to single verify().",
                exc,
            )
            return [
                self.verify(item["claim"], item["evidence"])
                for item in normalized_items
            ]
