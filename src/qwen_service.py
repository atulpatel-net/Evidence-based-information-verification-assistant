"""Modular QwenService interface, mock implementation, and HTTP client stub.

Replaces notebook globals (`qwen_tokenizer`, `qwen_model`) with an explicit
service dependency. Qwen2.5-3B-Instruct remains hosted in Google Colab rather
than downloaded locally.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import requests

from src.config import get_settings


class QwenService(ABC):
    """Abstract interface for Qwen2.5-3B-Instruct chat generation."""

    @property
    @abstractmethod
    def is_mock(self) -> bool:
        """Return True if this service is a mock, False for real inference."""

    @abstractmethod
    def generate_chat(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 512,
    ) -> str:
        """Generate a response from chat-formatted messages."""


class MockQwenService(QwenService):
    """Deterministic mock QwenService for offline unit testing ONLY.

    This class does not run Qwen2.5-3B-Instruct inference and must not be
    treated as validation of real model quality.
    """

    def __init__(
        self,
        responder: Callable[[list[dict[str, str]], int], str] | None = None,
    ) -> None:
        self._responder = responder
        self.call_history: list[dict[str, Any]] = []

    @property
    def is_mock(self) -> bool:
        return True

    def generate_chat(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 512,
    ) -> str:
        self.call_history.append(
            {"messages": messages, "max_new_tokens": max_new_tokens}
        )
        if self._responder is not None:
            return self._responder(messages, max_new_tokens).strip()

        user_content = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        return user_content.strip()


class HttpQwenService(QwenService):
    """HTTP client for a Colab-hosted Qwen2.5-3B-Instruct API endpoint."""

    def __init__(
        self,
        api_url: str,
        api_key: str | None = None,
        timeout: int = 60,
        session: requests.Session | None = None,
    ) -> None:
        self.api_url = api_url.strip().rstrip("/")
        if not self.api_url:
            raise ValueError(
                "QWEN_API_URL is not configured. Set it in .env when connecting to Colab."
            )
        resolved_key = (
            api_key if api_key is not None else get_settings().qwen_api_key
        ).strip()
        self.api_key = resolved_key
        self.timeout = timeout
        self._session = session if session is not None else requests.Session()

    def close(self) -> None:
        """Close the underlying HTTP session."""
        self._session.close()

    @property
    def is_mock(self) -> bool:
        return False

    def generate_chat(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 512,
    ) -> str:
        if not self.api_key:
            raise ValueError(
                "QWEN_API_KEY is not configured. Set it in .env when connecting to Colab."
            )

        headers = {"Authorization": f"Bearer {self.api_key}"}

        try:
            response = self._session.post(
                f"{self.api_url}/generate",
                json={"messages": messages, "max_new_tokens": max_new_tokens},
                headers=headers,
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.Timeout as exc:
            raise RuntimeError(
                f"Qwen API request timed out after {self.timeout}s."
            ) from exc
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "error"
            raise RuntimeError(f"Qwen API returned HTTP {status}.") from exc
        except requests.RequestException as exc:
            raise RuntimeError(
                "Qwen API request failed due to a connection error."
            ) from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise RuntimeError(
                "Invalid response from Qwen API: response is not valid JSON."
            ) from exc

        if not isinstance(data, dict):
            raise RuntimeError(
                "Invalid response from Qwen API: expected a JSON object."
            )

        text = data.get("text")
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError(
                "Invalid response from Qwen API: 'text' must be a non-empty string."
            )
        return text.strip()
