"""Tavily web evidence retrieval client.

Migrated from `Information_Verification_Input_Pipeline (1).ipynb` (cell 141).
"""

from __future__ import annotations

from typing import Any

from tavily import TavilyClient

from src.config import get_settings


class TavilyEvidenceClient:
    """Wrapper around `TavilyClient` configured from `TAVILY_API_KEY`."""

    def __init__(
        self,
        api_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        if client is not None:
            self._client = client
            return

        resolved_key = (
            api_key if api_key is not None else get_settings().tavily_api_key
        ).strip()
        if not resolved_key:
            raise ValueError(
                "TAVILY_API_KEY is not configured. Set it in your environment or .env file."
            )
        self._client = TavilyClient(api_key=resolved_key)

    def retrieve(self, claim: str, max_results: int = 5) -> list[dict[str, Any]]:
        """Search Tavily for evidence matching `claim` and return normalized dicts."""
        response = self._client.search(query=claim, max_results=max_results)

        evidence: list[dict[str, Any]] = []
        for item in response.get("results", []):
            evidence.append(
                {
                    "title": item.get("title"),
                    "url": item.get("url"),
                    "content": item.get("content"),
                    "score": item.get("score"),
                }
            )
        return evidence


def retrieve_evidence(
    claim: str,
    max_results: int = 5,
    tavily_client: Any | None = None,
) -> list[dict[str, Any]]:
    """Retrieve web evidence for a claim using Tavily.

    Preserves the notebook's `retrieve_evidence(claim, max_results=5)` signature
    while allowing explicit client injection for testing and service reuse.
    """
    if isinstance(tavily_client, TavilyEvidenceClient):
        return tavily_client.retrieve(claim, max_results=max_results)

    wrapper = TavilyEvidenceClient(client=tavily_client)
    return wrapper.retrieve(claim, max_results=max_results)
