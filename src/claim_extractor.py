"""Factual claim extraction using QwenService.

Migrated from `Information_Verification_Input_Pipeline (1).ipynb`
(cell 131 and line-splitting logic from cell 134).
"""

from __future__ import annotations

from src.qwen_service import QwenService

CLAIM_EXTRACTION_SYSTEM_PROMPT: str = (
    "Extract independently checkable factual claims from the text. "
    "For each claim, preserve the exact people, parties, actions, numbers, dates, "
    "and attributions stated in the source. "
    "Do not infer who a pronoun or vague phrase refers to. "
    "Do not change who did, said, proposed, accepted, or rejected something. "
    "Do not combine separate claims or add details not explicitly stated. "
    "Include specific figures, events, and attributed statements. "
    "Ignore personal anecdotes and website navigation or subscription text. "
    "Return one claim per line."
)


def extract_claims(text: str, qwen_service: QwenService) -> str:
    """Extract factual claims as newline-separated text via QwenService."""
    messages = [
        {"role": "system", "content": CLAIM_EXTRACTION_SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    return qwen_service.generate_chat(messages, max_new_tokens=700).strip()


def parse_claims(claims_text: str) -> list[str]:
    """Split newline-separated claim text into a cleaned list of non-empty claims."""
    return [claim.strip() for claim in claims_text.splitlines() if claim.strip()]


def extract_claims_list(text: str, qwen_service: QwenService) -> list[str]:
    """Extract factual claims and return them as a list of strings."""
    return parse_claims(extract_claims(text, qwen_service))
