"""Language detection and Hindi/Hinglish normalization.

Migrated from `Information_Verification_Input_Pipeline (1).ipynb`
(cells 124, 127, 129).
"""

from __future__ import annotations

import re

from langdetect import DetectorFactory, detect

from src.qwen_service import QwenService

DetectorFactory.seed = 0

HINDI_WORDS: set[str] = {
    "hai", "hain", "tha", "thi", "ka", "ki", "ke",
    "ko", "se", "mein", "mera", "meri", "mere",
    "kya", "kyun", "kaise", "kab", "nahi", "nahin",
    "raha", "rahi", "rahe", "sarkar", "sabhi",
    "bahut", "kyunki", "magar", "agar", "aap",
    "tum", "hum", "unka", "unki",
}

TRANSLATION_SYSTEM_PROMPT: str = (
    "You are a multilingual translation assistant. "
    "Translate the given Hindi, Hinglish, or mixed-language "
    "text into accurate English. "
    "Preserve the original meaning, names, numbers, dates, "
    "negation, and factual details. "
    "Do not add information or verify the claim. "
    "Return only the English translation."
)


def detect_language(text: str) -> str:
    """Detect English, Hindi (`hi`), Hinglish (`hinglish`), or `unknown`."""
    if not text.strip():
        return "unknown"

    # Detect Devanagari and Latin scripts
    has_devanagari = bool(re.search(r"[\u0900-\u097F]", text))
    has_latin = bool(re.search(r"[a-zA-Z]", text))

    if has_devanagari and has_latin:
        return "hinglish"

    if has_devanagari:
        return "hi"

    # Detect Romanized Hindi
    words = set(re.findall(r"\b[a-zA-Z]+\b", text.lower()))
    if words.intersection(HINDI_WORDS):
        return "hinglish"

    try:
        return detect(text)
    except Exception:
        return "unknown"


def translate_hinglish_to_english(text: str, qwen_service: QwenService) -> str:
    """Translate Hindi, Hinglish, or mixed-language text to English via QwenService."""
    messages = [
        {"role": "system", "content": TRANSLATION_SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    return qwen_service.generate_chat(messages, max_new_tokens=150).strip()


def normalize_language(
    text: str,
    qwen_service: QwenService | None = None,
) -> dict[str, str]:
    """Detect language and normalize Hindi/Hinglish text to English."""
    language = detect_language(text)

    if language == "en":
        normalized_text = text
    elif language in {"hi", "hinglish"}:
        if qwen_service is None:
            raise ValueError(
                "qwen_service is required to normalize Hindi or Hinglish text."
            )
        normalized_text = translate_hinglish_to_english(text, qwen_service)
    else:
        normalized_text = text

    return {
        "original_text": text,
        "normalized_text": normalized_text,
        "language": language,
    }
