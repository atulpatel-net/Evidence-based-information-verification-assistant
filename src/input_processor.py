"""Input processing utilities for text, public article URLs, and images (OCR).

Migrated from `Information_Verification_Input_Pipeline (1).ipynb`
(cells 108, 112, 113, 118, 120).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytesseract
import trafilatura
from PIL import Image

from src.config import get_settings

logger = logging.getLogger(__name__)


def process_text(text: str) -> dict[str, Any]:
    """Validate and clean text line-by-line while preserving paragraph breaks."""
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    original_text = text

    # Clean each line while preserving paragraph boundaries
    lines = [" ".join(line.split()) for line in text.splitlines()]
    cleaned_text = "\n".join(line for line in lines if line).strip()

    if not cleaned_text:
        raise ValueError("Please provide some text.")

    return {
        "input_type": "text",
        "original_text": original_text,
        "cleaned_text": cleaned_text,
    }


def extract_article_text(url: str) -> str:
    """Download a public article URL and extract its main text via Trafilatura."""
    if not isinstance(url, str):
        raise TypeError("URL must be a string.")

    normalized_url = url.strip()
    parsed = urlparse(normalized_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Invalid URL. Please provide a valid http or https URL.")

    downloaded = trafilatura.fetch_url(normalized_url)
    if downloaded is None:
        raise RuntimeError("Unable to download the webpage.")

    article_text = trafilatura.extract(downloaded)
    if not article_text:
        raise ValueError("No article text found.")

    return article_text


def process_url_input(url: str) -> dict[str, Any]:
    """Extract and clean article text from a public URL."""
    article_text = extract_article_text(url)
    result = process_text(article_text)
    result["input_type"] = "url"
    result["source_url"] = url.strip()
    return result


def process_image(
    image_path: str | Path,
    tesseract_cmd: str | None = None,
) -> dict[str, Any]:
    """Extract text from an image using Tesseract OCR (`eng+hin`) and clean it."""
    resolved_cmd = (tesseract_cmd or get_settings().tesseract_cmd).strip()
    if resolved_cmd:
        pytesseract.pytesseract.tesseract_cmd = resolved_cmd

    with Image.open(image_path) as image:
        extracted_text = pytesseract.image_to_string(image, lang="eng+hin")

    result = process_text(extracted_text)
    result["input_type"] = "image"
    result["source_image"] = str(image_path)
    return result


def process_input(input_type: str, value: Any) -> dict[str, Any]:
    """Dispatch user input (`text`, `url`, or `image`) to the appropriate processor."""
    if input_type == "text":
        return process_text(value)
    if input_type == "url":
        return process_url_input(value)
    if input_type == "image":
        return process_image(value)
    raise ValueError("Input type must be text, url, or image.")
