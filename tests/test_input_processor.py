"""Unit tests for `src.input_processor` (Stage 2)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image, UnidentifiedImageError

from src.input_processor import (
    extract_article_text,
    process_image,
    process_input,
    process_text,
    process_url_input,
)


class TestProcessText:
    def test_preserves_paragraphs_and_cleans_whitespace(self) -> None:
        raw = "  First   paragraph  line. \n\n   Second\tparagraph   line.  "
        result = process_text(raw)

        assert result["input_type"] == "text"
        assert result["original_text"] == raw
        assert result["cleaned_text"] == "First paragraph line.\nSecond paragraph line."

    def test_rejects_non_string(self) -> None:
        with pytest.raises(TypeError, match="Input must be a string."):
            process_text(123)  # type: ignore[arg-type]

    @pytest.mark.parametrize("raw", ["", "   \n\t  "])
    def test_rejects_empty_or_whitespace_text(self, raw: str) -> None:
        with pytest.raises(ValueError, match="Please provide some text."):
            process_text(raw)


class TestProcessUrlInput:
    @patch("src.input_processor.trafilatura.extract")
    @patch("src.input_processor.trafilatura.fetch_url")
    def test_extracts_and_cleans_article(self, mock_fetch, mock_extract) -> None:
        mock_fetch.return_value = "<html><body><p>Hello world</p></body></html>"
        mock_extract.return_value = "  First   sentence.\n\nSecond  sentence. "

        result = process_url_input("https://example.com/news")

        mock_fetch.assert_called_once_with("https://example.com/news")
        mock_extract.assert_called_once()
        assert result == {
            "input_type": "url",
            "original_text": "  First   sentence.\n\nSecond  sentence. ",
            "cleaned_text": "First sentence.\nSecond sentence.",
            "source_url": "https://example.com/news",
        }

    @pytest.mark.parametrize("bad_url", ["", "not-a-url", "ftp://example.com/file"])
    def test_rejects_invalid_url(self, bad_url: str) -> None:
        with pytest.raises(ValueError, match="Invalid URL"):
            extract_article_text(bad_url)

    @patch("src.input_processor.trafilatura.fetch_url", return_value=None)
    def test_raises_on_download_failure(self, mock_fetch) -> None:
        with pytest.raises(RuntimeError, match="Unable to download the webpage."):
            extract_article_text("https://example.com/missing")

    @patch("src.input_processor.trafilatura.extract", return_value="")
    @patch("src.input_processor.trafilatura.fetch_url", return_value="<html></html>")
    def test_raises_when_no_article_text_found(self, mock_fetch, mock_extract) -> None:
        with pytest.raises(ValueError, match="No article text found."):
            extract_article_text("https://example.com/empty")


class TestProcessImage:
    @patch("src.input_processor.pytesseract.image_to_string")
    def test_extracts_text_from_image_with_eng_hin(
        self, mock_ocr, tmp_path: Path
    ) -> None:
        img_path = tmp_path / "sample.png"
        Image.new("RGB", (64, 32), color="white").save(img_path)
        mock_ocr.return_value = "  Breaking   news  \n\n  यह एक दावा है  "

        result = process_image(str(img_path))

        mock_ocr.assert_called_once()
        assert mock_ocr.call_args.kwargs["lang"] == "eng+hin"
        assert result["input_type"] == "image"
        assert result["source_image"] == str(img_path)
        assert result["cleaned_text"] == "Breaking news\nयह एक दावा है"

    @patch("src.input_processor.pytesseract.image_to_string", return_value="   \n  ")
    def test_raises_when_ocr_finds_no_text(self, mock_ocr, tmp_path: Path) -> None:
        img_path = tmp_path / "blank.png"
        Image.new("RGB", (32, 32), color="white").save(img_path)

        with pytest.raises(ValueError, match="Please provide some text."):
            process_image(img_path)

    def test_raises_on_missing_image(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            process_image(tmp_path / "does_not_exist.png")

    def test_raises_on_unreadable_image(self, tmp_path: Path) -> None:
        bad_file = tmp_path / "corrupt.png"
        bad_file.write_text("not an image", encoding="utf-8")

        with pytest.raises(UnidentifiedImageError):
            process_image(bad_file)


class TestProcessInputDispatcher:
    def test_dispatches_text(self) -> None:
        result = process_input("text", "Claim one.")
        assert result["input_type"] == "text"
        assert result["cleaned_text"] == "Claim one."

    @patch("src.input_processor.process_url_input")
    def test_dispatches_url(self, mock_url) -> None:
        mock_url.return_value = {"input_type": "url", "cleaned_text": "Article"}
        result = process_input("url", "https://example.com")
        mock_url.assert_called_once_with("https://example.com")
        assert result["input_type"] == "url"

    @patch("src.input_processor.process_image")
    def test_dispatches_image(self, mock_img) -> None:
        mock_img.return_value = {"input_type": "image", "cleaned_text": "OCR"}
        result = process_input("image", "img.png")
        mock_img.assert_called_once_with("img.png")
        assert result["input_type"] == "image"

    def test_rejects_unknown_input_type(self) -> None:
        with pytest.raises(ValueError, match="Input type must be text, url, or image."):
            process_input("audio", "clip.mp3")
