"""UI smoke and integration tests for `app.py` using Streamlit AppTest.

Note: These tests mock external services (`verify_input` / `DebertaVerifier` /
`PassageRanker`) to verify that `app.py` renders cleanly, validates inputs,
and displays real pipeline progress events and verification results.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_renders_initial_workspace_and_rejects_empty_text() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()

    assert not at.exception
    assert len(at.radio) == 1
    assert at.radio[0].value == "Text"

    # Click Verify with empty text -> should show error without crashing
    at.button[0].click().run()
    assert not at.exception
    assert len(at.error) >= 1
    assert "Please provide a valid text" in at.error[0].value


def test_app_displays_pipeline_progress_events_and_results(monkeypatch) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")
    monkeypatch.setenv("QWEN_API_URL", "https://example-colab.ngrok.io")
    monkeypatch.setenv("QWEN_API_KEY", "test-qwen-key")

    def fake_verify_input(input_type, value, **kwargs):
        cb = kwargs.get("progress_callback")
        if cb:
            cb(
                {
                    "stage_id": "input_processing",
                    "stage_index": 1,
                    "total_stages": 10,
                    "label": "Input Processing",
                    "status": "completed",
                    "claim_index": None,
                    "total_claims": None,
                    "detail": "Extracted 48 character(s).",
                }
            )
            cb(
                {
                    "stage_id": "report_generation",
                    "stage_index": 10,
                    "total_stages": 10,
                    "label": "Final Report Generation",
                    "status": "completed",
                    "claim_index": 1,
                    "total_claims": 1,
                    "detail": "Report ready.",
                }
            )
        return {
            "input_type": input_type,
            "original_text": value,
            "cleaned_text": value,
            "language": "en",
            "normalized_text": value,
            "claims": ["Sample factual claim."],
            "status": "completed",
            "claim_results": [
                {
                    "claim": "Sample factual claim.",
                    "status": "verified",
                    "verdict": "SUPPORTED",
                    "evidence_strength": "LOW",
                    "verification_results": [
                        {
                            "title": "Sample News",
                            "url": "https://news1.com/article",
                            "passage": "Sample News confirmed the factual claim.",
                            "prediction": "SUPPORTED",
                            "relevance_score": 0.91,
                            "source_assessment": "Unverified",
                        }
                    ],
                    "report": {
                        "claim": "Sample factual claim.",
                        "verdict": "SUPPORTED",
                        "evidence_strength": "LOW",
                        "publisher_summary": {
                            "total_articles": 1,
                            "distinct_publisher_domains": 1,
                        },
                        "explanation": {
                            "summary": "The claim received a SUPPORTED verdict with LOW strength.",
                            "supporting_evidence": "news1.com reports the factual claim.",
                            "contradicting_evidence": "No contradicting evidence was found.",
                            "reasoning": "The passage matches the claim.",
                            "limitations": "Sources are Unverified.",
                            "conclusion": "Verdict is SUPPORTED with LOW strength.",
                        },
                        "explanation_metadata": {
                            "generation_method": "Python Fallback",
                            "validation_status": "Fallback",
                            "validation_errors": [],
                        },
                        "sources": [
                            {
                                "title": "Sample News",
                                "publisher": "news1.com",
                                "url": "https://news1.com/article",
                                "verdict": "SUPPORTED",
                                "source_assessment": "Unverified",
                            }
                        ],
                    },
                }
            ],
        }

    with (
        patch("src.verifier.DebertaVerifier", return_value=object()),
        patch("src.evidence_ranker.PassageRanker", return_value=object()),
        patch("src.pipeline.verify_input", side_effect=fake_verify_input) as mock_verify,
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
        at.text_area[0].input("Sample factual claim.").run()
        at.button[0].click().run()

        assert not at.exception
        mock_verify.assert_called_once()
        assert "progress_callback" in mock_verify.call_args.kwargs
        markdown_text = "\n".join(m.value for m in at.markdown)
        assert "Live Verification Pipeline" in markdown_text
        assert "Final Report Generation" in markdown_text
        assert "Verification Results" in markdown_text
        assert "SUPPORTED" in markdown_text
        assert "Python Fallback" in markdown_text


def test_app_shows_actionable_error_when_services_unconfigured(monkeypatch) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "")
    monkeypatch.setenv("QWEN_API_URL", "")

    with patch("src.pipeline.verify_input") as mock_verify:
        at = AppTest.from_file(APP_PATH, default_timeout=45)
        at.run()
        at.text_area[0].input("Some factual claim.").run()
        at.button[0].click().run()

        assert not at.exception
        mock_verify.assert_not_called()
        assert len(at.error) >= 1
        assert "Cannot start verification because required configuration is missing" in at.error[0].value
        assert "TAVILY_API_KEY" in at.error[0].value
        assert "QWEN_API_URL" in at.error[0].value
        markdown_text = "\n".join(m.value for m in at.markdown)
        assert "Live Verification Pipeline" not in markdown_text


def test_app_displays_multi_claim_progress(monkeypatch) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")
    monkeypatch.setenv("QWEN_API_URL", "https://example-colab.ngrok.io")
    monkeypatch.setenv("QWEN_API_KEY", "test-qwen-key")

    def fake_multi_claim_verify(input_type, value, **kwargs):
        cb = kwargs.get("progress_callback")
        if cb:
            cb(
                {
                    "stage_id": "report_generation",
                    "stage_index": 10,
                    "total_stages": 10,
                    "label": "Final Report Generation",
                    "status": "completed",
                    "claim_index": 1,
                    "total_claims": 2,
                    "detail": "Report ready.",
                }
            )
            cb(
                {
                    "stage_id": "evidence_retrieval",
                    "stage_index": 4,
                    "total_stages": 10,
                    "label": "Evidence Retrieval",
                    "status": "in_progress",
                    "claim_index": 2,
                    "total_claims": 2,
                    "detail": "Searching web evidence...",
                }
            )
        return {
            "input_type": input_type,
            "original_text": value,
            "cleaned_text": value,
            "language": "en",
            "normalized_text": value,
            "claims": ["Claim 1.", "Claim 2."],
            "status": "completed",
            "claim_results": [],
        }

    with (
        patch("src.verifier.DebertaVerifier", return_value=object()),
        patch("src.evidence_ranker.PassageRanker", return_value=object()),
        patch("src.pipeline.verify_input", side_effect=fake_multi_claim_verify),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=45)
        at.run()
        at.text_area[0].input("Claim 1. Claim 2.").run()
        at.button[0].click().run()

        assert not at.exception
        markdown_text = "\n".join(m.value for m in at.markdown)
        assert "Claim 1: Completed" in markdown_text
        assert "Claim 2: Evidence Retrieval" in markdown_text


def _run_app_with_result(monkeypatch, fake_result: dict) -> AppTest:
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")
    monkeypatch.setenv("QWEN_API_URL", "https://example-colab.ngrok.io")
    monkeypatch.setenv("QWEN_API_KEY", "test-qwen-key")

    with (
        patch("src.verifier.DebertaVerifier", return_value=object()),
        patch("src.evidence_ranker.PassageRanker", return_value=object()),
        patch("src.pipeline.verify_input", return_value=fake_result),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=45)
        at.run()
        at.text_area[0].input(fake_result["original_text"]).run()
        at.button[0].click().run()
        return at


def test_ui_displays_main_result_qwen_explanation_and_collapsed_diagnostics(
    monkeypatch,
) -> None:
    claim = "Narendra Modi is the Prime Minister of India."
    fake_result = {
        "input_type": "text",
        "original_text": claim,
        "cleaned_text": claim,
        "language": "en",
        "normalized_text": claim,
        "claims": [claim],
        "status": "completed",
        "claim_results": [
            {
                "claim": claim,
                "status": "verified",
                "verdict": "SUPPORTED",
                "evidence_strength": "MODERATE",
                "verification_results": [
                    {
                        "title": "PM India Official",
                        "url": "https://www.pmindia.gov.in/en/",
                        "passage": "Narendra Modi is the Prime Minister of India.",
                        "prediction": "SUPPORTED",
                        "probabilities": {"REFUTED": 0.01, "SUPPORTED": 0.98, "NEI": 0.01},
                        "relevance_score": 0.94,
                        "source_assessment": "Higher-authority candidate",
                    },
                    {
                        "title": "Counter Example",
                        "url": "https://example.org/other",
                        "passage": "Unrelated context about parliament.",
                        "prediction": "NEI",
                        "probabilities": {"REFUTED": 0.05, "SUPPORTED": 0.05, "NEI": 0.90},
                        "relevance_score": 0.51,
                        "source_assessment": "Unverified",
                    },
                ],
                "report": {
                    "claim": claim,
                    "verdict": "SUPPORTED",
                    "evidence_strength": "MODERATE",
                    "publisher_summary": {
                        "total_articles": 2,
                        "distinct_publisher_domains": 2,
                    },
                    "explanation": {
                        "summary": "Official sources confirm Narendra Modi is the Prime Minister of India.",
                        "supporting_evidence": "pmindia.gov.in states Narendra Modi is the Prime Minister of India.",
                        "contradicting_evidence": "No contradicting evidence was found in the retrieved material.",
                        "reasoning": "The official government portal directly matches the claim.",
                        "limitations": "Distinct publisher domains do not establish independent reporting.",
                        "conclusion": "Verdict is SUPPORTED with MODERATE evidence strength.",
                    },
                    "explanation_metadata": {
                        "generation_method": "Qwen",
                        "validation_status": "Passed",
                        "validation_errors": [],
                    },
                    "sources": [
                        {
                            "title": "PM India Official",
                            "publisher": "pmindia.gov.in",
                            "url": "https://www.pmindia.gov.in/en/",
                            "verdict": "SUPPORTED",
                            "source_assessment": "Higher-authority candidate",
                        }
                    ],
                },
            }
        ],
    }

    at = _run_app_with_result(monkeypatch, fake_result)
    assert not at.exception

    markdown_text = "\n".join(m.value for m in at.markdown)
    # Main result elements
    assert claim in markdown_text
    assert "Verdict: SUPPORTED" in markdown_text
    assert "Evidence Strength: <strong>MODERATE</strong>" in markdown_text
    assert "Official sources confirm Narendra Modi is the Prime Minister of India." in markdown_text
    assert "The official government portal directly matches the claim." in markdown_text
    assert "Explanation: Qwen" in markdown_text
    assert "Supporting Evidence (1)" in markdown_text
    assert "Refuting Evidence (0)" in markdown_text
    assert "https://www.pmindia.gov.in/en/" in markdown_text
    assert "Important Limitations:" in markdown_text

    # Expanders preserve pipeline stages and technical diagnostics, collapsed by default
    expander_labels = [e.label for e in at.expander]
    assert any("Pipeline Stages & Execution Details" in lbl for lbl in expander_labels)
    assert any("Technical Details & Model Diagnostics" in lbl for lbl in expander_labels)
    for exp in at.expander:
        if "Pipeline Stages" in exp.label or "Technical Details" in exp.label:
            assert exp.proto.expanded is False


def test_ui_displays_python_fallback_label_and_refuting_evidence(
    monkeypatch,
) -> None:
    claim = "Narendra Modi is the president of India."
    fake_result = {
        "input_type": "text",
        "original_text": claim,
        "cleaned_text": claim,
        "language": "en",
        "normalized_text": claim,
        "claims": [claim],
        "status": "completed",
        "claim_results": [
            {
                "claim": claim,
                "status": "verified",
                "verdict": "REFUTED",
                "evidence_strength": "LIMITED",
                "verification_results": [
                    {
                        "title": "President of India Official",
                        "url": "https://presidentofindia.nic.in/",
                        "passage": "Droupadi Murmu is the President of India.",
                        "prediction": "REFUTED",
                        "probabilities": {"REFUTED": 0.99, "SUPPORTED": 0.005, "NEI": 0.005},
                        "relevance_score": 0.89,
                        "source_assessment": "Higher-authority candidate",
                    }
                ],
                "report": {
                    "claim": claim,
                    "verdict": "REFUTED",
                    "evidence_strength": "LIMITED",
                    "publisher_summary": {
                        "total_articles": 1,
                        "distinct_publisher_domains": 1,
                    },
                    "explanation": {
                        "summary": "The claim received a REFUTED verdict with LIMITED evidence strength.",
                        "supporting_evidence": "No supporting evidence was retrieved.",
                        "contradicting_evidence": "- presidentofindia.nic.in: Droupadi Murmu is the President of India.",
                        "reasoning": "Retrieved passages contradict the claim.",
                        "limitations": "Distinct publisher domains do not establish independent reporting.",
                        "conclusion": "The final verification verdict is REFUTED.",
                    },
                    "explanation_metadata": {
                        "generation_method": "Python Fallback",
                        "validation_status": "Fallback",
                        "validation_errors": ["Qwen generation failed: timeout"],
                    },
                    "sources": [
                        {
                            "title": "President of India Official",
                            "publisher": "presidentofindia.nic.in",
                            "url": "https://presidentofindia.nic.in/",
                            "verdict": "REFUTED",
                            "source_assessment": "Higher-authority candidate",
                        }
                    ],
                },
            }
        ],
    }

    at = _run_app_with_result(monkeypatch, fake_result)
    assert not at.exception

    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "Explanation: Python Fallback" in markdown_text
    assert "Verdict: REFUTED" in markdown_text
    assert "Refuting Evidence (1)" in markdown_text
    assert "Droupadi Murmu is the President of India." in markdown_text
    assert "https://presidentofindia.nic.in/" in markdown_text
    assert "Qwen generation failed: timeout" in "\n".join(c.value for c in at.caption)


def test_header_shows_remote_deberta_and_checks_api_keys(monkeypatch) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")
    monkeypatch.setenv("QWEN_API_URL", "https://example-colab.ngrok.io")
    monkeypatch.setenv("QWEN_API_KEY", "test-qwen-key")
    monkeypatch.setenv("DEBERTA_API_URL", "https://example-colab.ngrok.io")
    monkeypatch.setenv("DEBERTA_API_KEY", "")

    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert not at.exception
    header_html = "\n".join(m.value for m in at.markdown)
    assert "DeBERTa API: Configured" in header_html
    assert "Qwen API: Configured" in header_html

    # Missing QWEN_API_KEY should mark both Qwen and remote DeBERTa unconfigured
    monkeypatch.setenv("QWEN_API_KEY", "")
    at2 = AppTest.from_file(APP_PATH, default_timeout=45)
    at2.run()
    header_html2 = "\n".join(m.value for m in at2.markdown)
    assert "DeBERTa API: Key Missing" in header_html2
    assert "Qwen API: Not Set" in header_html2


def test_source_links_escape_brackets_and_special_chars(monkeypatch) -> None:
    claim = "Test claim."
    fake_result = {
        "input_type": "text",
        "original_text": claim,
        "cleaned_text": claim,
        "language": "en",
        "normalized_text": claim,
        "claims": [claim],
        "status": "completed",
        "claim_results": [
            {
                "claim": claim,
                "status": "verified",
                "verdict": "INSUFFICIENT EVIDENCE",
                "evidence_strength": "LOW",
                "verification_results": [],
                "report": {
                    "claim": claim,
                    "verdict": "INSUFFICIENT EVIDENCE",
                    "evidence_strength": "LOW",
                    "publisher_summary": {
                        "total_articles": 1,
                        "distinct_publisher_domains": 1,
                    },
                    "explanation": {
                        "summary": "INSUFFICIENT EVIDENCE with LOW strength.",
                        "supporting_evidence": "None",
                        "contradicting_evidence": "No contradicting evidence was found.",
                        "reasoning": "Insufficient.",
                        "limitations": "LOW strength.",
                        "conclusion": "INSUFFICIENT EVIDENCE.",
                    },
                    "explanation_metadata": {
                        "generation_method": "Python Fallback",
                        "validation_status": "Fallback",
                        "validation_errors": [],
                    },
                    "sources": [
                        {
                            "title": "[Update] Report (2026) <Draft>",
                            "publisher": "example.com",
                            "url": "https://example.com/a(1)?q=x&y=2",
                            "verdict": "NEI",
                            "source_assessment": "Unverified",
                        }
                    ],
                },
            }
        ],
    }

    at = _run_app_with_result(monkeypatch, fake_result)
    assert not at.exception
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "[Update] Report (2026) &lt;Draft&gt;" in markdown_text
    assert 'href="https://example.com/a(1)?q=x&amp;y=2"' in markdown_text


def test_multi_claim_progress_is_monotonic(monkeypatch) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")
    monkeypatch.setenv("QWEN_API_URL", "https://example-colab.ngrok.io")
    monkeypatch.setenv("QWEN_API_KEY", "test-qwen-key")

    observed_ratios: list[float] = []
    import ui.components as components_mod

    orig_render = components_mod.render_pipeline_progress

    def spy_render(container, stage_states, claim_history=None, **kwargs):
        if kwargs.get("progress_ratio") is not None:
            observed_ratios.append(kwargs["progress_ratio"])
        return orig_render(container, stage_states, claim_history, **kwargs)

    def fake_multi_claim(input_type, value, **kwargs):
        cb = kwargs.get("progress_callback")
        if cb:
            for idx, sid in enumerate(["input_processing", "language_normalization", "claim_extraction"], 1):
                cb({"stage_id": sid, "stage_index": idx, "total_stages": 10, "label": sid, "status": "completed", "claim_index": None, "total_claims": None, "detail": "ok"})
            for c_idx in (1, 2):
                for s_idx, sid in enumerate(["evidence_retrieval", "evidence_ranking", "deberta_verification", "evidence_aggregation", "evidence_strength", "explanation_generation", "report_generation"], 4):
                    cb({"stage_id": sid, "stage_index": s_idx, "total_stages": 10, "label": sid, "status": "in_progress", "claim_index": c_idx, "total_claims": 2, "detail": "running"})
                    cb({"stage_id": sid, "stage_index": s_idx, "total_stages": 10, "label": sid, "status": "completed", "claim_index": c_idx, "total_claims": 2, "detail": "done"})
        return {"input_type": input_type, "original_text": value, "cleaned_text": value, "language": "en", "normalized_text": value, "claims": ["C1", "C2"], "status": "completed", "claim_results": []}

    with (
        patch("ui.components.render_pipeline_progress", side_effect=spy_render),
        patch("src.verifier.DebertaVerifier", return_value=object()),
        patch("src.evidence_ranker.PassageRanker", return_value=object()),
        patch("src.pipeline.verify_input", side_effect=fake_multi_claim),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=45)
        at.run()
        at.text_area[0].input("C1. C2.").run()
        at.button[0].click().run()

    assert not at.exception
    assert len(observed_ratios) > 5
    assert observed_ratios == sorted(observed_ratios)
    assert observed_ratios[-1] == 1.0


def test_tesseract_not_found_shows_actionable_guidance(monkeypatch) -> None:
    import pytesseract

    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")
    monkeypatch.setenv("QWEN_API_URL", "https://example-colab.ngrok.io")
    monkeypatch.setenv("QWEN_API_KEY", "test-qwen-key")

    with (
        patch("src.verifier.DebertaVerifier", return_value=object()),
        patch("src.evidence_ranker.PassageRanker", return_value=object()),
        patch(
            "src.pipeline.verify_input",
            side_effect=pytesseract.TesseractNotFoundError(),
        ),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=45)
        at.run()
        at.text_area[0].input("Trigger OCR error path.").run()
        at.button[0].click().run()

    assert not at.exception
    assert len(at.error) >= 1
    assert "TESSERACT_CMD" in at.error[0].value


def test_redesigned_layout_orders_explanation_before_tracker_and_emits_scroll_and_theme_toggle(
    monkeypatch,
) -> None:
    claim = "The Reserve Bank of India is the central bank of India."
    fake_result = {
        "input_type": "text",
        "original_text": claim,
        "cleaned_text": claim,
        "language": "en",
        "normalized_text": claim,
        "claims": [claim],
        "status": "completed",
        "claim_results": [
            {
                "claim": claim,
                "status": "verified",
                "verdict": "SUPPORTED",
                "evidence_strength": "MODERATE",
                "verification_results": [],
                "report": {
                    "claim": claim,
                    "verdict": "SUPPORTED",
                    "evidence_strength": "MODERATE",
                    "publisher_summary": {"total_articles": 2, "distinct_publisher_domains": 2},
                    "explanation": {
                        "summary": "The claim is SUPPORTED with MODERATE strength.",
                        "supporting_evidence": "rbi.org.in and pib.gov.in confirm this.",
                        "contradicting_evidence": "No contradicting evidence was found.",
                        "reasoning": "Both official sources agree.",
                        "limitations": "MODERATE evidence strength.",
                        "conclusion": "Supported.",
                    },
                    "explanation_metadata": {
                        "generation_method": "Qwen",
                        "validation_status": "Passed",
                        "validation_errors": [],
                    },
                    "sources": [],
                },
            }
        ],
    }

    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")
    monkeypatch.setenv("QWEN_API_URL", "https://example-colab.ngrok.io")
    monkeypatch.setenv("QWEN_API_KEY", "test-qwen-key")

    with (
        patch("src.verifier.DebertaVerifier", return_value=object()),
        patch("src.evidence_ranker.PassageRanker", return_value=object()),
        patch("src.pipeline.verify_input", return_value=fake_result),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=45)
        at.run()
        assert len(at.toggle) >= 1
        assert at.toggle[0].value is False

        # Toggle dark mode on and run verification
        at.toggle[0].set_value(True).run()
        at.text_area[0].input(claim).run()
        at.button[0].click().run()

    assert not at.exception
    markdown_text = "\n".join(m.value for m in at.markdown)
    # Final explanation must appear before the pipeline tracker
    exp_idx = markdown_text.find("Final Verification Explanation")
    tracker_idx = markdown_text.find("Live Verification Pipeline")
    assert exp_idx != -1 and tracker_idx != -1 and exp_idx < tracker_idx
    assert "Explanation Generation &amp; Validation" in markdown_text
    assert "final-explanation-anchor" in markdown_text
    # Ensure no indented-code-block raw HTML fragments exist
    for m in at.markdown:
        for line in m.value.splitlines():
            assert not line.startswith("    <")
    # Ensure auto-scroll script was emitted
    html_text = "\n".join(getattr(h, "value", getattr(h, "body", "")) for h in getattr(at, "html", []))
    assert "final-explanation-anchor" in html_text
    assert "scrollIntoView" in html_text
