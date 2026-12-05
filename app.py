"""Streamlit frontend for the Evidence-Based Information Verification Assistant."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import pytesseract
import streamlit as st

from src.config import get_settings, setup_logging
from src.evidence_ranker import PassageRanker
from src.pipeline import verify_input
from src.verifier import DebertaVerifier, HttpDebertaVerifier
from ui.components import (
    init_stage_states,
    render_explanation_processing,
    render_final_explanation,
    render_header,
    render_pipeline_progress,
    render_verification_results,
)
from ui.styles import CUSTOM_CSS, DARK_THEME_OVERRIDES

st.set_page_config(
    page_title="Information Verification Assistant",
    page_icon="🔍",
    layout="wide",
)

setup_logging()
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_deberta_verifier() -> DebertaVerifier | HttpDebertaVerifier:
    """Create a single cached DeBERTa verifier instance per Streamlit session."""
    settings = get_settings()
    if settings.deberta_api_url:
        return HttpDebertaVerifier(
            api_url=settings.deberta_api_url,
            api_key=settings.deberta_api_key or settings.qwen_api_key,
        )
    return DebertaVerifier(device="cpu")


@st.cache_resource
def get_passage_ranker() -> PassageRanker:
    """Create a single cached PassageRanker instance per Streamlit session."""
    return PassageRanker()


def _get_readiness() -> dict[str, bool]:
    settings = get_settings()
    deberta_remote = bool(settings.deberta_api_url)
    deberta_key = settings.deberta_api_key or settings.qwen_api_key
    return {
        "deberta_ready": (
            bool(deberta_key)
            if deberta_remote
            else settings.deberta_model_path.exists()
        ),
        "deberta_remote": deberta_remote,
        "tavily_configured": bool(settings.tavily_api_key),
        "qwen_configured": bool(settings.qwen_api_url and settings.qwen_api_key),
    }


def main() -> None:
    dark_mode = st.toggle("Dark mode", value=False, key="ui_dark_mode")
    if dark_mode:
        st.markdown(DARK_THEME_OVERRIDES, unsafe_allow_html=True)

    readiness = _get_readiness()
    render_header(readiness)

    if not readiness["tavily_configured"] or not readiness["qwen_configured"]:
        missing = []
        if not readiness["tavily_configured"]:
            missing.append("`TAVILY_API_KEY`")
        if not readiness["qwen_configured"]:
            missing.append("`QWEN_API_URL` / `QWEN_API_KEY`")
        st.warning(
            "Environment configuration incomplete: "
            + ", ".join(missing)
            + " not set in `.env`. Live end-to-end verification requires these services."
        )

    st.markdown("### Input Workspace")
    input_mode = st.radio(
        "Select input type",
        ["Text", "Article URL", "Image"],
        horizontal=True,
    )

    user_value: Any = None
    uploaded_file = None

    if input_mode == "Text":
        user_value = st.text_area(
            "Paste a claim, social media post, or message",
            height=170,
            placeholder="Example: The Reserve Bank of India kept the repo rate unchanged at 6.5%...",
        )
        if user_value and user_value.strip():
            st.caption(
                f"Preview: {len(user_value.strip())} characters across "
                f"{len([ln for ln in user_value.splitlines() if ln.strip()])} line(s)."
            )

    elif input_mode == "Article URL":
        user_value = st.text_input(
            "Enter a public news article URL",
            placeholder="https://example.com/news/article",
        )
        if user_value and user_value.strip():
            st.caption(f"Target URL: {user_value.strip()}")

    else:
        uploaded_file = st.file_uploader(
            "Upload an image or screenshot containing text",
            type=["png", "jpg", "jpeg"],
        )
        if uploaded_file is not None:
            st.image(uploaded_file, caption=uploaded_file.name, width=360)

    verify_clicked = st.button(
        "Verify Information",
        type="primary",
        use_container_width=True,
    )

    explanation_placeholder = st.empty()
    progress_placeholder = st.empty()
    results_placeholder = st.container()

    if not verify_clicked:
        return

    # Validate non-empty user input before invoking pipeline
    if input_mode in {"Text", "Article URL"} and (
        not isinstance(user_value, str) or not user_value.strip()
    ):
        st.error(f"Please provide a valid {input_mode.lower()} before verifying.")
        return

    if input_mode == "Image" and uploaded_file is None:
        st.error("Please upload an image file before verifying.")
        return

    # Fail fast with actionable guidance if required services are unconfigured
    missing_items = []
    if not readiness["deberta_ready"]:
        if readiness.get("deberta_remote"):
            missing_items.append(
                "`DEBERTA_API_KEY` (or `QWEN_API_KEY`) in `.env` for remote DeBERTa"
            )
        else:
            missing_items.append(
                "Local DeBERTa checkpoint (`DEBERTA_MODEL_PATH`, default `models/three_class_verifier_final`)"
            )
    if not readiness["tavily_configured"]:
        missing_items.append("`TAVILY_API_KEY` in `.env`")
    if not readiness["qwen_configured"]:
        missing_items.append(
            "`QWEN_API_URL` and `QWEN_API_KEY` in `.env` (Colab-hosted Qwen endpoint)"
        )

    if missing_items:
        st.error(
            "Cannot start verification because required configuration is missing:\n- "
            + "\n- ".join(missing_items)
            + "\n\nCopy `.env.example` to `.env`, set the required values, and restart the app."
        )
        return

    stage_states = init_stage_states()
    claim_history: dict[int, dict[str, Any]] = {}
    progress_state = {"ratio": 0.0}
    render_explanation_processing(explanation_placeholder)
    render_pipeline_progress(
        progress_placeholder,
        stage_states,
        claim_history,
        progress_ratio=progress_state["ratio"],
    )

    def _compute_progress_ratio() -> float:
        initial_done = sum(
            1
            for s in stage_states.values()
            if s["stage_index"] <= 3 and s["status"] in {"completed", "failed", "skipped"}
        )
        total_claims = max(
            [1] + [info.get("total_claims") or 1 for info in claim_history.values()]
        )
        total_steps = 3 + 7 * total_claims
        completed_claims = sum(
            1
            for info in claim_history.values()
            if info["status"] in {"completed", "failed"}
        )
        current_claim_done = sum(
            1
            for s in stage_states.values()
            if s["stage_index"] >= 4 and s["status"] in {"completed", "failed", "skipped"}
        )
        completed_steps = (
            initial_done
            + completed_claims * 7
            + (current_claim_done if completed_claims < total_claims else 0)
        )
        raw_ratio = completed_steps / total_steps if total_steps else 0.0
        progress_state["ratio"] = max(progress_state["ratio"], min(1.0, raw_ratio))
        return progress_state["ratio"]

    def on_progress(event: dict[str, Any]) -> None:
        stage_id = event["stage_id"]
        claim_idx = event.get("claim_index")
        total_claims = event.get("total_claims")

        # Reset per-claim stages (4-10) when moving to a subsequent claim
        if (
            claim_idx is not None
            and claim_idx > 1
            and stage_id == "evidence_retrieval"
            and event["status"] == "in_progress"
        ):
            for s_id, s_state in stage_states.items():
                if s_state["stage_index"] >= 4:
                    s_state["status"] = "pending"
                    s_state["detail"] = ""
                    s_state["claim_index"] = claim_idx
                    s_state["total_claims"] = total_claims

        if claim_idx is not None and total_claims is not None:
            is_claim_done = (
                stage_id == "report_generation" and event["status"] == "completed"
            )
            claim_history[claim_idx] = {
                "claim_index": claim_idx,
                "total_claims": total_claims,
                "stage_label": event["label"],
                "status": (
                    "completed"
                    if is_claim_done
                    else ("failed" if event["status"] == "failed" else "in_progress")
                ),
            }

        if stage_id in stage_states:
            stage_states[stage_id]["status"] = event["status"]
            stage_states[stage_id]["detail"] = event.get("detail", "")
            stage_states[stage_id]["claim_index"] = claim_idx
            stage_states[stage_id]["total_claims"] = total_claims
        render_pipeline_progress(
            progress_placeholder,
            stage_states,
            claim_history,
            progress_ratio=_compute_progress_ratio(),
        )

    temp_image_path: str | None = None
    try:
        if input_mode == "Image" and uploaded_file is not None:
            suffix = Path(uploaded_file.name).suffix or ".png"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getvalue())
                temp_image_path = tmp.name
            pipeline_type = "image"
            pipeline_value: Any = temp_image_path
        elif input_mode == "Article URL":
            pipeline_type = "url"
            pipeline_value = user_value.strip()
        else:
            pipeline_type = "text"
            pipeline_value = user_value

        result = verify_input(
            pipeline_type,
            pipeline_value,
            passage_ranker=get_passage_ranker(),
            deberta_verifier=get_deberta_verifier(),
            progress_callback=on_progress,
        )

        render_final_explanation(explanation_placeholder, result)
        render_pipeline_progress(
            progress_placeholder,
            stage_states,
            claim_history,
            collapsed=True,
            progress_ratio=progress_state["ratio"],
        )

        with results_placeholder:
            render_verification_results(result)

        st.html(
            """<script>
            (function() {
                var target = document.getElementById('final-explanation-anchor')
                    || (window.parent && window.parent.document.getElementById('final-explanation-anchor'));
                if (target) {
                    target.scrollIntoView({ behavior: 'smooth', block: 'start' });
                }
            })();
            </script>""",
            unsafe_allow_javascript=True,
        )

    except pytesseract.TesseractNotFoundError:
        st.error(
            "Tesseract OCR executable was not found. Install Tesseract OCR or set "
            "`TESSERACT_CMD` in `.env` (for example, "
            "`TESSERACT_CMD=C:\\Program Files\\Tesseract-OCR\\tesseract.exe`) and restart the app."
        )
    except ValueError as exc:
        st.error(f"Verification input or configuration error: {exc}")
    except RuntimeError as exc:
        st.error(f"Verification service error: {exc}")
    except Exception:
        st.error(
            "An unexpected error occurred during verification. "
            "Check your environment configuration and try again."
        )
    finally:
        if temp_image_path and os.path.exists(temp_image_path):
            try:
                os.remove(temp_image_path)
            except OSError:
                pass


if __name__ == "__main__":
    main()
