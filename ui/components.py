"""Reusable UI rendering components for the Streamlit frontend."""

from __future__ import annotations

import html
import inspect
from typing import Any

import streamlit as st

from src.pipeline import PIPELINE_STAGES

_STAGE_DISPLAY_LABELS: dict[str, str] = {
    "explanation_generation": "Explanation Generation & Validation",
}


def init_stage_states() -> dict[str, dict[str, Any]]:
    """Create initial pending state for all 10 pipeline stages."""
    return {
        stage_id: {
            "stage_id": stage_id,
            "stage_index": idx,
            "label": _STAGE_DISPLAY_LABELS.get(stage_id, label),
            "status": "pending",
            "detail": "",
            "claim_index": None,
            "total_claims": None,
        }
        for idx, (stage_id, label) in enumerate(PIPELINE_STAGES, start=1)
    }


def render_header(readiness: dict[str, bool]) -> None:
    """Render clean header and non-secret service readiness indicators."""
    deberta_cls = "iva-chip-ok" if readiness["deberta_ready"] else "iva-chip-warn"
    tavily_cls = "iva-chip-ok" if readiness["tavily_configured"] else "iva-chip-warn"
    qwen_cls = "iva-chip-ok" if readiness["qwen_configured"] else "iva-chip-warn"

    if readiness.get("deberta_remote"):
        deberta_txt = (
            "DeBERTa API: Configured"
            if readiness["deberta_ready"]
            else "DeBERTa API: Key Missing"
        )
    else:
        deberta_txt = (
            "DeBERTa Checkpoint: Ready"
            if readiness["deberta_ready"]
            else "DeBERTa: Missing"
        )
    tavily_txt = (
        "Tavily API: Configured"
        if readiness["tavily_configured"]
        else "Tavily API: Not Set"
    )
    qwen_txt = (
        "Qwen API: Configured"
        if readiness["qwen_configured"]
        else "Qwen API: Not Set"
    )

    header_html = inspect.cleandoc(
        f"""
        <div class="iva-header">
        <div class="iva-title">Evidence-Based Information Verification Assistant</div>
        <p class="iva-subtitle">
        Extract factual claims, retrieve web evidence, evaluate claim-evidence pairs with
        a three-class DeBERTa verifier, and inspect grounded explanations with source links.
        </p>
        <div class="iva-status-strip">
        <span class="iva-chip {deberta_cls}">{deberta_txt}</span>
        <span class="iva-chip {tavily_cls}">{tavily_txt}</span>
        <span class="iva-chip {qwen_cls}">{qwen_txt}</span>
        </div>
        </div>
        """
    )
    st.markdown(header_html, unsafe_allow_html=True)


def render_explanation_processing(container: Any) -> None:
    """Render a subtle placeholder in the explanation slot while the pipeline runs."""
    with container.container():
        st.markdown(
            '<div class="iva-explanation-processing">'
            "Verification in progress — the final explanation will appear here once all stages complete."
            "</div>",
            unsafe_allow_html=True,
        )


def render_final_explanation(container: Any, result: dict[str, Any]) -> None:
    """Render the complete Final Verification Explanation immediately below the input area."""
    with container.container():
        st.markdown('<div id="final-explanation-anchor"></div>', unsafe_allow_html=True)
        st.markdown("### Final Verification Explanation")

        if result.get("status") == "no_claims_extracted":
            st.info(
                "No independently checkable factual claims were extracted from the input."
            )
            return

        claim_results = result.get("claim_results", [])
        total_claims = len(claim_results)

        for idx, cr in enumerate(claim_results, start=1):
            claim_title = cr.get("claim", f"Claim {idx}")
            if total_claims > 1:
                st.markdown(f"#### Claim {idx} of {total_claims}")
                st.markdown(f"> {claim_title}")

            if cr.get("status") == "error":
                st.error(
                    f"Verification failed for this claim: {cr.get('error', 'Unknown error')}"
                )
                continue

            verdict = cr.get("verdict") or "INSUFFICIENT EVIDENCE"
            strength = cr.get("evidence_strength") or "UNKNOWN"
            verdict_cls = _verdict_badge_class(verdict)
            report = cr.get("report") or {}
            explanation = report.get("explanation") or {}
            meta = report.get("explanation_metadata") or {}
            method = meta.get("generation_method", "Unknown")

            badges_html = inspect.cleandoc(
                f"""
                <div style="display:flex; flex-wrap:wrap; gap:0.6rem; align-items:center; margin:0.4rem 0 0.75rem 0;">
                <span class="iva-badge {verdict_cls}">Verdict: {html.escape(verdict)}</span>
                <span class="iva-chip">Evidence Strength: <strong>{html.escape(strength)}</strong></span>
                <span class="iva-chip">Explanation: {html.escape(method)}</span>
                </div>
                """
            )
            st.markdown(badges_html, unsafe_allow_html=True)

            if isinstance(explanation, dict):
                parts_html: list[str] = ['<div class="iva-explanation-card">']
                if total_claims == 1:
                    parts_html.append(
                        f'<p style="margin:0 0 0.6rem 0; font-weight:600;">Claim: {html.escape(str(claim_title))}</p>'
                    )
                for field_label, key in [
                    ("Summary", "summary"),
                    ("Supporting Evidence", "supporting_evidence"),
                    ("Contradicting Evidence", "contradicting_evidence"),
                    ("Reasoning", "reasoning"),
                    ("Limitations", "limitations"),
                    ("Conclusion", "conclusion"),
                ]:
                    val = str(explanation.get(key) or "").strip()
                    if val:
                        parts_html.append(
                            f'<p style="margin:0 0 0.5rem 0;"><strong>{field_label}:</strong> {html.escape(val)}</p>'
                        )
                parts_html.append("</div>")
                st.markdown("\n".join(parts_html), unsafe_allow_html=True)
            elif explanation:
                st.write(explanation)
            else:
                st.caption("No explanation available.")


def render_pipeline_progress(
    container: Any,
    stage_states: dict[str, dict[str, Any]],
    claim_history: dict[int, dict[str, Any]] | None = None,
    *,
    collapsed: bool = False,
    progress_ratio: float | None = None,
) -> None:
    """Render compact 10-stage pipeline progress tracker inside a Streamlit placeholder."""
    total = len(PIPELINE_STAGES)
    finished_count = sum(
        1
        for s in stage_states.values()
        if s["status"] in {"completed", "failed", "skipped"}
    )
    active_stage = next(
        (s for s in stage_states.values() if s["status"] == "in_progress"),
        None,
    )

    computed_ratio = (
        progress_ratio
        if progress_ratio is not None
        else (finished_count / total if total else 0.0)
    )
    computed_ratio = max(0.0, min(1.0, computed_ratio))

    def _render_body() -> None:
        st.markdown("#### Live Verification Pipeline")
        st.progress(computed_ratio)

        if active_stage is not None:
            claim_note = ""
            if active_stage.get("claim_index") and active_stage.get("total_claims"):
                claim_note = (
                    f" — Claim {active_stage['claim_index']} of "
                    f"{active_stage['total_claims']}"
                )
            st.caption(
                f"Stage {active_stage['stage_index']}/{total}: "
                f"**{active_stage['label']}**{claim_note}"
            )
        elif finished_count == total:
            st.caption(f"Pipeline finished ({total}/{total} stages).")
        else:
            st.caption("Waiting to start...")

        if claim_history and len(claim_history) >= 1:
            total_claims = max(
                (info.get("total_claims") or len(claim_history))
                for info in claim_history.values()
            )
            if total_claims > 1:
                claim_chips = []
                for c_idx in range(1, total_claims + 1):
                    c_info = claim_history.get(c_idx)
                    if not c_info:
                        claim_chips.append(
                            f'<span class="iva-chip">Claim {c_idx}: Pending</span>'
                        )
                    elif c_info["status"] == "completed":
                        claim_chips.append(
                            f'<span class="iva-chip iva-chip-ok">Claim {c_idx}: Completed</span>'
                        )
                    elif c_info["status"] == "failed":
                        claim_chips.append(
                            f'<span class="iva-chip iva-chip-warn">Claim {c_idx}: Failed ({html.escape(c_info["stage_label"])})</span>'
                        )
                    else:
                        claim_chips.append(
                            f'<span class="iva-chip">Claim {c_idx}: {html.escape(c_info["stage_label"])}</span>'
                        )
                st.markdown(
                    '<div class="iva-status-strip" style="margin-bottom:0.5rem;">'
                    + "".join(claim_chips)
                    + "</div>",
                    unsafe_allow_html=True,
                )

        steps_html: list[str] = ['<div class="iva-tracker-wrap"><div class="iva-tracker-grid">']
        for stage_id, _ in PIPELINE_STAGES:
            state = stage_states[stage_id]
            status = state["status"]
            label = html.escape(state["label"])
            idx = state["stage_index"]

            if status == "completed":
                icon_html = '<span class="iva-step-icon iva-icon-done">&#10003;</span>'
            elif status == "in_progress":
                icon_html = '<span class="iva-step-icon"><span class="iva-spinner"></span></span>'
            elif status == "failed":
                icon_html = '<span class="iva-step-icon iva-icon-failed">&#10007;</span>'
            else:
                icon_html = '<span class="iva-step-icon"><span class="iva-icon-pending"></span></span>'

            steps_html.append(
                f'<div class="iva-step iva-step-{status}" title="{idx}. {label}">'
                f"{icon_html}"
                f'<span class="iva-step-label">{idx}. {label}</span>'
                "</div>"
            )
        steps_html.append("</div></div>")
        st.markdown("".join(steps_html), unsafe_allow_html=True)

    with container.container():
        if collapsed:
            with st.expander(
                f"Pipeline Stages & Execution Details ({finished_count}/{total} stages)",
                expanded=False,
            ):
                _render_body()
        else:
            _render_body()


def _safe_link_html(title: str, url: str | None) -> str:
    """Render a safe HTML anchor tag that cannot be broken by brackets or special chars."""
    raw_url = str(url or "").strip()
    safe_url = raw_url if raw_url.startswith(("http://", "https://")) else "#"
    return (
        f'<a href="{html.escape(safe_url, quote=True)}" '
        f'target="_blank" rel="noopener noreferrer">{html.escape(title)}</a>'
    )


def _verdict_badge_class(verdict: str | None) -> str:
    if verdict == "SUPPORTED":
        return "verdict-supported"
    if verdict == "REFUTED":
        return "verdict-refuted"
    if verdict == "CONFLICTING EVIDENCE":
        return "verdict-conflicting"
    return "verdict-insufficient"


def render_verification_results(result: dict[str, Any]) -> None:
    """Render supporting/refuting evidence, source links, and technical diagnostics."""
    if result.get("status") == "no_claims_extracted":
        return

    st.markdown("### Verification Results & Evidence Details")

    claim_results = result.get("claim_results", [])
    total_claims = len(claim_results)

    for idx, cr in enumerate(claim_results, start=1):
        claim_title = cr.get("claim", f"Claim {idx}")
        if total_claims > 1:
            st.markdown(f"#### Claim {idx} of {total_claims}")
            st.markdown(f"> {claim_title}")

        if cr.get("status") == "error":
            continue

        report = cr.get("report") or {}
        explanation = report.get("explanation") or {}
        meta = report.get("explanation_metadata") or {}
        method = meta.get("generation_method", "Unknown")

        # Supporting and Refuting evidence
        verification_items = cr.get("verification_results") or []
        supporting = [
            v for v in verification_items if v.get("prediction") == "SUPPORTED"
        ]
        refuting = [
            v for v in verification_items if v.get("prediction") == "REFUTED"
        ]
        nei_items = [v for v in verification_items if v.get("prediction") == "NEI"]

        col_sup, col_ref = st.columns(2)
        with col_sup:
            st.markdown(f"#### Supporting Evidence ({len(supporting)})")
            _render_passage_list(
                supporting,
                "No supporting evidence found in retrieved sources.",
                include_scores=False,
            )
        with col_ref:
            st.markdown(f"#### Refuting Evidence ({len(refuting)})")
            _render_passage_list(
                refuting,
                "No refuting evidence found in retrieved sources.",
                include_scores=False,
            )

        # Clickable source links (deduplicated by URL)
        sources = report.get("sources") or []
        st.markdown("#### Sources")
        unique_sources: dict[str, dict[str, Any]] = {}
        for src in sources:
            url = src.get("url")
            if url and url not in unique_sources:
                unique_sources[url] = src
        if not unique_sources:
            st.caption("No sources retrieved.")
        else:
            for url, src in unique_sources.items():
                title = str(src.get("title") or "Untitled source")
                pub = html.escape(str(src.get("publisher") or "Unknown"))
                assess = html.escape(str(src.get("source_assessment") or "Unverified"))
                st.markdown(
                    f"- <strong>{_safe_link_html(title, url)}</strong> — {pub} ({assess})",
                    unsafe_allow_html=True,
                )

        # Important limitations
        limitations_text = ""
        if isinstance(explanation, dict):
            limitations_text = str(explanation.get("limitations") or "").strip()
        if not limitations_text:
            limitations_text = (
                "Distinct publisher domains do not establish independent editorial "
                "ownership or independent reporting, and evidence strength is assessed "
                "separately from the claim verdict."
            )
        st.markdown(
            f'<div class="iva-caveat"><strong>Important Limitations:</strong> '
            f"{html.escape(limitations_text)}</div>",
            unsafe_allow_html=True,
        )

        # Detailed technical diagnostics in an expandable section
        pub_summary = report.get("publisher_summary") or {}
        distinct_domains = pub_summary.get("distinct_publisher_domains", 0)
        total_articles = pub_summary.get("total_articles", 0)

        with st.expander("Technical Details & Model Diagnostics", expanded=False):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Input Type", result.get("input_type", "").upper())
            m2.metric("Language", result.get("language", "unknown"))
            m3.metric("Articles", total_articles)
            m4.metric("Distinct Domains", distinct_domains)

            if result.get("language") in {"hi", "hinglish"} and result.get(
                "normalized_text"
            ):
                st.markdown("**Normalized English Text:**")
                st.write(result["normalized_text"])

            claims = result.get("claims", [])
            if claims:
                st.markdown("**Extracted Factual Claims:**")
                for c_idx, c_text in enumerate(claims, start=1):
                    st.markdown(f"{c_idx}. {c_text}")

            val_status = meta.get("validation_status", "Unknown")
            val_errors = meta.get("validation_errors") or []
            st.markdown(
                f"**Explanation Generation:** `{method}` | **Validation:** `{val_status}`"
            )
            if val_errors:
                st.caption("Validation / Fallback Notes: " + "; ".join(val_errors))

            tab_sup, tab_ref, tab_nei, tab_src = st.tabs(
                [
                    f"Supporting NLI ({len(supporting)})",
                    f"Refuting NLI ({len(refuting)})",
                    f"NEI / Unclear ({len(nei_items)})",
                    f"Source Breakdown ({len(sources)})",
                ]
            )
            with tab_sup:
                _render_passage_list(
                    supporting, "No supporting passages.", include_scores=True
                )
            with tab_ref:
                _render_passage_list(
                    refuting, "No refuting passages.", include_scores=True
                )
            with tab_nei:
                _render_passage_list(
                    nei_items, "No NEI passages.", include_scores=True
                )
            with tab_src:
                if not sources:
                    st.caption("No sources retrieved.")
                for src in sources:
                    title = str(src.get("title") or "Untitled source")
                    url = src.get("url")
                    pub = html.escape(str(src.get("publisher") or "Unknown"))
                    assess = html.escape(
                        str(src.get("source_assessment") or "Unverified")
                    )
                    src_verdict = html.escape(str(src.get("verdict") or "NEI"))
                    mixed_note = " | Mixed" if src.get("is_mixed_source") else ""
                    st.markdown(
                        f"- <strong>{_safe_link_html(title, url)}</strong> — "
                        f"<code>{pub}</code> | NLI: <code>{src_verdict}</code> | "
                        f"Assessment: <code>{assess}</code>{mixed_note}",
                        unsafe_allow_html=True,
                    )


def _render_passage_list(
    items: list[dict[str, Any]],
    empty_msg: str,
    *,
    include_scores: bool = False,
) -> None:
    if not items:
        st.caption(empty_msg)
        return
    for item in items:
        title = html.escape(str(item.get("title") or "Untitled source"))
        url = html.escape(str(item.get("url") or "#"))
        passage = html.escape(str(item.get("passage") or ""))
        assessment = html.escape(str(item.get("source_assessment") or "Unverified"))

        meta_line = f"Source assessment: {assessment}"
        if include_scores:
            rel = item.get("relevance_score", "N/A")
            probs = item.get("probabilities")
            prob_str = ""
            if isinstance(probs, dict):
                prob_str = " | NLI: " + ", ".join(
                    f"{k}={v:.2f}" if isinstance(v, (int, float)) else f"{k}={v}"
                    for k, v in probs.items()
                )
            meta_line = f"Relevance: {rel}{prob_str} | {meta_line}"

        card_html = inspect.cleandoc(
            f"""
            <div class="iva-evidence-item">
            <div style="font-size:0.85rem; font-weight:600; margin-bottom:0.25rem;">
            <a href="{url}" target="_blank" rel="noopener noreferrer">{title}</a>
            </div>
            <div style="font-size:0.88rem; margin-bottom:0.35rem;">{passage}</div>
            <div style="font-size:0.76rem; color:#64748B;">{html.escape(meta_line)}</div>
            </div>
            """
        )
        st.markdown(card_html, unsafe_allow_html=True)
