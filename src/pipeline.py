"""End-to-end verification pipeline orchestration.

Connects Stages 2-7 in sequence:
1. Input processing (`process_input`)
2. Language detection & normalization (`normalize_language`)
3. Factual claim extraction (`extract_claims_list`)
4. Tavily evidence retrieval (`retrieve_evidence`)
5. Deduplication, passage splitting, semantic ranking, filtering (`evidence_ranker`)
6. Heuristic source assessment (`assess_source_credibility`)
7. Local DeBERTa NLI verification (`DebertaVerifier.verify`, evidence-first)
8. Evidence aggregation & strength assessment (`generate_final_verification_result`)
9. Evidence package & explanation context (`build_evidence_package`, `build_explanation_context`)
10. Grounded Qwen explanation with Python fallback (`create_verified_explanation`)
11. Final verification report (`build_verification_report`)
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from src.aggregation import generate_final_verification_result
from src.claim_extractor import extract_claims_list
from src.config import get_settings
from src.evidence_ranker import (
    PassageRanker,
    deduplicate_passages,
    filter_candidate_passages,
    filter_duplicate_evidence,
    select_relevant_evidence,
    split_into_passages,
)
from src.evidence_retriever import TavilyEvidenceClient, retrieve_evidence
from src.explanation import create_verified_explanation
from src.input_processor import process_input
from src.language_processor import normalize_language
from src.qwen_service import HttpQwenService, QwenService
from src.report_builder import (
    build_evidence_package,
    build_explanation_context,
    build_verification_report,
)
from src.source_assessment import assess_source_credibility
from src.verifier import DebertaVerifier, HttpDebertaVerifier

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[dict[str, Any]], None]

PIPELINE_STAGES: list[tuple[str, str]] = [
    ("input_processing", "Input Processing"),
    ("language_normalization", "Language Detection & Normalization"),
    ("claim_extraction", "Claim Extraction"),
    ("evidence_retrieval", "Evidence Retrieval"),
    ("evidence_ranking", "Evidence Ranking & Relevance Analysis"),
    ("deberta_verification", "DeBERTa Claim Verification"),
    ("evidence_aggregation", "Evidence Aggregation"),
    ("evidence_strength", "Evidence Strength Assessment"),
    ("explanation_generation", "Explanation Generation"),
    ("report_generation", "Final Report Generation"),
]

_STAGE_INDEX: dict[str, tuple[int, str]] = {
    stage_id: (idx, label)
    for idx, (stage_id, label) in enumerate(PIPELINE_STAGES, start=1)
}


def _emit_progress(
    callback: ProgressCallback | None,
    stage_id: str,
    status: str,
    *,
    claim_index: int | None = None,
    total_claims: int | None = None,
    detail: str = "",
) -> None:
    if callback is None:
        return
    stage_index, label = _STAGE_INDEX[stage_id]
    callback(
        {
            "stage_id": stage_id,
            "stage_index": stage_index,
            "total_stages": len(PIPELINE_STAGES),
            "label": label,
            "status": status,
            "claim_index": claim_index,
            "total_claims": total_claims,
            "detail": detail,
        }
    )


def _resolve_qwen_service(qwen_service: QwenService | None) -> QwenService:
    if qwen_service is not None:
        return qwen_service
    api_url = get_settings().qwen_api_url
    if not api_url:
        raise ValueError(
            "QwenService is required (set QWEN_API_URL in .env or inject a QwenService)."
        )
    return HttpQwenService(api_url)


def _resolve_deberta_verifier(
    deberta_verifier: DebertaVerifier | HttpDebertaVerifier | None,
) -> DebertaVerifier | HttpDebertaVerifier:
    if deberta_verifier is not None:
        return deberta_verifier
    settings = get_settings()
    if settings.deberta_api_url:
        return HttpDebertaVerifier(
            api_url=settings.deberta_api_url,
            api_key=settings.deberta_api_key or settings.qwen_api_key,
        )
    return DebertaVerifier(device="cpu")


def _verify_single_claim(
    claim: str,
    *,
    qwen_service: QwenService,
    tavily_client: TavilyEvidenceClient | Any,
    passage_ranker: PassageRanker,
    deberta_verifier: DebertaVerifier | HttpDebertaVerifier,
    max_results: int,
    max_sources: int,
    min_similarity: float,
    max_passages: int,
    progress_callback: ProgressCallback | None = None,
    claim_index: int | None = None,
    total_claims: int | None = None,
) -> dict[str, Any]:
    """Run retrieval, ranking, NLI, aggregation, and explanation for one claim."""
    active_stage = "evidence_retrieval"
    try:
        # 4. Evidence retrieval
        _emit_progress(
            progress_callback,
            active_stage,
            "in_progress",
            claim_index=claim_index,
            total_claims=total_claims,
            detail="Searching web evidence via Tavily...",
        )
        raw_evidence = retrieve_evidence(
            claim,
            max_results=max_results,
            tavily_client=tavily_client,
        )
        _emit_progress(
            progress_callback,
            active_stage,
            "completed",
            claim_index=claim_index,
            total_claims=total_claims,
            detail=f"Retrieved {len(raw_evidence)} raw result(s).",
        )

        # 5 & 6. Deduplicate, assess source credibility, split & rank passages
        active_stage = "evidence_ranking"
        _emit_progress(
            progress_callback,
            active_stage,
            "in_progress",
            claim_index=claim_index,
            total_claims=total_claims,
            detail="Filtering duplicates, assessing sources, and ranking passages...",
        )
        unique_evidence = filter_duplicate_evidence(
            raw_evidence, max_sources=max_sources
        )
        enriched_evidence: list[dict[str, Any]] = []
        for item in unique_evidence:
            assessment = assess_source_credibility(item.get("url"))
            enriched = item.copy()
            enriched["source_type"] = assessment["source_type"]
            enriched["source_assessment"] = assessment["assessment"]
            enriched["source_reason"] = assessment["reason"]
            enriched_evidence.append(enriched)

        passages = split_into_passages(enriched_evidence)
        candidate_passages = filter_candidate_passages(passages, claim)
        if candidate_passages:
            scored_passages = passage_ranker.score(claim, candidate_passages)
            selected_passages = select_relevant_evidence(
                scored_passages,
                claim,
                min_similarity=min_similarity,
                max_passages=len(scored_passages),
            )
            selected_passages = deduplicate_passages(selected_passages)[:max_passages]
        else:
            selected_passages = []
        _emit_progress(
            progress_callback,
            active_stage,
            "completed",
            claim_index=claim_index,
            total_claims=total_claims,
            detail=f"Selected {len(selected_passages)} relevant passage(s).",
        )

        # 6 (pipeline stage 6). DeBERTa NLI inference (evidence-first, claim-second)
        active_stage = "deberta_verification"
        _emit_progress(
            progress_callback,
            active_stage,
            "in_progress",
            claim_index=claim_index,
            total_claims=total_claims,
            detail=f"Verifying {len(selected_passages)} passage(s) with DeBERTa...",
        )
        verification_results: list[dict[str, Any]] = []
        if selected_passages:
            verify_batch_fn = getattr(deberta_verifier, "verify_batch", None)
            if callable(verify_batch_fn):
                batch_pairs = [
                    (claim, item["passage"]) for item in selected_passages
                ]
                predictions = verify_batch_fn(batch_pairs)
            else:
                predictions = [
                    deberta_verifier.verify(claim, item["passage"])
                    for item in selected_passages
                ]
            for item, (prediction, probabilities) in zip(
                selected_passages, predictions
            ):
                verified_item = item.copy()
                verified_item["prediction"] = prediction
                verified_item["probabilities"] = probabilities
                verification_results.append(verified_item)
        _emit_progress(
            progress_callback,
            active_stage,
            "completed",
            claim_index=claim_index,
            total_claims=total_claims,
            detail=f"Completed {len(verification_results)} NLI prediction(s).",
        )

        # 7 & 8. Evidence aggregation and strength assessment (reusing single call)
        active_stage = "evidence_aggregation"
        _emit_progress(
            progress_callback,
            active_stage,
            "in_progress",
            claim_index=claim_index,
            total_claims=total_claims,
            detail="Aggregating article and publisher-domain verdicts...",
        )
        final_verification = generate_final_verification_result(verification_results)
        _emit_progress(
            progress_callback,
            active_stage,
            "completed",
            claim_index=claim_index,
            total_claims=total_claims,
            detail=f"Verdict: {final_verification['final_verdict']}",
        )

        active_stage = "evidence_strength"
        _emit_progress(
            progress_callback,
            active_stage,
            "in_progress",
            claim_index=claim_index,
            total_claims=total_claims,
            detail="Evaluating heuristic evidence strength...",
        )
        _emit_progress(
            progress_callback,
            active_stage,
            "completed",
            claim_index=claim_index,
            total_claims=total_claims,
            detail=f"Strength: {final_verification['evidence_strength']}",
        )

        # 9. Evidence package, explanation context & grounded explanation
        active_stage = "explanation_generation"
        _emit_progress(
            progress_callback,
            active_stage,
            "in_progress",
            claim_index=claim_index,
            total_claims=total_claims,
            detail="Generating grounded explanation...",
        )
        evidence_package = build_evidence_package(
            claim, verification_results, final_verification
        )
        preliminary_report = build_verification_report(evidence_package)
        explanation_context = build_explanation_context(preliminary_report)
        explanation_result = create_verified_explanation(
            explanation_context, qwen_service=qwen_service
        )
        _emit_progress(
            progress_callback,
            active_stage,
            "completed",
            claim_index=claim_index,
            total_claims=total_claims,
            detail=f"Method: {explanation_result['generation_method']}",
        )

        # 10. Final verification report
        active_stage = "report_generation"
        _emit_progress(
            progress_callback,
            active_stage,
            "in_progress",
            claim_index=claim_index,
            total_claims=total_claims,
            detail="Building final verification report...",
        )
        final_report = build_verification_report(
            evidence_package, explanation=explanation_result["explanation"]
        )
        final_report["explanation_metadata"] = {
            "generation_method": explanation_result["generation_method"],
            "validation_status": explanation_result["validation_status"],
            "validation_errors": explanation_result["validation_errors"],
        }
        _emit_progress(
            progress_callback,
            active_stage,
            "completed",
            claim_index=claim_index,
            total_claims=total_claims,
            detail="Report ready.",
        )
    except Exception as exc:
        _emit_progress(
            progress_callback,
            active_stage,
            "failed",
            claim_index=claim_index,
            total_claims=total_claims,
            detail=str(exc),
        )
        raise

    return {
        "claim": claim,
        "status": "verified",
        "verdict": final_verification["final_verdict"],
        "evidence_strength": final_verification["evidence_strength"],
        "retrieved_evidence": raw_evidence,
        "selected_passages": selected_passages,
        "verification_results": verification_results,
        "aggregation": final_verification,
        "report": final_report,
    }


def verify_input(
    input_type: str,
    value: Any,
    *,
    qwen_service: QwenService | None = None,
    tavily_client: Any | None = None,
    passage_ranker: PassageRanker | None = None,
    deberta_verifier: DebertaVerifier | HttpDebertaVerifier | None = None,
    max_results: int = 8,
    max_sources: int = 5,
    min_similarity: float = 0.40,
    max_passages: int = 20,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Execute the end-to-end verification pipeline for text, URL, or image input."""
    resolved_qwen = _resolve_qwen_service(qwen_service)
    resolved_tavily = (
        tavily_client
        if tavily_client is not None
        else TavilyEvidenceClient()
    )
    resolved_ranker = (
        passage_ranker if passage_ranker is not None else PassageRanker()
    )
    resolved_verifier = _resolve_deberta_verifier(deberta_verifier)

    # 1. Input processing
    _emit_progress(
        progress_callback,
        "input_processing",
        "in_progress",
        detail=f"Processing {input_type} input...",
    )
    try:
        processed_data = process_input(input_type, value)
    except Exception as exc:
        _emit_progress(
            progress_callback, "input_processing", "failed", detail=str(exc)
        )
        raise
    _emit_progress(
        progress_callback,
        "input_processing",
        "completed",
        detail=f"Extracted {len(processed_data['cleaned_text'])} character(s).",
    )

    # 2. Language detection and normalization
    _emit_progress(
        progress_callback,
        "language_normalization",
        "in_progress",
        detail="Detecting language and normalizing text...",
    )
    try:
        language_data = normalize_language(
            processed_data["cleaned_text"], qwen_service=resolved_qwen
        )
    except Exception as exc:
        _emit_progress(
            progress_callback, "language_normalization", "failed", detail=str(exc)
        )
        raise
    _emit_progress(
        progress_callback,
        "language_normalization",
        "completed",
        detail=f"Detected language: {language_data['language']}",
    )

    # 3. Factual claim extraction
    _emit_progress(
        progress_callback,
        "claim_extraction",
        "in_progress",
        detail="Extracting verifiable factual claims...",
    )
    try:
        claims = extract_claims_list(
            language_data["normalized_text"], qwen_service=resolved_qwen
        )
    except Exception as exc:
        _emit_progress(
            progress_callback, "claim_extraction", "failed", detail=str(exc)
        )
        raise
    _emit_progress(
        progress_callback,
        "claim_extraction",
        "completed",
        detail=f"Extracted {len(claims)} claim(s).",
    )

    result: dict[str, Any] = {
        "input_type": processed_data["input_type"],
        "original_text": processed_data["original_text"],
        "cleaned_text": processed_data["cleaned_text"],
        "language": language_data["language"],
        "normalized_text": language_data["normalized_text"],
        "claims": claims,
        "claim_results": [],
        "status": "completed",
    }
    if "source_url" in processed_data:
        result["source_url"] = processed_data["source_url"]
    if "source_image" in processed_data:
        result["source_image"] = processed_data["source_image"]

    if not claims:
        result["status"] = "no_claims_extracted"
        for stage_id, _ in PIPELINE_STAGES[3:]:
            _emit_progress(
                progress_callback,
                stage_id,
                "skipped",
                detail="Skipped because no factual claims were extracted.",
            )
        return result

    has_error = False
    total_claims = len(claims)
    for idx, claim in enumerate(claims, start=1):
        try:
            claim_output = _verify_single_claim(
                claim,
                qwen_service=resolved_qwen,
                tavily_client=resolved_tavily,
                passage_ranker=resolved_ranker,
                deberta_verifier=resolved_verifier,
                max_results=max_results,
                max_sources=max_sources,
                min_similarity=min_similarity,
                max_passages=max_passages,
                progress_callback=progress_callback,
                claim_index=idx,
                total_claims=total_claims,
            )
            result["claim_results"].append(claim_output)
        except Exception as exc:
            logger.exception("Verification failed for claim: %s", claim)
            has_error = True
            result["claim_results"].append(
                {
                    "claim": claim,
                    "status": "error",
                    "error": str(exc),
                    "verdict": None,
                    "evidence_strength": None,
                    "report": None,
                }
            )

    if has_error:
        result["status"] = "partial_failure"

    return result
