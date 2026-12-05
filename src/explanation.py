"""Verified explanation generation, validation, and Python fallback.

Migrated from `Information_Verification_Input_Pipeline (1).ipynb`
(cells 251, 252, 253 ec=48, 255 ec=25, 256 ec=26).
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from src.qwen_service import QwenService

logger = logging.getLogger(__name__)

REQUIRED_KEYS: set[str] = {
    "summary",
    "supporting_evidence",
    "contradicting_evidence",
    "reasoning",
    "limitations",
    "conclusion",
}

OVERCONFIDENT_PHRASES: list[str] = [
    "strongly supports",
    "strongly proves",
    "conclusively confirms",
    "proves beyond doubt",
    "definitely true",
]


def build_explanation_prompt(explanation_context: dict[str, Any]) -> str:
    """Build the grounded Qwen explanation prompt from structured verification context."""
    evidence_strength = str(
        explanation_context.get("evidence_strength") or ""
    ).strip()
    evidence_summary = explanation_context.get("evidence_summary") or {}
    supporting_publishers = list(
        dict.fromkeys(
            str(article["publisher"])
            for article in evidence_summary.get("supporting_articles", [])
            if article.get("publisher")
        )
    )
    refuting_publishers = list(
        dict.fromkeys(
            str(article["publisher"])
            for article in evidence_summary.get("refuting_articles", [])
            if article.get("publisher")
        )
    )
    supporting_checklist = (
        ", ".join(supporting_publishers) if supporting_publishers else "None"
    )
    refuting_checklist = (
        ", ".join(refuting_publishers) if refuting_publishers else "None"
    )

    context_json = json.dumps(
        explanation_context,
        ensure_ascii=False,
        indent=2,
    )

    prompt = f"""
You are an evidence-based information verification assistant.

Your task is to explain the verification results to an ordinary user.

Use ONLY the information provided in the input data.

IMPORTANT RULES:

1. The supplied verdict is final. Never change it.
2. Do not introduce facts that are absent from the evidence.
3. Do not invent sources, quotations, statistics, or URLs.
4. Do not describe publishers as credible, reputable, or trustworthy
   unless the input explicitly establishes this.
5. Different publisher domains do not prove independent reporting.
6. Treat source assessments marked Unverified as unverified.
7. Do not interpret model predictions as absolute factual certainty.
8. Clearly distinguish the verdict from evidence strength, and
   explicitly state the supplied evidence_strength label (for example,
   "LOW" evidence strength) in "summary" or "limitations".
9. If contradicting evidence is absent, explicitly state that
   "no contradicting evidence was found in the retrieved material"
   in "contradicting_evidence".
10. Explain uncertainty without unnecessarily confusing the user.
11. Use clear, neutral, straightforward English.
12. In "supporting_evidence", explicitly cite every publisher name
    from supporting_articles verbatim (e.g., domain names exactly as
    provided). Never abbreviate, misspell, omit, or replace publisher names.
    Similarly, cite refuting_articles publishers verbatim in
    "contradicting_evidence".

13. In the reasoning section, explain specifically how the
    evidence matches or differs from the claim.

14. Do not merely say that sources provide similar information.
    Identify the relevant entities, actions, numbers and details.

15. Distinguish between lack of contradictory evidence and
    proof that a claim is absolutely true.


16. Never describe a proposed offer, negotiation or discussion
    as a finalized agreement unless the evidence explicitly says so.

17. Match the strength of your conclusion to the supplied
    evidence strength.

18. When evidence strength is LOW, avoid expressions such as
    "strongly proves", "conclusively confirms" or
    "strongly supports".

19. Distinguish between what sources report and what has
    been independently established.

20. Do not exaggerate the certainty of retrieved evidence.

RETURN ONLY VALID JSON.

Use exactly these keys:

{{
    "summary": "Short explanation of the verification result, including the verdict and exact evidence_strength label.",
    "supporting_evidence": "Explain what the supporting sources report.",
    "contradicting_evidence": "Explain any contradicting evidence.",
    "reasoning": "Explain how the available evidence relates to the claim.",
    "limitations": "Explain the exact evidence_strength label, source limitations and uncertainty.",
    "conclusion": "Give a concise overall interpretation without changing the verdict."
}}

Each value must be a readable string.

PUBLISHER CITATION CHECKLIST (do not omit Limited reliability or Unverified sources):
- Supporting publishers that MUST appear verbatim in "supporting_evidence": {supporting_checklist}
- Refuting publishers that MUST appear verbatim in "contradicting_evidence": {refuting_checklist}
- Evidence strength label that MUST appear verbatim in "summary" or "limitations": {evidence_strength or "Not specified"}

VERIFICATION DATA:

{context_json}
"""
    return prompt


def generate_qwen_explanation(
    explanation_context: dict[str, Any],
    qwen_service: QwenService,
) -> dict[str, str]:
    """Generate a JSON explanation via `QwenService` and parse the JSON object."""
    prompt = build_explanation_prompt(explanation_context)
    messages = [{"role": "user", "content": prompt}]

    response = qwen_service.generate_chat(messages, max_new_tokens=700).strip()

    match = re.search(r"\{.*\}", response, re.DOTALL)
    if not match:
        raise ValueError("Qwen did not return a valid JSON object.")

    return json.loads(match.group())


def validate_qwen_explanation(
    explanation: Any,
    context: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Validate Qwen's JSON explanation against grounding and confidence rules."""
    errors: list[str] = []

    # 1. Validate JSON structure
    if not isinstance(explanation, dict):
        return False, ["Output is not a JSON dictionary."]

    if set(explanation.keys()) != REQUIRED_KEYS:
        errors.append("Missing or unexpected JSON keys.")

    for key in REQUIRED_KEYS:
        value = explanation.get(key)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"Invalid or empty value: {key}")

    if errors:
        return False, errors

    full_text = " ".join(explanation.values()).lower()

    # 2. Validate contradicting evidence
    if not context["evidence_summary"]["refuting_articles"]:
        contradiction = explanation["contradicting_evidence"].lower()
        if not any(
            p in contradiction
            for p in [
                "no contradicting evidence",
                "no contradictory evidence",
                "none was found",
                "no opposing evidence",
            ]
        ):
            errors.append("Missing statement about absent contradicting evidence.")

    # 3. Validate evidence strength
    if context["evidence_strength"] == "LOW":
        if "low" not in full_text:
            errors.append("LOW evidence strength must be acknowledged.")

    # 4. Validate source assessments
    source_assessments = [
        article.get("source_assessment", "")
        for articles in context["evidence_summary"].values()
        for article in articles
    ]
    if any(s.lower() == "unverified" for s in source_assessments):
        if "unverified" not in full_text:
            errors.append("Unverified source status must be acknowledged.")

    # 5. Validate publisher independence
    independence = (
        context["publisher_summary"].get("independence_status", "").lower()
    )
    if "not established" in independence or not independence:
        positive_claims = [
            "independent reporting is established",
            "the sources are independent",
            "independent sources confirm",
            "independent reporting confirms",
        ]
        if any(p in full_text for p in positive_claims):
            errors.append("Unsupported independent-reporting claim.")

    # 6. Validate exact publisher attribution for supporting sources
    supporting_publishers = {
        article["publisher"].lower()
        for article in context["evidence_summary"].get("supporting_articles", [])
        if article.get("publisher")
    }
    allowed_publishers = {
        article["publisher"].lower()
        for articles in context["evidence_summary"].values()
        for article in articles
        if article.get("publisher")
    }

    supporting_text = explanation["supporting_evidence"].lower()
    for publisher in supporting_publishers:
        if publisher not in supporting_text:
            errors.append(
                f"Missing or incorrect publisher attribution: {publisher}"
            )

    # 7. Detect unknown publisher domains
    mentioned_domains = set(
        re.findall(r"\b[a-z0-9-]+(?:\.[a-z0-9-]+)+\b", supporting_text)
    )
    unknown_domains = mentioned_domains - allowed_publishers
    if unknown_domains:
        errors.append(
            f"Unrecognized publisher/domain references: {unknown_domains}"
        )

    # 8. Check for exaggerated confidence when evidence strength is LOW
    if context["evidence_strength"] == "LOW":
        for phrase in OVERCONFIDENT_PHRASES:
            if phrase in full_text:
                errors.append(f"Overconfident statement detected: {phrase}")

    return len(errors) == 0, errors


def generate_fallback_explanation(context: dict[str, Any]) -> dict[str, str]:
    """Build deterministic Python fallback explanation with the 6 fixed keys."""
    claim_text = str(context.get("claim") or "").strip()
    evidence = context["evidence_summary"]
    supporting = evidence["supporting_articles"]
    refuting = evidence["refuting_articles"]
    insufficient = evidence.get("insufficient_articles", [])

    def _format_entries(entries: list[dict[str, Any]]) -> str:
        return "\n".join(
            f"- {article['publisher']} ({article.get('source_assessment', 'Unverified')}): {article['passage']}"
            for article in entries
        )

    supporting_text = (
        "The retrieved supporting sources report:\n" + _format_entries(supporting)
        if supporting
        else "No supporting evidence was retrieved."
    )

    contradicting_text = (
        _format_entries(refuting)
        if refuting
        else "No contradicting evidence was found in the retrieved material."
    )

    verdict = context["verdict"]
    strength = context["evidence_strength"]
    n_sup = len(supporting)
    n_ref = len(refuting)

    sup_pubs = ", ".join(dict.fromkeys(str(a["publisher"]) for a in supporting if a.get("publisher")))
    ref_pubs = ", ".join(dict.fromkeys(str(a["publisher"]) for a in refuting if a.get("publisher")))

    if verdict == "CONFLICTING EVIDENCE":
        summary_detail = (
            f"Supporting sources ({sup_pubs or 'none'}) and refuting sources "
            f"({ref_pubs or 'none'}) conflict."
        )
        reasoning_detail = (
            f"For the claim \"{claim_text}\", passages from {sup_pubs} align with the claim, "
            f"while passages from {ref_pubs} contradict it, resulting in a CONFLICTING EVIDENCE verdict."
        )
    elif verdict == "REFUTED":
        summary_detail = f"Refuting sources ({ref_pubs}) contradict the claim."
        reasoning_detail = (
            f"For the claim \"{claim_text}\", retrieved passages from {ref_pubs} contradict "
            f"the assertion (for example: \"{refuting[0]['passage']}\"), with no reliable supporting publishers."
        )
    elif verdict == "SUPPORTED":
        summary_detail = f"Supporting sources ({sup_pubs}) align with the claim."
        reasoning_detail = (
            f"For the claim \"{claim_text}\", retrieved passages from {sup_pubs} align with "
            f"the assertion (for example: \"{supporting[0]['passage']}\"), with no contradicting publishers."
        )
    else:
        if refuting and not supporting:
            summary_detail = (
                f"Retrieved passages from {ref_pubs} contradict the claim, "
                "but lack sufficient higher-authority corroboration for a definitive verdict."
            )
            reasoning_detail = (
                f"For the claim \"{claim_text}\", {n_ref} refuting source entry(ies) ({ref_pubs}) "
                f"contradict the claim (for example: \"{refuting[0]['passage']}\"), "
                "but the retrieved set lacks corroboration from at least one higher-authority candidate "
                "across two reliable domains, so the verdict remains INSUFFICIENT EVIDENCE."
            )
        elif supporting and not refuting:
            summary_detail = (
                f"Retrieved passages from {sup_pubs} align with the claim, "
                "but lack sufficient higher-authority corroboration for a definitive verdict."
            )
            reasoning_detail = (
                f"For the claim \"{claim_text}\", {n_sup} supporting source entry(ies) ({sup_pubs}) "
                "align with the claim, but lack higher-authority corroboration across two reliable "
                "domains, so the verdict remains INSUFFICIENT EVIDENCE."
            )
        else:
            summary_detail = (
                f"Retrieved material ({len(insufficient)} neutral/unclear entry(ies)) "
                "did not establish or refute the claim."
            )
            reasoning_detail = (
                f"For the claim \"{claim_text}\", the retrieved material ({n_sup} supporting, "
                f"{n_ref} refuting, {len(insufficient)} neutral/unclear) did not provide consistent, "
                "reliable corroboration across distinct publisher domains, so the verdict is INSUFFICIENT EVIDENCE."
            )

    limitations_text = " ".join(context.get("limitations") or []).strip()
    if not limitations_text:
        limitations_text = (
            f"Evidence strength is {strength}; retrieved sources may have unverified or "
            "limited reliability and do not establish independent reporting."
        )

    return {
        "summary": (
            f"The claim \"{claim_text}\" received a {verdict} verdict with {strength} "
            f"evidence strength. {summary_detail}"
        ),
        "supporting_evidence": supporting_text,
        "contradicting_evidence": contradicting_text,
        "reasoning": reasoning_detail,
        "limitations": limitations_text,
        "conclusion": (
            f"The final verification verdict for \"{claim_text}\" is {verdict} "
            f"(evidence strength: {strength}). This result reflects only the retrieved "
            "evidence and its source-reliability limitations."
        ),
    }


def create_verified_explanation(
    context: dict[str, Any],
    qwen_service: QwenService | None = None,
) -> dict[str, Any]:
    """Generate and validate a Qwen explanation, falling back to Python on failure."""
    errors: list[str] = []

    if qwen_service is not None:
        try:
            qwen_explanation = generate_qwen_explanation(context, qwen_service)
            is_valid, errors = validate_qwen_explanation(
                qwen_explanation, context
            )
            if is_valid:
                return {
                    "explanation": qwen_explanation,
                    "generation_method": "Qwen",
                    "validation_status": "Passed",
                    "validation_errors": [],
                }
            logger.warning("Qwen validation failed: %s", errors)
        except Exception as exc:
            logger.warning("Qwen generation failed: %s", exc)
            errors = [f"Qwen generation failed: {exc}"]

    fallback = generate_fallback_explanation(context)
    return {
        "explanation": fallback,
        "generation_method": "Python Fallback",
        "validation_status": "Fallback",
        "validation_errors": errors,
    }
