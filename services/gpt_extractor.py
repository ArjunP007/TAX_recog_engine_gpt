from __future__ import annotations

import json
import logging
import time
from typing import Any, Protocol

from llm.prompts import (
    NON_RATE_LETTER_EXTRACTION_PROMPT,
    TAX_CLASSIFICATION_PROMPT,
    TAX_RATE_LETTER_EXTRACTION_PROMPT,
    TAX_EXTRACTION_VALIDATION_PROMPT,
)
from models.response_models import TaxField, TaxRecognitionOutput


logger = logging.getLogger(__name__)
PROMPT_VERSION = "v1.0"
CONFIDENCE_THRESHOLD = 0.7


class TextCompletionClient(Protocol):
    def complete_text(self, system_prompt: str, user_prompt: str) -> str | None:
        ...


def extract_tax_document(
    text: str,
    llm_client: TextCompletionClient | None,
) -> TaxRecognitionOutput | None:
    """Run classification, extraction, and a validation pass using GPT.

    Returns a `TaxRecognitionOutput` or `None` when the document is not tax-related.
    """
    if not llm_client:
        raise ValueError("GPT client is required for tax recognition.")
    if getattr(llm_client, "enabled", True) is False:
        raise ValueError("GPT client is not configured. Set OPENAI_API_KEY before running tax recognition.")

    # 1) Combined relevance + classification (single call)
    class_payload, raw_classification = _call_json_with_raw(
        llm_client, TAX_CLASSIFICATION_PROMPT, _document_prompt(text), "tax classification"
    )
    logger.debug("Raw classification response: %s", raw_classification)

    is_tax = class_payload.get("is_tax_document") is True
    if not is_tax:
        # preserve classification metadata in logs
        logger.info("Document classified as non-tax", extra={"raw_classification": raw_classification})
        return None

    # Document type and confidence
    document_type = (class_payload.get("document_type") or "").strip()
    confidence = class_payload.get("confidence")
    try:
        confidence = float(confidence)
    except Exception:
        confidence = 1.0

    meta = {
        "classification": document_type,
        "confidence": confidence,
        "prompt_version": PROMPT_VERSION,
        "raw_classification": raw_classification,
    }

    # If classification confidence is low, fallback to safe category
    if confidence < CONFIDENCE_THRESHOLD:
        logger.warning(
            "Low classification confidence (%.2f) — falling back to Other Tax Document",
            confidence,
            extra={"request_meta": meta},
        )
        document_type = "Other Tax Document"

    # 2) Extraction
    if document_type.lower() == "tax rate letter":
        system_prompt = TAX_RATE_LETTER_EXTRACTION_PROMPT
    else:
        # Tax Proof and Other Tax Document share the non-rate prompt
        system_prompt = NON_RATE_LETTER_EXTRACTION_PROMPT

    extraction_prompt = _extraction_prompt(text, class_payload)
    extraction_payload, raw_extraction = _call_json_with_raw(
        llm_client, system_prompt, extraction_prompt, "tax extraction"
    )
    logger.debug("Raw extraction response: %s", raw_extraction)

    if extraction_payload is None:
        raise ValueError("Tax extraction failed during tax extraction")

    # 2.a Early enforcement: clear Fields for non-rate-letter before building model
    if (extraction_payload.get("TaxFileType") or "").strip().lower() != "tax rate letter":
        extraction_payload["Fields"] = []

    # 2.b Prevent inference violations early: clear inferred values for disallowed fields
    _clear_inferred_fields(extraction_payload)

    # 3) Validation pass: ask GPT to review and correct the extraction
    validation_prompt = _validation_prompt(extraction_payload, text)
    validated_payload, raw_validation = _call_json_with_raw(
        llm_client, TAX_EXTRACTION_VALIDATION_PROMPT, validation_prompt, "tax extraction validation"
    )
    logger.debug("Raw validation response: %s", raw_validation)

    if validated_payload is None:
        raise ValueError("Tax extraction validation failed: GPT did not return valid JSON for validation step.")

    # Final enforcement: clear fields for non-rate-letter and remove inferred markers
    if (validated_payload.get("TaxFileType") or "").strip().lower() != "tax rate letter":
        validated_payload["Fields"] = []

    _clear_inferred_fields(validated_payload)

    # Log metadata for observability (not returned to callers)
    meta.update({"raw_extraction": raw_extraction, "raw_validation": raw_validation})
    logger.info("Extraction complete", extra={"meta": meta})

    return _output_from_payload(validated_payload)


def _call_json(
    llm_client: TextCompletionClient,
    system_prompt: str,
    user_prompt: str,
    step_name: str,
) -> dict[str, Any]:
    answer = llm_client.complete_text(system_prompt, user_prompt)
    payload = _parse_json_object(answer)
    if payload is None:
        raise ValueError(f"Tax extraction failed during {step_name}")
    return payload


def _call_json_with_raw(
    llm_client: TextCompletionClient,
    system_prompt: str,
    user_prompt: str,
    step_name: str,
) -> tuple[dict[str, Any], str]:
    """Call the LLM and return the parsed JSON payload plus the raw string response."""
    answer = llm_client.complete_text(system_prompt, user_prompt)
    raw = answer or ""
    payload = _parse_json_object(answer)
    if payload is None:
        raise ValueError(f"Tax extraction failed during {step_name}")
    return payload, raw


def _document_prompt(text: str) -> str:
    return f"OCR DOCUMENT TEXT:\n{text}"



def _extraction_prompt(text: str, classification: dict[str, Any]) -> str:
    return (
        f"PRIOR GPT CLASSIFICATION:\n{_json_dumps(classification)}\n\n"
        f"OCR DOCUMENT TEXT:\n{text}\n\nPrompt Version: {PROMPT_VERSION}"
    )


def _validation_prompt(extraction_payload: dict[str, Any], text: str) -> str:
    return (
        f"EXTRACTED JSON:\n{_json_dumps(extraction_payload)}\n\n"
        f"ORIGINAL DOCUMENT TEXT:\n{text}\n\n"
        f"Please review and return corrected JSON using the same schema."
    )


def _parse_json_object(value: str | None) -> dict[str, Any] | None:
    if not value:
        return None

    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        start = value.find("{")
        end = value.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None

        try:
            payload = json.loads(value[start : end + 1])
        except json.JSONDecodeError:
            return None

    return payload if isinstance(payload, dict) else None


def _output_from_payload(payload: dict[str, Any]) -> TaxRecognitionOutput:
    return TaxRecognitionOutput(
        State=_clean_string(payload.get("State")),
        TaxType=_clean_string(payload.get("TaxType")),
        TaxRate=_clean_string(payload.get("TaxRate")),
        TaxFileType=_clean_string(payload.get("TaxFileType")),
        TaxDepositFrequency=_clean_string(payload.get("TaxDepositFrequency")),
        TaxID=_clean_string(payload.get("TaxID")),
        Fields=_parse_fields(payload.get("Fields")),
    )


def _parse_fields(value: Any) -> list[TaxField]:
    if not isinstance(value, list):
        return []

    fields: list[TaxField] = []
    for item in value:
        if not isinstance(item, dict):
            continue

        name = _clean_string(item.get("Name"))
        field_value = _clean_string(item.get("Value"))
        if name and field_value:
            fields.append(TaxField(Name=name, Value=field_value))

    return fields


def _clear_inferred_fields(payload: dict[str, Any]) -> None:
    """Clear any fields that contain the '(Inferred)' marker for disallowed fields.

    This enforces the business rule that TaxRate, TaxID, and Fields values must not be inferred.
    """
    if not isinstance(payload, dict):
        return

    for key in ("TaxRate", "TaxID"):
        val = payload.get(key)
        if isinstance(val, str) and "(Inferred)" in val:
            logger.warning("Clearing inferred value for %s", key)
            payload[key] = ""

    fields = payload.get("Fields")
    if isinstance(fields, list):
        for item in fields:
            if not isinstance(item, dict):
                continue
            name = item.get("Name")
            value = item.get("Value")
            if isinstance(name, str) and "(Inferred)" in name:
                logger.warning("Clearing inferred field Name: %s", name)
                item["Name"] = ""
            if isinstance(value, str) and "(Inferred)" in value:
                logger.warning("Clearing inferred field Value: %s", value)
                item["Value"] = ""


def _clean_string(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().split())


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, indent=2)
