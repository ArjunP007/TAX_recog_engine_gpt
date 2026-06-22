from __future__ import annotations

import json
from typing import Any, Protocol

from llm.prompts import (
    OTHER_TAX_DOCUMENT_EXTRACTION_PROMPT,
    TAX_CLASSIFICATION_PROMPT,
    TAX_RATE_LETTER_EXTRACTION_PROMPT,
    TAX_RELEVANCE_PROMPT,
)
from models.response_models import TaxField, TaxRecognitionOutput


class TextCompletionClient(Protocol):
    def complete_text(self, system_prompt: str, user_prompt: str) -> str | None:
        ...


def extract_tax_document(
    text: str,
    llm_client: TextCompletionClient | None,
) -> TaxRecognitionOutput | None:
    if not llm_client:
        raise ValueError("GPT client is required for tax recognition.")
    if getattr(llm_client, "enabled", True) is False:
        raise ValueError("GPT client is not configured. Set OPENAI_API_KEY before running tax recognition.")

    relevance = _call_json(llm_client, TAX_RELEVANCE_PROMPT, _document_prompt(text), "tax relevance")
    if relevance.get("is_tax_document") is not True:
        return None

    classification = _call_json(
        llm_client,
        TAX_CLASSIFICATION_PROMPT,
        _document_prompt(text),
        "tax classification",
    )
    is_tax_document = classification.get("is_tax_document") is True
    is_rate_letter = classification.get("is_rate_letter") is True
    
    # End flow if not a tax document
    if not is_tax_document:
        return None

    # Determine which extraction prompt to use
    if is_rate_letter:
        system_prompt = TAX_RATE_LETTER_EXTRACTION_PROMPT
    else:
        system_prompt = OTHER_TAX_DOCUMENT_EXTRACTION_PROMPT

    extraction = _call_json(
        llm_client,
        system_prompt,
        _extraction_prompt(text, classification),
        "tax extraction",
    )
    return _output_from_payload(extraction)


def _call_json(
    llm_client: TextCompletionClient,
    system_prompt: str,
    user_prompt: str,
    step_name: str,
) -> dict[str, Any]:
    answer = llm_client.complete_text(system_prompt, user_prompt)
    payload = _parse_json_object(answer)
    if payload is None:
        raise ValueError(f"GPT did not return valid JSON for {step_name}.")
    return payload


def _document_prompt(text: str) -> str:
    return f"OCR DOCUMENT TEXT:\n{text}"



def _extraction_prompt(text: str, classification: dict[str, Any]) -> str:
    return (
        f"PRIOR GPT CLASSIFICATION:\n{_json_dumps(classification)}\n\n"
        f"OCR DOCUMENT TEXT:\n{text}"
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


def _clean_string(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().split())


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, indent=2)
