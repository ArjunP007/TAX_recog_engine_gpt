from __future__ import annotations

from typing import Protocol

from llm.openai_client import OpenAIClient
from services.gpt_extractor import extract_tax_document
from services.json_builder import build_not_tax_response, build_tax_response


class TextCompletionClient(Protocol):
    def complete_text(self, system_prompt: str, user_prompt: str) -> str | None:
        ...


class TaxRecognitionEngine:
    def __init__(self, llm_client: TextCompletionClient | None = None) -> None:
        self.llm_client = llm_client if llm_client is not None else OpenAIClient()

    def process_document(self, document_text: str) -> dict:
        return self.recognize(document_text)

    def recognize(self, document_text: str) -> dict:
        text = document_text or ""
        if not text.strip():
            return build_not_tax_response()

        gpt_output = extract_tax_document(text, self.llm_client)
        if not gpt_output:
            return build_not_tax_response()

        return build_tax_response(gpt_output)
