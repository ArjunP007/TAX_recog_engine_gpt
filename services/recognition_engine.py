from __future__ import annotations

import logging
import time
import uuid
from typing import Callable, Optional, Protocol

from llm.openai_client import OpenAIClient
from services.gpt_extractor import extract_tax_document
from services.json_builder import build_not_tax_response, build_tax_response


class TextCompletionClient(Protocol):
    def complete_text(self, system_prompt: str, user_prompt: str) -> str | None:
        ...


class TaxRecognitionEngine:
    """Orchestrates tax recognition steps. Thin controller — no business logic here.

    Improvements added:
    - Structured logging with request context
    - Timing of key stages
    - Simple retry wrapper around GPT extraction for transient failures
    - Hooks for future validation passes
    """

    def __init__(
        self,
        llm_client: TextCompletionClient | None = None,
        post_validation_hook: Optional[Callable[[object], None]] = None,
    ) -> None:
        self.llm_client = llm_client if llm_client is not None else OpenAIClient()
        self.post_validation_hook = post_validation_hook
        self.logger = logging.getLogger(__name__)

    def process_document(self, document_text: str) -> dict:
        """Backward-compatible alias kept for integration tests and callers."""
        return self.recognize(document_text)

    def recognize(self, document_text: str, request_id: str | None = None, file_name: str | None = None) -> dict:
        """Main entry point for document recognition.

        Args:
            document_text: raw OCR text
            request_id: optional client-supplied id; generated when missing
            file_name: optional filename to provide extra context

        Returns the same payload shape as before (either build_not_tax_response dict or build_tax_response dict).
        """
        req_id = request_id or uuid.uuid4().hex
        text = document_text or ""

        self.logger.info("Start recognition", extra={"request_id": req_id, "file_name": file_name})

        if not text.strip():
            self.logger.info("Empty document_text — short-circuiting as non-tax", extra={"request_id": req_id})
            return build_not_tax_response()

        # Extraction with simple retry for transient errors
        extraction_start = time.perf_counter()
        try:
            self.logger.info("Running extraction", extra={"request_id": req_id})
            gpt_output = self._extract_with_retry(text, req_id)
            extraction_duration_ms = int((time.perf_counter() - extraction_start) * 1000)
            self.logger.info(
                "Extraction completed",
                extra={"request_id": req_id, "extraction_ms": extraction_duration_ms},
            )
        except ValueError:
            # Pass through validation-like errors from extractor
            self.logger.exception("Extraction failed with ValueError", extra={"request_id": req_id})
            raise
        except Exception:
            self.logger.exception("Extraction failed unexpectedly", extra={"request_id": req_id})
            raise

        if not gpt_output:
            self.logger.info("Document classified as non-tax", extra={"request_id": req_id})
            return build_not_tax_response()

        # Validation and build
        validate_start = time.perf_counter()
        try:
            self.logger.info("Running validation and response build", extra={"request_id": req_id})
            result = build_tax_response(gpt_output)

            # Hook for future validation passes (e.g., GPT-based validation)
            if self.post_validation_hook:
                try:
                    self.post_validation_hook(gpt_output)
                except Exception:
                    self.logger.exception("Post-validation hook failed", extra={"request_id": req_id})

            validate_duration_ms = int((time.perf_counter() - validate_start) * 1000)
            self.logger.info(
                "Validation and build completed",
                extra={"request_id": req_id, "validation_ms": validate_duration_ms},
            )
            total_ms = int((time.perf_counter() - extraction_start) * 1000)
            self.logger.info("Recognition completed", extra={"request_id": req_id, "processing_ms": total_ms})
            return result
        except Exception:
            self.logger.exception("Validation or response build failed", extra={"request_id": req_id})
            raise

    def _extract_with_retry(self, text: str, request_id: str) -> object | None:
        """Call the GPT extractor with one retry for transient failures.

        ValueError from the extractor is considered non-transient and will not be retried.
        """
        try:
            return extract_tax_document(text, self.llm_client)
        except ValueError:
            # Validation and structured errors from extractor — do not retry
            raise
        except Exception:
            self.logger.warning("Transient extraction error — retrying once", extra={"request_id": request_id})
            try:
                return extract_tax_document(text, self.llm_client)
            except Exception:
                self.logger.exception("Retry of extraction failed", extra={"request_id": request_id})
                raise
