from __future__ import annotations

import argparse
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any

from services.recognition_engine import TaxRecognitionEngine


PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_DOCS_DIR = PROJECT_ROOT / "sample_docs"
COMPLEX_SAMPLE_NAME = "complex_tax_rate_letter.txt"
PLACEHOLDER_DOCUMENT_TEXTS = {"string", "<string>", "document text", "document_text"}


def load_sample_document(file_name: str) -> str:
    return (SAMPLE_DOCS_DIR / file_name).read_text(encoding="utf-8")


COMPLEX_TAX_RATE_LETTER_SAMPLE = load_sample_document(COMPLEX_SAMPLE_NAME)
SAMPLE_TAX_PROOF = "Tax Payment Confirmation: Payment received for period ending June 30, 2025."
APP_VERSION = "1.0.1"

engine = TaxRecognitionEngine()
logger = logging.getLogger(__name__)

try:
    from fastapi import Body, FastAPI, HTTPException, Response
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, ConfigDict, Field
except Exception:  # pragma: no cover - optional API dependency
    Body = None
    FastAPI = None
    HTTPException = None
    BaseModel = object
    ConfigDict = dict
    Field = None
    Response = None
    JSONResponse = None


if FastAPI:
    app = FastAPI(title="Tax Recognition Engine", version=APP_VERSION)

    class RecognitionRequest(BaseModel):
        model_config = ConfigDict(
            json_schema_extra={
                "examples": [
                    {"request_id": "abc123", "file_name": "MN_2025_RATE_NOTICE.pdf", "document_text": COMPLEX_TAX_RATE_LETTER_SAMPLE},
                    {"request_id": "proof-1", "file_name": "MN_PAYMENT_CONFIRMATION.pdf", "document_text": SAMPLE_TAX_PROOF},
                    {"document_text": "General office welcome letter with no tax content."},
                ]
            }
        )

        request_id: str | None = Field(None, description="Optional client-supplied request identifier.")
        file_name: str | None = Field(None, description="Optional original file name / path for context.")
        document_text: str = Field(..., min_length=1, description="Raw document text. Paste the full document text here, not the Swagger placeholder.")

    @app.get("/health")
    def health() -> JSONResponse:
        # Check OpenAI client connectivity if available
        openai_status = "unknown"
        try:
            client = getattr(engine, "llm_client", None)
            if client is None:
                openai_status = "unconfigured"
            else:
                openai_status = "connected" if getattr(client, "enabled", False) else "failed"
        except Exception:
            openai_status = "failed"

        status = "ok" if openai_status == "connected" or openai_status == "unconfigured" else "degraded"
        payload = {"status": status, "openai": openai_status}
        return JSONResponse(content=payload, headers={"X-App-Version": APP_VERSION})

    @app.get("/samples/complex-tax-rate-letter")
    def get_complex_tax_rate_letter_sample() -> JSONResponse:
        return JSONResponse(content={"document_text": COMPLEX_TAX_RATE_LETTER_SAMPLE}, headers={"X-App-Version": APP_VERSION})

    @app.get("/samples/tax-proof")
    def get_tax_proof_sample() -> JSONResponse:
        return JSONResponse(content={"document_text": SAMPLE_TAX_PROOF}, headers={"X-App-Version": APP_VERSION})

    @app.post("/recognize")
    def recognize(
        request: RecognitionRequest = Body(...),
    ) -> JSONResponse:
        # Assign or generate request id
        request_id = request.request_id or uuid.uuid4().hex

        # Reject swagger placeholder
        try:
            _reject_swagger_placeholder(request.document_text)
        except ValueError as exc:
            logger.exception("Invalid request payload: %s", request_id)
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        start = time.perf_counter()
        try:
            result = engine.recognize(request.document_text)
            elapsed_ms = int((time.perf_counter() - start) * 1000)

            if isinstance(result, dict) and result.get("is_tax_document") is False:
                payload = {
                    "success": False,
                    "message": "Not a tax document",
                    "request_id": request_id,
                    "processing_ms": elapsed_ms,
                }
                return JSONResponse(content=payload, headers={"X-App-Version": APP_VERSION})

            payload = {
                "success": True,
                "data": result,
                "request_id": request_id,
                "file_name": request.file_name,
                "processing_ms": elapsed_ms,
            }
            return JSONResponse(content=payload, headers={"X-App-Version": APP_VERSION})
        except ValueError as exc:
            logger.exception("Processing error (request=%s): %s", request_id, exc)
            raise HTTPException(status_code=422, detail=f"{str(exc)} (request_id={request_id})") from exc
        except Exception as exc:  # pragma: no cover - unexpected runtime errors
            logger.exception("Unexpected error (request=%s): %s", request_id, exc)
            raise HTTPException(status_code=500, detail=f"Internal server error (request_id={request_id})") from exc

    @app.post("/recognize/sample/complex-tax-rate-letter")
    def recognize_complex_tax_rate_letter_sample() -> JSONResponse:
        result = engine.recognize(COMPLEX_TAX_RATE_LETTER_SAMPLE)
        return JSONResponse(content={"success": True, "data": result, "request_id": "sample-complex"}, headers={"X-App-Version": APP_VERSION})
else:
    app = None


def _reject_swagger_placeholder(document_text: str) -> None:
    if document_text.strip().lower() in PLACEHOLDER_DOCUMENT_TEXTS:
        raise ValueError(
            "Swagger is still sending its placeholder value. Replace document_text with full document text, or use POST /recognize/sample/complex-tax-rate-letter to test the bundled complex sample."
        )


def recognize_text(document_text: str) -> dict:
    return engine.recognize(document_text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Recognize tax metadata from document text.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Raw document text to classify and extract.")
    source.add_argument("--file", type=Path, help="Path to a text file containing document text.")
    args = parser.parse_args()

    document_text = args.text if args.text is not None else args.file.read_text(encoding="utf-8")
    print(json.dumps(recognize_text(document_text), indent=2))


if __name__ == "__main__":
    main()
