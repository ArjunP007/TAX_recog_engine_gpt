from __future__ import annotations

import argparse
import json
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
engine = TaxRecognitionEngine()

try:
    from fastapi import Body, FastAPI, HTTPException
    from pydantic import BaseModel, ConfigDict, Field
except Exception:  # pragma: no cover - optional API dependency
    Body = None
    FastAPI = None
    HTTPException = None
    BaseModel = object
    ConfigDict = dict
    Field = None


if FastAPI:
    app = FastAPI(title="Tax Recognition Engine", version="1.0.0")

    class RecognitionRequest(BaseModel):
        model_config = ConfigDict(
            json_schema_extra={
                "examples": [
                    {
                        "document_text": COMPLEX_TAX_RATE_LETTER_SAMPLE,
                    }
                ]
            }
        )

        document_text: str = Field(
            ...,
            min_length=1,
            description="Raw document text. Paste the full document text here, not the Swagger placeholder.",
            examples=[COMPLEX_TAX_RATE_LETTER_SAMPLE],
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/samples/complex-tax-rate-letter")
    def get_complex_tax_rate_letter_sample() -> dict[str, str]:
        return {"document_text": COMPLEX_TAX_RATE_LETTER_SAMPLE}

    @app.post("/recognize")
    def recognize(
        request: RecognitionRequest = Body(
            ...,
            openapi_examples={
                "complex_tax_rate_letter": {
                    "summary": "Complex SUI Tax Rate Letter",
                    "description": "Use this example to test state, tax type, tax rate, TaxID, frequency, file type, and dynamic fields.",
                    "value": {"document_text": COMPLEX_TAX_RATE_LETTER_SAMPLE},
                },
                "non_tax_document": {
                    "summary": "Non-tax document",
                    "value": {"document_text": "General office welcome letter with no tax content."},
                },
            },
        ),
    ) -> dict[str, Any]:
        try:
            _reject_swagger_placeholder(request.document_text)
            return engine.recognize(request.document_text)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/recognize/sample/complex-tax-rate-letter")
    def recognize_complex_tax_rate_letter_sample() -> dict[str, Any]:
        return engine.recognize(COMPLEX_TAX_RATE_LETTER_SAMPLE)
else:
    app = None


def _reject_swagger_placeholder(document_text: str) -> None:
    if document_text.strip().lower() in PLACEHOLDER_DOCUMENT_TEXTS:
        raise ValueError(
            "Swagger is still sending its placeholder value. Replace document_text with full document text, "
            "or use POST /recognize/sample/complex-tax-rate-letter to test the bundled complex sample."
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
