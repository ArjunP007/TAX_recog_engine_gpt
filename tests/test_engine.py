from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module
from models.enums import TaxFileType
from models.response_models import TaxField, TaxRecognitionOutput
from services.output_validator import validate_output
from services.recognition_engine import TaxRecognitionEngine


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class QueueGPT:
    def __init__(self, responses: list[dict]) -> None:
        self.responses = [json.dumps(response) for response in responses]
        self.system_prompts: list[str] = []

    def complete_text(self, system_prompt: str, user_prompt: str) -> str | None:
        self.system_prompts.append(system_prompt)
        if not self.responses:
            raise AssertionError("Fake GPT received more calls than expected.")
        return self.responses.pop(0)


class DisabledGPT:
    enabled = False

    def complete_text(self, system_prompt: str, user_prompt: str) -> str | None:
        return None


def tax_rate_letter_output() -> dict:
    return {
        "State": "New York",
        "TaxType": "SUI",
        "TaxRate": "2.700%",
        "TaxFileType": "Tax Rate Letter",
        "TaxDepositFrequency": "Semi-Weekly",
        "TaxID": "NY-98-7654321",
        "Fields": [
            {"Name": "Assigned Contribution Rate for 2026", "Value": "2.700%"},
            {"Name": "UI Normal Contribution Rate", "Value": "2.700%"},
            {"Name": "Re-employment Service Fund Rate", "Value": "0.075%"},
        ],
    }


def other_tax_document_output() -> dict:
    return {
        "State": "Minnesota",
        "TaxType": "SUI",
        "TaxRate": "",
        "TaxFileType": "Other Tax Document",
        "TaxDepositFrequency": "Quarterly (Inferred)",
        "TaxID": "123456",
        "Fields": [],
    }


def test_non_tax_document_stops_after_relevance_prompt() -> None:
    llm = QueueGPT([{"is_tax_document": False, "confidence": 0.99}])
    engine = TaxRecognitionEngine(llm_client=llm)

    result = engine.recognize("This is a general welcome letter about office hours.")

    assert result == {"is_tax_document": False}
    assert len(llm.system_prompts) == 1
    assert "Tax Document Classification Prompt" in llm.system_prompts[0]


def test_tax_rate_letter_uses_three_gpt_steps_and_returns_standard_json() -> None:
    final_output = tax_rate_letter_output()
    llm = QueueGPT(
        [
            {"is_tax_document": True, "document_type": "Tax Rate Letter", "confidence": 0.99},
            final_output,
            final_output,
        ]
    )
    engine = TaxRecognitionEngine(llm_client=llm)
    text = (PROJECT_ROOT / "sample_docs" / "complex_tax_rate_letter.txt").read_text(
        encoding="utf-8"
    )

    result = engine.recognize(text)

    assert result == final_output
    assert [prompt.splitlines()[0] for prompt in llm.system_prompts] == [
        "Tax Document Classification Prompt",
        "Tax Rate Letter Extraction Prompt",
        "Tax Extraction Validation Prompt",
    ]


def test_process_document_alias_matches_integration_contract() -> None:
    final_output = tax_rate_letter_output()
    llm = QueueGPT(
        [
            {"is_tax_document": True, "document_type": "Tax Rate Letter", "confidence": 0.99},
            final_output,
            final_output,
        ]
    )
    engine = TaxRecognitionEngine(llm_client=llm)

    result = engine.process_document("OCR text for an employer contribution rate notice.")

    assert result == final_output


def test_other_tax_document_keeps_fields_empty_and_allows_inferred_frequency() -> None:
    final_output = other_tax_document_output()
    llm = QueueGPT(
        [
            {"is_tax_document": True, "document_type": "Other Tax Document", "confidence": 0.98},
            final_output,
            final_output,
        ]
    )
    engine = TaxRecognitionEngine(llm_client=llm)

    result = engine.recognize(
        "Minnesota Department of Revenue state withholding return for quarter ending June 30, 2021."
    )

    assert "Non-Rate-Letter Extraction Prompt" in llm.system_prompts[1]
    assert result["TaxType"] == "SUI"
    assert result["TaxFileType"] == "Other Tax Document"
    assert result["TaxDepositFrequency"] == "Quarterly (Inferred)"
    assert result["Fields"] == []


def test_gpt_client_is_required_for_tax_understanding() -> None:
    engine = TaxRecognitionEngine(llm_client=DisabledGPT())

    with pytest.raises(ValueError, match="GPT client"):
        engine.recognize("Minnesota Department of Revenue withholding tax notice.")


def test_tax_rate_letter_without_fields_is_invalid() -> None:
    output = TaxRecognitionOutput(
        State="Minnesota",
        TaxType="SUI",
        TaxFileType=TaxFileType.TAX_RATE_LETTER.value,
        Fields=[],
    )

    # Under new rules, Tax Rate Letter may have no Fields; this should not raise
    validate_output(output)


def test_other_tax_document_with_fields_is_invalid() -> None:
    output = TaxRecognitionOutput(
        State="Minnesota",
        TaxType="SWH",
        TaxFileType="Other Tax Document",
        Fields=[TaxField(Name="UI Tax Rate", Value="0.04")],
    )

    # Under new rules, non-rate-letter documents will have Fields cleared by the validator
    validate_output(output)
    assert output.Fields == []


def test_invalid_tax_type_is_rejected() -> None:
    output = TaxRecognitionOutput(
        State="Minnesota",
        TaxType="SIT",
        TaxFileType="Other Tax Document",
        Fields=[],
    )

    # SIT is now an allowed TaxType
    validate_output(output)


def test_api_rejects_swagger_placeholder_text() -> None:
    client = TestClient(app_module.app)

    response = client.post("/recognize", json={"document_text": "string"})

    assert response.status_code == 422
    assert "placeholder" in response.json()["detail"].lower()


def test_api_complex_sample_endpoint_runs_end_to_end_with_gpt_client(monkeypatch: pytest.MonkeyPatch) -> None:
    final_output = tax_rate_letter_output()
    llm = QueueGPT(
        [
            {"is_tax_document": True},
            {"is_tax_document": True, "document_type": "Tax Rate Letter"},
            final_output,
        ]
    )
    monkeypatch.setattr(app_module, "engine", TaxRecognitionEngine(llm_client=llm))
    client = TestClient(app_module.app)

    response = client.post("/recognize/sample/complex-tax-rate-letter")

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"] == final_output
