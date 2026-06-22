from __future__ import annotations

from models.response_models import TaxRecognitionOutput
from services.output_validator import validate_output


def build_not_tax_response() -> dict:
    return {"is_tax_document": False}


def build_tax_response(output: TaxRecognitionOutput) -> dict:
    validated_output = validate_output(output)
    return validated_output.to_dict()
