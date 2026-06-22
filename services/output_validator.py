from __future__ import annotations

from models.enums import FREQUENCY_VALUES, TAX_FILE_TYPE_VALUES, TAX_TYPE_VALUES, TaxFileType
from models.response_models import TaxRecognitionOutput


INFERRED_SUFFIX = " (Inferred)"


def validate_output(output: TaxRecognitionOutput) -> TaxRecognitionOutput:
    _require_value("State", output.State)
    _validate_tax_type(output.TaxType)
    _validate_file_type(output.TaxFileType)
    _validate_frequency(output.TaxDepositFrequency)
    _validate_fields(output)
    return output


def _validate_tax_type(value: str) -> None:
    if not value:
        raise ValueError("TaxType is required for tax documents.")

    base_value = _base_value(value)
    if base_value not in TAX_TYPE_VALUES:
        raise ValueError("TaxType must be SUI or SWH only. No other tax types allowed.")


def _validate_file_type(value: str) -> None:
    if not value:
        return

    base_value = _base_value(value)
    if base_value not in TAX_FILE_TYPE_VALUES:
        raise ValueError("TaxFileType is not an allowed value.")


def _validate_frequency(value: str) -> None:
    if not value:
        return

    base_value = _base_value(value)
    if base_value not in FREQUENCY_VALUES:
        raise ValueError(
            "TaxDepositFrequency must be Weekly, Semi-Weekly, Monthly, Quarterly, Annual, or Accelerated Monthly."
        )


def _validate_fields(output: TaxRecognitionOutput) -> None:
    if _is_tax_rate_letter(output.TaxFileType):
        if not output.Fields:
            raise ValueError("Tax Rate Letter documents must contain at least one field.")
    elif output.Fields:
        raise ValueError("Other Tax Document must have empty Fields.")

    for field in output.Fields:
        _require_value("Fields[].Name", field.Name)
        _require_value("Fields[].Value", field.Value)


def _is_tax_rate_letter(value: str) -> bool:
    return _base_value(value) == TaxFileType.TAX_RATE_LETTER.value


def _base_value(value: str) -> str:
    if _has_inferred_suffix(value):
        return value[: -len(INFERRED_SUFFIX)].strip()
    return value


def _has_inferred_suffix(value: str) -> bool:
    return value.lower().endswith(INFERRED_SUFFIX.lower())


def _require_value(field_name: str, value: str) -> None:
    if not value or not value.strip():
        raise ValueError(f"{field_name} is required for tax documents.")
