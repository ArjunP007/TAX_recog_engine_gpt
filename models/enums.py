from __future__ import annotations

from enum import Enum


class TaxType(str, Enum):
    SUI = "SUI"
    SWH = "SWH"
    SIT = "SIT"


class TaxFileType(str, Enum):
    TAX_RATE_LETTER = "Tax Rate Letter"
    TAX_PROOF = "Tax Proof"
    OTHER_TAX_DOCUMENT = "Other Tax Document"


class DocumentType(str, Enum):
    TAX_DOCUMENT = "Tax_Document"
    OTHER_DOCUMENT = "Other_Document"


class TaxFrequency(str, Enum):
    WEEKLY = "Weekly"
    SEMI_WEEKLY = "Semi-Weekly"
    MONTHLY = "Monthly"
    QUARTERLY = "Quarterly"
    ANNUAL = "Annual"
    ACCELERATED_MONTHLY = "Accelerated Monthly"


TAX_TYPE_VALUES = {item.value for item in TaxType}
TAX_FILE_TYPE_VALUES = {item.value for item in TaxFileType}
DOCUMENT_TYPE_VALUES = {item.value for item in DocumentType}
FREQUENCY_VALUES = {item.value for item in TaxFrequency}
