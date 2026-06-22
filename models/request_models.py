from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TaxRecognitionRequest:
    document_text: str

    @classmethod
    def from_dict(cls, payload: dict) -> "TaxRecognitionRequest":
        return cls(document_text=str(payload.get("document_text", "")))
