from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TaxField:
    Name: str
    Value: str

    def to_dict(self) -> dict:
        return {
            "Name": self.Name,
            "Value": self.Value,
        }


@dataclass
class TaxRecognitionOutput:
    State: str = ""
    TaxType: str = ""
    TaxRate: str = ""
    TaxFileType: str = ""
    TaxDepositFrequency: str = ""
    TaxID: str = ""
    Fields: list[TaxField] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "State": self.State,
            "TaxType": self.TaxType,
            "TaxRate": self.TaxRate,
            "TaxFileType": self.TaxFileType,
            "TaxDepositFrequency": self.TaxDepositFrequency,
            "TaxID": self.TaxID,
            "Fields": [field.to_dict() for field in self.Fields],
        }
