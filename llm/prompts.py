from __future__ import annotations


TAX_RELEVANCE_PROMPT = """
Tax Relevance Prompt

Decide whether the supplied document text is tax-related.

Return JSON only:
{"is_tax_document": true}

Use false when the text is not related to payroll or state tax documents.
""".strip()
COMMON_TAX_RULES = (
  """
COMMON TAX RULES

OUTPUT SCHEMA:
Return JSON only with exactly these keys:
{"State":"","TaxType":"","TaxRate":"","TaxFileType":"","TaxDepositFrequency":"","TaxID":"","Fields":[]}

HALLUCINATION PREVENTION:
- If information is not explicitly present in the document, return an empty string "" for that field.
- Do not estimate, calculate, derive percentages, or invent values.
- Do not create or complete missing IDs.
- Do not use outside knowledge or assume state-specific rules.
- Mark allowed inferred fields with " (Inferred)" only when language in the document clearly supports the inference.

TAXID PRIORITY (when multiple explicit IDs are present):
1. State Employer Account Number
2. State Tax Account Number
3. State Registration Number
4. State UI Account Number
5. State Withholding Account Number
Never return: Federal EIN, Federal Tax ID, SSN

CONFLICT RESOLUTION (when multiple tax rates appear):
- Prefer the Current Effective Rate, Assigned Rate, Final Employer Rate, or the rate labeled 'Employer Rate' in that order.
- Ignore historical, prior-year, appeal, illustrative, or sample calculation rates.
- If multiple candidate rates remain without clear labels, prefer values from headers or summary boxes; otherwise return "".

OCR ERROR TOLERANCE:
- OCR may contain misspellings or character substitutions (for example 0/O, 1/I/l, S/5). Correct obvious character substitutions only when the corrected token appears consistently and the surrounding context supports the correction.
- Do not invent full words or correct ambiguous tokens.

ALLOWED TAX TYPES (use these abbreviations in `TaxType`):
- SUI (Unemployment Insurance / UI)
- SWH (State Withholding / Payroll Withholding)
- SIT (State Income Tax)

INFERENCE BOUNDARIES:
- You may infer and mark only: State, TaxType, TaxDepositFrequency, TaxFileType.
- Never infer: TaxRate, TaxID, Fields[].Name, Fields[].Value.

EXAMPLES (Tax Rate Letter):
{ "State": "Alaska", "TaxType": "SUI", "TaxRate": "1.50%", "TaxFileType": "Tax Rate Letter", "TaxDepositFrequency": "", "TaxID": "", "Fields": [ { "Name": "Employer Rate", "Value": "1.00%" }, { "Name": "Employee Rate", "Value": "0.50%" } ] }
{ "State": "California", "TaxType": "SUI", "TaxRate": "3.40%", "TaxFileType": "Tax Rate Letter", "TaxDepositFrequency": "Quarterly", "TaxID": "", "Fields": [] }
"""
)


TAX_CLASSIFICATION_PROMPT = (
  """
Tax Document Classification Prompt

Classify whether this text is a payroll/state tax document and return the primary document type.

Return JSON only (single-line JSON):
{"is_tax_document": true, "document_type": "Tax Rate Letter", "confidence": 0.95}

Document type choices:
- "Tax Rate Letter"
- "Tax Proof"
- "Other Tax Document"
- "Not Tax"

Guidance:
- Set `is_tax_document` to true only for payroll/state tax documents (rate letters, proofs, returns, registrations, deposit confirmations).
- `document_type` should reflect the document's primary purpose (pick one).
- `confidence` should be a decimal between 0 and 1 representing classifier confidence.
- Do not attempt extraction here; keep output strictly the JSON above.
"""
).strip()


TAX_EXTRACTION_VALIDATION_PROMPT = """
Tax Extraction Validation Prompt

You are given an extracted JSON payload and the original OCR document text. Review the extracted JSON and correct any errors or hallucinations.

Requirements:
- Verify fields required by the extraction prompt are present only when explicitly shown in the document.
- Never infer `TaxRate` or `TaxID`. If they are not explicitly present, set them to an empty string.
- Do not add or infer `Fields[].Name` or `Fields[].Value`.
- Ensure `TaxFileType` remains one of the allowed values.
- Return JSON only with the exact same keys as the extraction prompt: {"State":"","TaxType":"","TaxRate":"","TaxFileType":"","TaxDepositFrequency":"","TaxID":"","Fields":[]}.

If you make any corrections, return the corrected JSON. If the extracted JSON is already compliant, return it unchanged.

Apply the COMMON TAX RULES when validating. Do not add new fields or keys. Return JSON only using the exact schema from the extraction prompt.
""".strip()


TAX_RATE_LETTER_EXTRACTION_PROMPT = (
    "Tax Rate Letter Extraction Prompt\n\n"
    + "Role: Extract the official employer tax rate and related metadata from a Tax Rate Letter.\n\n"
    + COMMON_TAX_RULES
    + "\n\nRATE LETTER SPECIFIC RULES:\n"
    + "- Extract only the official employer rate or the final combined employer rate explicitly shown. Do NOT select employee contribution rates, wage base percentages, assessment percentages, historical rates, or illustrative calculation rates.\n"
    + "- If multiple rates exist: prefer final assigned, total, employer rate, or the rate labeled 'Employer Rate' in that order.\n"
    + "- When components are shown, populate `Fields` only with explicitly displayed component names and their exact values.\n"
    + "- TaxRate and TaxID must be explicitly present; never infer them. If absent, return empty string.\n"
    + "- TaxDepositFrequency: extract only if explicitly stated; append ' (Inferred)' only when clearly supported by language such as 'quarterly return' or 'accelerated monthly'.\n\n"
    + "Return JSON only and ensure keys exactly match the OUTPUT SCHEMA above.\n\n"
    + "EXAMPLES:\n"
    + "{ \"State\": \"Alaska\", \"TaxType\": \"SUI\", \"TaxRate\": \"1.50%\", \"TaxFileType\": \"Tax Rate Letter\", \"TaxDepositFrequency\": \"\", \"TaxID\": \"\", \"Fields\": [ { \"Name\": \"Employer Rate\", \"Value\": \"1.00%\" }, { \"Name\": \"Employee Rate\", \"Value\": \"0.50%\" } ] }\n"
    + "{ \"State\": \"California\", \"TaxType\": \"SUI\", \"TaxRate\": \"3.40%\", \"TaxFileType\": \"Tax Rate Letter\", \"TaxDepositFrequency\": \"Quarterly\", \"TaxID\": \"\", \"Fields\": [] }"
).strip()


NON_RATE_LETTER_EXTRACTION_PROMPT = (
    "Non-Rate-Letter Extraction Prompt\n\n"
    + "Role: Extract metadata from Tax Proof or Other Tax Document.\n\n"
    + COMMON_TAX_RULES
    + "\n\nNON-RATE DOCUMENT RULES:\n"
    + "- For non-rate documents, `Fields` should be an empty list. Do not populate rate components here.\n"
    + "- TaxRate and TaxID: extract only if explicitly present; otherwise return \"\".\n"
    + "- TaxFileType: return either \"Tax Proof\" or \"Other Tax Document\" depending on primary purpose.\n\n"
    + "Return JSON only and ensure keys exactly match the OUTPUT SCHEMA above.\n"
).strip()


TAX_PROOF_EXTRACTION_PROMPT = (
    "Tax Proof Extraction Prompt\n\n"
    + "Role: Extract minimal, high-confidence metadata from Tax Proof documents (filing confirmations, payment receipts).\n\n"
    + COMMON_TAX_RULES
    + "\n\nTAX PROOF SPECIFIC RULES:\n"
    + "- For Tax Proof: `Fields` MUST be an empty list. Never extract rate components for Tax Proofs, even if rate-like numbers appear.\n"
    + "- TaxID and TaxRate: extract only if explicitly present; otherwise return \"\".\n"
    + "- TaxFileType: must be \"Tax Proof\".\n\n"
    + "Return JSON only and ensure keys exactly match the OUTPUT SCHEMA above.\n"
).strip()
