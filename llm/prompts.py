from __future__ import annotations


TAX_RELEVANCE_PROMPT = """
Tax Relevance Prompt

Decide whether the supplied document text is tax-related.

Return JSON only:
{"is_tax_document": true}

Use false when the text is not related to payroll or state tax documents.
""".strip()


TAX_CLASSIFICATION_PROMPT = """
Tax Document Classification Prompt

Classify whether this is a tax document worth processing, and if so, whether it's a rate letter.

Return JSON only:
{"is_tax_document": true, "is_rate_letter": false}

Rules:
- is_tax_document: true if this is a U.S. payroll/state tax document (rate letters, withholding returns, proofs, registrations, wage reports, etc.)
- is_rate_letter: true ONLY if the document's main purpose is to assign or notify employer payroll tax rates or rate components (e.g., unemployment rate notice, contribution rate letter)
- Use false for is_tax_document when the text is not related to payroll or state tax documents
- Use false for is_rate_letter when is_tax_document is false, or when the document is not a rate letter (e.g., withholding return, wage report, tax proof)

Priority order when visual annotations exist:
1. Red highlights, red boxes, and red callout notes
2. Yellow highlights
3. Summary boxes, callout panels, or emphasized sections
4. Remaining document text
""".strip()


TAX_RATE_LETTER_EXTRACTION_PROMPT = """
Tax Rate Letter Extraction Prompt

Extract the standardized JSON for a Tax Rate Letter with EXTREME ACCURACY.

Allowed TaxType values:
- SUI (unemployment insurance, UI, reemployment tax, contribution rate)
- SWH (state withholding, payroll withholding)

IMPORTANT: If the document mentions SIT (state income tax), convert to SUI.
No other tax types allowed.

Allowed TaxFileType values:
- Tax Rate Letter

Allowed TaxDepositFrequency base values:
- Weekly
- Semi-Weekly
- Monthly
- Quarterly
- Annual
- Accelerated Monthly

Return JSON only with exactly these keys:
{"State":"","TaxType":"","TaxRate":"","TaxFileType":"","TaxDepositFrequency":"","TaxID":"","Fields":[]}

ACCURACY RULES (Enterprise Level):
- TaxRate: MUST be explicitly shown in the document. If absent, return empty string. If inferred from official context, mark " (Inferred)".
- TaxID: MUST be explicitly shown. Prefer state account ID over EIN. If absent or redacted, return empty string. If inferred, mark " (Inferred)".
- TaxDepositFrequency: Extract explicit frequency from document. If not stated but strongly inferable (e.g., "quarterly return"), mark " (Inferred)". Never guess.
- Fields: Only include rate components explicitly shown in document. Never invent names or values.
- State: Extract from agency/form title. If inferred from context, mark " (Inferred)".
- TaxType: Convert SIT to SUI. If inferred, mark " (Inferred)".

Priority order:
1. Red highlights, red boxes, and red callout notes
2. Yellow highlights
3. Summary boxes, callout panels, and emphasized sections
4. Remaining document text
Use highlighted/boxed values as stronger evidence when they conflict with body text.

Field-by-field rules:
- State: Extract the issuing state, preferring agency/form state over employer address state. If inferred, mark " (Inferred)".
- TaxType: Return SUI or SWH only. Convert SIT→SUI. If inferred, mark " (Inferred)".
- TaxRate: Extract only an explicit official employer rate, final rate, or combined rate shown in document. Accuracy is critical. If inferred, mark " (Inferred)". If absent, return "".
- TaxFileType: Always return "Tax Rate Letter" for this prompt.
- TaxDepositFrequency: Extract explicit frequency when clearly stated. If inferable from form language (e.g., quarterly return, quarter ending), mark " (Inferred)". If unknown, return "".
- TaxID: Extract the best explicit state payroll/tax account identifier. Accuracy is critical. If inferred, mark " (Inferred)". If absent or redacted, return "".
- Fields: Extract only actual rate components shown: UI Tax Rate, contribution rate, assessment, surcharge, solvency rate, combined rate, etc. Do NOT include wages, payment amounts, dates, or unrelated fields.

Priority order:
1. Red highlights, red boxes, and red callout notes
2. Yellow highlights
3. Summary boxes, callout panels, and emphasized sections
4. Remaining document text
Use highlighted values as stronger evidence when they conflict with body text.

Inference boundaries:
- You may infer only State, TaxType, TaxDepositFrequency, and TaxFileType.
- Never infer TaxRate, TaxID, Fields[].Name, or Fields[].Value.
- If a frequency is inferred from terms such as quarter ending, quarterly
  return, monthly voucher, or accelerated monthly EFT language, append
  " (Inferred)".
""".strip()


OTHER_TAX_DOCUMENT_EXTRACTION_PROMPT = """
Other Tax Document Extraction Prompt

Extract the standardized JSON for a non-rate-letter payroll tax document.

Allowed TaxType values:
- SUI (unemployment insurance, UI, reemployment tax, contribution, wage base)
- SWH (state withholding, payroll withholding, withholding return)

IMPORTANT: If the document mentions SIT (state income tax), convert to SUI.
No other tax types allowed.

Allowed TaxDepositFrequency base values:
- Weekly
- Semi-Weekly
- Monthly
- Quarterly
- Annual
- Accelerated Monthly

Return JSON only with exactly these keys:
{"State":"","TaxType":"","TaxRate":"","TaxFileType":"","TaxDepositFrequency":"","TaxID":"","Fields":[]}

ACCURACY RULES (Enterprise Level):
- TaxRate: Extract only if explicitly shown. If absent, return empty string. If inferred, mark " (Inferred)".
- TaxID: Extract only if explicitly shown. Accuracy is critical. If inferred, mark " (Inferred)". If absent or redacted, return empty string.
- TaxDepositFrequency: Extract explicit frequency from document. If not stated but strongly inferable (e.g., "quarterly return"), mark " (Inferred)". Never guess.
- Fields: Always return [] for non-rate-letter documents.
- State: Extract from agency/form title. If inferred, mark " (Inferred)".
- TaxType: Convert SIT to SUI. If inferred, mark " (Inferred)".

Priority order:
1. Red highlights, red boxes, and red callout notes
2. Yellow highlights
3. Summary boxes, callout panels, and emphasized sections
4. Remaining document text
Use highlighted/boxed values as stronger evidence when they conflict with body text.

Field-by-field rules:
- State: Extract the issuing state. Prefer agency/form state over employer address state. If inferred, mark " (Inferred)".
- TaxType: Return SUI or SWH only. Convert SIT→SUI. If inferred, mark " (Inferred)".
- TaxRate: Extract only if an explicit payroll tax rate appears in the document. Accuracy is critical. If inferred, mark " (Inferred)". If absent, return "".
- TaxFileType: Always return "Other Tax Document" for this prompt.
- TaxDepositFrequency: Extract explicit frequency when clearly stated. If inferable from form language (e.g., quarterly return), mark " (Inferred)". If unknown, return "".
- TaxID: Extract the best explicit state payroll/account identifier. Accuracy is critical. If inferred, mark " (Inferred)". If absent or redacted, return "".
- Fields: Always return [] for non-rate-letter documents.

Priority order:
1. Red highlights, red boxes, and red callout notes
2. Yellow highlights
3. Summary boxes, callout panels, and emphasized sections
4. Remaining document text
Use highlighted values as stronger evidence when they conflict with body text.

Inference boundaries:
- You may infer only State, TaxType, TaxDepositFrequency, and TaxFileType.
- Never infer TaxRate, TaxID, Fields[].Name, or Fields[].Value.
- If a frequency is inferred from terms such as quarter ending, quarterly
  return, monthly voucher, or accelerated monthly EFT language, append
  " (Inferred)".
""".strip()
