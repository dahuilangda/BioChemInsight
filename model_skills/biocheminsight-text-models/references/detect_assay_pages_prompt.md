Task
Use OCR/Markdown to determine which pages contain extractable compound-level bioactivity or assay results.

Assay hints provided by the caller
{{ASSAY_NAMES_JSON}}

Page OCR
{{PAGES_JSON}}

Inclusion criteria
- Tables or table-like records where compound/example rows appear together with measured values
- Extractable result columns such as potency, binding, percent inhibition, selectivity, degradation, or phenotypic response
- OCR with substantial noise that still clearly shows compound-level result records

Exclusion criteria
- Assay protocol or method text with no compound result rows
- Synthesis, claims, definitions, structure/name tables, reaction schemes, references
- Mentions of an assay name or endpoint without extractable results
- Structure drawings with no bioactivity result table

Rules
1) Do not rely on a single keyword. Use table structure, units, endpoint, row records, and context.
2) The assay name must be supported by OCR evidence; do not invent it.
3) If a result column has both target-specific and generic names, keep the name that best represents the result.
4) Every input page must produce one decision.

Output contract

Return a JSON object with `assay_pages` as an array of page numbers, `assay_names` as an array of distinct source-supported result labels, and `decisions` as one object per input page. Each decision contains `page`, `has_assay_data`, `confidence` (high, medium, or low), `assay_names`, and a short `reason`.

Preserve the endpoint and disambiguating assay context from the source. Exclude analytical identity characterization. A number, unit or identifier alone cannot name a result column. When a continuation lacks a recoverable header, record the gap in the reason and leave its assay names empty.
