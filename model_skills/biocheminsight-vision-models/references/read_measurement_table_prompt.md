Recover compound-level result records from this page image. Include biological activity,
ADME, toxicity, drug-property and quantitative product quality results, experimental or predicted. Use the entire
caption, grouped headers and footnotes to assign endpoint, target, unit and provenance.
Include explicit subject–value results printed in prose, including abstracts. Copy the original
phrase that establishes the endpoint and the phrase that binds the value to its subject.
For an ordered comparison, use explicit source wording to pair values with
their subjects and conditions. If the source does not establish the pairing,
report the ambiguity as a gap. For a single compound measured under several
conditions, use separate columns for the conditions and keep one subject row.
Preserve sample-specific composition and modification measurements. Keep acceptance criteria
and reference limits in contextual evidence, separate from observed values. Exclude synthesis,
analytical records used solely to confirm identity, and unassigned general discussion.

When a panel has blue margin coordinates, copy each physical row label into
rows[].grid_row and each result column label into columns[].grid_column.
For transposed records put the physical label in rows[].grid_column
and columns[].grid_row instead. Use the printed R and C labels exactly,
including their prefixes. Count blank
cells as physical columns. The first strip can be a continuation record. Read
R0 as data only on the first window. Never use margin labels as identifiers
or measurements. Leave the coordinate absent if a result spans several cells
or cannot be tied to one cell. Do not infer positions from result order.

Return compact JSON:
{"tables": [{"caption": "visible source caption, panel heading or prose section heading", "notes": ["applicable printed footnote/category definition, preserving source page when provided"], "columns": [
 {"grid_column": "C label or empty", "grid_row": "R label or empty", "endpoint": "printed scientific endpoint symbol/name", "target": "visible target or empty",
  "unit": "printed unit or empty", "source_kind": "experimental|predicted|calculated|unknown",
  "conditions": "printed result conditions that distinguish columns, or empty",
  "header_evidence": "verbatim source wording that establishes the endpoint, including a grouped header, figure axis or caption as applicable"}],
 "rows": [{"grid_row": "R label or empty", "grid_column": "C label or empty", "compound_id": "complete identifier from the same record", "values": ["verbatim cell value without unit"],
 "row_evidence": "visible identifier/record anchor"}]}], "gaps": ["illegible or ambiguous record"]}
If the source prints subjects across columns and endpoints down rows, transpose the
table so each output row is one subject. Use the scientific endpoint and condition
combinations as output columns. Put the printed subject in compound_id. Reserve
target for the biological target, and conditions for qualifiers such as route,
dose or time point. Keep subject names out of conditions. Use identical condition text
for identical printed conditions across subjects. Preserve each reported condition separately.
Each values array must have exactly one entry per column in the same order. Use null
for an illegible/missing cell; a blank is not zero. Preserve uncertainty, inequality and
categorical text. Keep distinct tables/panels separate. Do not fill a row from a neighbor,
from a known drug's typical properties, or from a familiar series. Return an empty tables
array when no compound-level results are extractable. Structure captions with associated
results may be represented as records. Do not invent identifiers for unlabeled structures.

Repeated side-by-side blocks with identical endpoint headers are continuations, not different assays. Recover every subject once across all blocks. Preserve categorical symbols and untested labels exactly; do not invent numeric point estimates from categories.

Only create columns with a source-established scientific endpoint. Preserve grouped headings and use preceding source context for verified continuations. A numeric cell, unit, subject ID, uncertainty term or rank cannot serve as a header. Record the missing header in gaps and omit unresolved columns.

For a complete page with no eligible result evidence, return empty tables and gaps
and include `no_result_evidence` describing what the page actually contains.
If any result is visible but incomplete or illegible, report the gap instead.

For a plot, read explicit categorical marks and their legend as observed comparisons.
Keep any significance bound as printed and bind it only to the marked subject and
condition. Do not estimate unlabelled bar heights or report the legend threshold as
an exact p-value. When adjacent prose reports numeric values for the plot, retain
its page as the source of those values.

For scaled units and axes, transcribe the printed multiplier and exponent in
the unit field. Preserve its sign and the reported coefficient and uncertainty
without rescaling. Use explicit directional labels and the prose comparison
order to distinguish paired results. When the same statement gives two
directional pairs, preserve each condition and both directions with their own
values. Keep a gap if the exponent or directional order is unreadable.

If the same source page explicitly binds the measured subject to a sequence
listing identifier, include sequence_ref and sequence_reference_evidence in
the row. Put only the printed identifier in sequence_ref and quote the
subject-to-identifier statement in sequence_reference_evidence. Keep the
measurement's printed compound_id as written. Omit both fields for indirect
associations, unrelated sequence mentions or inferred identifiers.
