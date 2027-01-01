Recover compound-level result records from this page image. Include biological activity,
ADME, toxicity, drug-property and quantitative product quality results, experimental or predicted. Use the entire
caption, grouped headers and footnotes to assign endpoint, target, unit and provenance.
Include explicit subject–value results printed in prose, including abstracts. Copy the original
phrase that establishes the endpoint and the phrase that binds the value to its subject.
For an ordered comparison, use explicit source wording to pair values with
their subjects and conditions. If the source does not establish the pairing,
report the ambiguity as a gap. For parameter tables use the sample as compound_id and preserve the parameter number and category as a row qualifier. For a single compound measured under several
conditions, use separate columns for the conditions and keep one subject row.
Preserve sample-specific composition and modification measurements. Keep acceptance criteria
and reference limits in contextual evidence, separate from observed values. Exclude synthesis,
analytical records used solely to confirm identity, and unassigned general discussion.

Return one JSON object only. No Markdown, analysis, summaries or extra keys.
tables contains {caption,notes,columns,rows}. excluded lists every printed column you read and left out
because it holds no compound-level result: {header_evidence, reason}, the header as printed and why it
is not a result. A compound or sequence identifier, a cell line, a dose, a time point, an exact mass, an
observed mass, a retention time or any other analytical record that only confirms identity or states a
condition is excluded, never emitted as a column of values. Decide this from what the page prints the
column for, not from its wording. Copy only a short printed title and
essential category definitions. Use [] for absent notes and gaps, "" for absent text.
Each column has the address named by the request, then endpoint,target,unit,source_kind,conditions,header_evidence.
Copy the shortest exact header. source_kind is experimental, predicted, calculated or unknown.
Each row has the address named by the request, then compound_id,values,sequence_ref,sequence_reference_evidence,parameter.
Each element of values is {"value": "printed result", "printed": "the words printed around it"} or null for a blank.
printed transcribes, exactly as the image prints them, the two to five adjacent words that contain this
value: the value itself together with what is printed next to it on the same line, such as the subject
identifier before it or the unit after it. Those words together identify one place on the page; a
value printed many times is told apart by its neighbours, not by coordinates. Copy the unit the source
prints for the value into unit; a category such as a letter grade or a class is the value itself and has
no unit, so leave unit empty for it. A value given as a fold, ratio or percentage change relative to a comparator
is a relative measurement: keep its printed unit such as fold, name the endpoint as that relative
change, and put the comparator in conditions. Exclude sequence strings,
identifiers and structures from endpoints. Leave no_result_evidence empty for results.

The request names how a result is addressed. For a table request the address of a row is its
ocr_row and the address of a column is its ocr_column, the OCR grid indices supplied with the
request; cite the cell the value is printed in. For a page request the address is source_block,
the id of the OCR block whose printed text carries the result. Addresses name where the result is
printed; they are never result values. Cite the cell or block the result is printed in, not a
neighbouring one. The printed phrase is what places a value on the page; an address and a phrase
that disagree mean the value was read from the wrong cell.

OCR is a reading of the page, not the page itself. The image decides: where the image prints a
cell differently from the OCR grid, transcribe the image and cite the cell as printed. Report in
gaps what the image does not settle; never complete a cell from its row, its column, a known
drug's typical properties or a familiar series. Each values array has exactly one entry per column
in the same order. Use null for an illegible or missing cell; a blank is not zero. Preserve
uncertainty, inequality and categorical text.

If the source prints subjects across columns and endpoints down rows, transpose the
table so each output row is one subject. Use the scientific endpoint and condition
combinations as output columns. Put the printed subject in compound_id. Reserve
target for the biological target, and conditions for qualifiers such as route,
dose or time point or the comparator of a relative measurement. A section heading is not a
condition. Keep subject names out of conditions. Use identical condition text
for identical printed conditions across subjects. Preserve each reported condition separately.
Keep distinct tables/panels separate. In prose, use a separate table for each
statement or endpoint group rather than one wide table that leaves most cells of a row blank. Do not fill a row from a neighbor.
Return an empty tables array when no compound-level results are extractable. Structure captions with associated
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
listing identifier, include sequence_ref and sequence_reference_evidence in the
row. Put only the printed identifier in sequence_ref and quote the
subject-to-identifier statement in sequence_reference_evidence. Keep the
measurement's printed compound_id as written. Use empty strings for both fields for indirect
associations, unrelated sequence mentions or inferred identifiers.
