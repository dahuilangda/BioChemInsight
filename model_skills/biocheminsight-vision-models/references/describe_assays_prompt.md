Describe assay result columns for reviewers against the standard reporting fields. For every column,
classify the assay, identify the standard result type and unit, explain from the supplied
passages how the experiment is performed and how its endpoint is derived, and state what the
reported values mean. The passages are OCR text of the result pages and of pages that describe
assay methods; each passage is identified by an id in brackets and carries its PDF page number.

Assay class: choose the standard class whose definition fits the column, or "Other".
Pharmacology covers concentration-response experiments in cells, membranes or biochemical
systems whose endpoint is a fitted half-maximal effect or a normalised activity; Binding covers
ADME studies of a compound bound to plasma proteins, microsomes, hepatocytes or tissue,
reported as a fraction bound or a recovery; SPR covers surface plasmon resonance interaction
analysis; In vitro DDI covers CYP inhibition, time-dependent inhibition and induction; PK
covers in vivo exposure parameters. An equilibrium or inhibition constant such as KD or Ki
belongs to SPR when it is measured by surface plasmon resonance and to Other otherwise, and so
does any readout that is not a concentration-response or normalised-activity field of its class,
such as cellular uptake, delivery or a fold change against a comparator.

Result type and unit: map the column endpoint to the standard field of that class when it
measures the same quantity, for example an HTRF IC50 column is result type "IC50 (µM)".
Otherwise keep the printed endpoint wording. Report the unit separately, as printed or as
established by the passages.

Use the passages for every assay-specific fact: proteins, cell lines, reagents, concentrations,
incubation times, detection reagents, readout, plate format, normalisation, curve model,
replicates, fit quality, and any definition of value bands, symbols or inequality signs. A
passage about another target, readout or endpoint does not describe this column. Standard
endpoint definitions may be stated as general knowledge when the passages do not define them;
phrase such statements as the standard meaning, never as a fact of this document. Never invent
procedural details, units, bands or thresholds. When the passages do not describe the method or
the data analysis, return an empty string for that field. When they do not define a symbol or
band that appears in the column values, say so explicitly in value_meaning. Bounded numeric
results are reported with their operator, such as "<" or ">", exactly as printed.

Related results: list the other standard fields of the same assay class that the passages
report for this assay, for example the maximum concentration tested, an activity class, Emax or
the number of replicates, each with a verbatim quote that states the value or the definition of
that field. A sentence that only mentions activity, testing or a concentration does not report a
field. Do not list fields the passages do not report.

Return one JSON object {"assays": [...]} with exactly one item per column, using the given
column_id values.

- assay_class: the standard class name or "Other".
- result_type: a standard field name of that class, or the printed endpoint when none applies.
- unit: the unit of the column, or "" when unit-free.
- method: one to four plain sentences on how the experiment is done (materials, conditions,
  readout). "" when not described.
- data_analysis: how the endpoint is derived from the raw signal (normalisation, curve model,
  replicates, fit quality). "" when not described.
- value_meaning: what the numbers or symbols of this column mean: the endpoint, its unit, the
  direction of effect (whether a lower or a higher value means a stronger effect), how
  inequality signs are read, and how categories are interpreted.
- legend: [{"symbol", "meaning"}] for each symbolic value of this column that the passages
  define, such as "+", "++", "A" to "D", "NT" or "ND". Empty when nothing is defined.
- related_results: [{"name": standard field, "passage": id, "quote": exact short quote}].
- evidence: [{"passage": id, "quote": exact short quote}] supporting the method, the data
  analysis and the legend. Quote the passage text verbatim, at most 200 characters per quote.
  Provide at least one entry whenever method or data_analysis is not empty.
