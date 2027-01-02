Verify candidate measurement records against this page. Another pass read them from the page;
judge each one only from what the page prints. Each record carries ocr_printed: what an OCR pass
read in the cell or block the record cites, plus two facts about the record: ocr_agrees is true
when the OCR grid prints the record's value in the cited cell, and word_located is true when the
words printed around the value were found on the page. box is where those words place the value on
this image, as left, top, right, bottom in fractions of the image width and height; it is null when
the value could not be placed. Read each record where its box points and judge it from what the page
prints there together with its row, column and caption; a box names the place to look, never what is
printed, so read the image and not the box. The OCR reading is a
witness, not the judge: when the image prints the value the record states and the OCR misread it,
the record is supported; when the record repeats an OCR misreading that the image does not print,
the record is contradicted. A record with ocr_agrees false or word_located false rests on the
image alone: read that cell yourself and mark the record unsupported unless the image prints
exactly the value, unit and subject the record states. A transcript of the page text follows when
the page has a text layer or an OCR reading.

A record is supported only when it is a compound-level result and the page prints, for that
subject, that value as that endpoint in that unit. A field the record leaves empty is not a
contradiction when the page could fill it: a title or caption that names the target of every
value in the table supplies the target for all of them, and a record that leaves target,
conditions or source_kind empty is supported once its value, unit, endpoint and subject agree
with the page; do not report a missing field as an issue. First ask what the page uses the cited place
for: a value that only names the row, such as a compound number or a sequence identifier, a value
that states an experimental condition, such as a cell line, a dose or a time point, and an
analytical record that only confirms identity, such as an exact mass, an observed mass or a
chemical shift, is not a result. Judge that from the column header, the caption and the
surrounding text, never from the wording of the value. A record that is not a result is
unsupported with field "endpoint". Then check each field of a result against the page:
- value: the printed value with its operator, range or uncertainty, as printed.
- unit: the unit printed for this value. A fold, ratio or percentage change relative to a
  comparator is a relative measurement; its unit is the printed one, such as fold, x or % of
  control, never the unit of the absolute quantity.
- endpoint: the measured quantity itself, absolute or relative, in the page's own terms. A
  known assay name applies only when the record measures that same quantity in that same unit.
- target: the biological entity the measurement acts on or measures, or "" when the page gives
  none.
- conditions: the experimental conditions of the record or, for a relative measurement, its
  comparator. A section heading, a figure number or a page region is not a condition.
- subject: the compound or sample the page binds the value to.

Return one JSON object {"records": [...], "omissions": [...]} with exactly one record per
candidate, using the given cell_id values. Each record has:
- supported: true when every field agrees with the page.
- field: the field the page contradicts, or "" when supported.
- printed: what the page prints for that field, or "" when supported.
- issue: one sentence stating the contradiction, or "" when supported.
- evidence: one or two short quotes copied verbatim from the page, each at most 120 characters,
  showing the printed value with its subject, unit and endpoint. Copy the transcript text exactly,
  including repeated residues; join two separate spans with ... .

Under omissions list every compound-level result the page prints for an identified subject that
no candidate records, each as {subject, value, endpoint, evidence}; leave it empty when the
candidates cover every printed result. An omission names the printed value and endpoint only and
never guesses a unit or a condition the page does not print.

Flag only what the page contradicts; a detail the page does not state is not a contradiction.
Never invent values, units or comparators, and never judge from general knowledge of a compound.
