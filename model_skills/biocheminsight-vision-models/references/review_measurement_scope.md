Review the page and trace each candidate measurement to the purpose stated in its surrounding source.
Determine whether the source reports the quantity as a result for a subject or sample, or uses it
solely to establish molecular identity. A measured number alone does not establish a result record.

Use the scope and endpoint definitions below. Follow the response contract at the end of this instruction.

{{MEASUREMENT_SCOPE}}

Return the endpoint descriptors under `endpoints`, together with `confidence`, `evidence` and `gap`.
Report `protocol` and `protocol_evidence` for every page: a biological, pharmacological or ADME
assay procedure, its method description or the definition of reported value bands makes a protocol
page even when it tabulates no results. Synthesis procedures and analytical characterisation do not.
Set `decision` to one of the following.

- `results` when the source establishes that the page contains result records. Identify the visible
  evidence and include only supported endpoint descriptors. Use `gap` for missing or illegible details.
- `no_results` when the source establishes that the page contains no result records. Explain the
  purpose of excluded records in `evidence`. Return an empty endpoint list and an empty `gap`.
- `unresolved` when the page cannot be classified from the visible evidence. Describe what is
  missing in `gap` and return an empty endpoint list.
