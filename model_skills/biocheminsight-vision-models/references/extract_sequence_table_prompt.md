Read the sequence/analytical table actually visible on this page.
Return every printed row as STRICT JSON:
{"sequence_entries": [{"seq_id": str, "source_id": str, "sequence_text": str, "procedure": str,
  "molecular_weight": float, "molecular_formula": str, "exact_mass": float,
  "purity_percent": float, "measured_mass": float, "observed_ion": str}]}
Copy the blue address of the printed residues, never the identifier, into source_id, R followed by the
row number then C followed by the column number. Columns start at C0. Use
an empty string for missing addresses. Never transcribe blue labels as data.
Put only the explicit sequence-listing identifier in seq_id. Leave it empty when absent.
On a continuation table without a header, an integer printed beside the residues is
that row's identifier: copy it into seq_id, never into a mass or weight field. A
measured mass is a decimal quantity printed under a mass header or with its unit.
Preserve residue modifications, terminal groups, ring-closure annotations and stereochemical
notation verbatim in sequence_text. Do not convert modified sequences into unmodified
one-letter strings. Never reinterpret a non-sequence results table as peptide sequences.
Do not invent missing rows, molecular formulas, residue identities or attachment positions.
Use null for absent numerical fields and empty strings for absent text fields. Return JSON only.
