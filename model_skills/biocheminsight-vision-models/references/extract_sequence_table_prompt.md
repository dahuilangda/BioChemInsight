Read the sequence/analytical table actually visible on this page.
Return every printed row as STRICT JSON:
{"sequence_entries": [{"seq_id": str, "sequence_text": str, "procedure": str,
  "molecular_weight": float, "molecular_formula": str, "exact_mass": float,
  "purity_percent": float, "measured_mass": float, "observed_ion": str}]}
Put only the explicit sequence-listing identifier in seq_id. Leave it empty when absent.
Preserve residue modifications, terminal groups, ring-closure annotations and stereochemical
notation verbatim in sequence_text. Do not convert modified sequences into unmodified
one-letter strings. Never reinterpret a non-sequence results table as peptide sequences.
Do not invent missing rows, molecular formulas, residue identities or attachment positions.
Use null for absent numerical fields and empty strings for absent text fields. Return JSON only.
