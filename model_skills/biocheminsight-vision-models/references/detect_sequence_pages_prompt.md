Inspect every labeled PDF thumbnail. Identify pages that show printed peptide or antibody residue sequences, including sequence listing continuations and modified residue notation. A sequence reference without visible residues does not qualify.

Use the page labels in the thumbnail borders. Cover every page in {{PAGES_JSON}} exactly once. Return JSON with a decisions array. Each decision contains page, has_structure (true when residue sequences are visible), confidence (high, medium or low), and reason.
