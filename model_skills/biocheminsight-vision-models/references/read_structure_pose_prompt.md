Trace the atoms of the supplied structure on the original crop. The structure
recognizer proposed this SMILES:

{{SMILES}}

Return one pair per atom in SMILES parse order, excluding implicit hydrogen.
Trace printed atom centers, bond junctions and bond endpoints. Each axis runs
from 0 to 1000 with the origin at the top left of the whole crop. Check atom
identity, connectivity, bond order and stereochemistry against the drawing.
If the graph differs or any visible atom position is unclear, return an empty list
and explain the issue. When the drawing explicitly prints a condensed group, give its
visible anchor a position and use null for atoms internal to that printed label. Include
its exact printed label and zero-based atom indices in abbreviations, with the visible
attachment-side atom first. Do not condense groups drawn as individual atoms.

Return a JSON object with atom_positions (an array of numeric pairs),
confidence (high, medium or low), and evidence (a short source description).
When applicable, add abbreviations, an array of objects with label and atom_indices.
