# Verify a Markush assembly

The image shows the source scaffold on the left, one panel per fragment in the order of the fragment metadata, and the assembled structure on the right.

Assembly: {{ASSEMBLY_JSON}}

Scaffold: {{SCAFFOLD_JSON}}

Fragments: {{FRAGMENTS_JSON}}

Use the assignments to match each fragment to its scaffold variable. Check the scaffold and every fragment against the assembly, following the bond from each labeled site to the attachment atom on the fragment. Compare atom identity, ring topology, bond order and any visible stereochemistry. Trace the path from each attachment atom to its nearby rings and heteroatoms to detect a misplaced connection or an extra or missing linker. Ignore differences in drawing style. For a hydrogen assignment, use the atom’s valence and bond orders to check whether the intended hydrogen is implicit. An implicit hydrogen at the correct position satisfies the assignment. Flag it only if the site has a different substituent or cannot carry the specified hydrogen.

For a substituent derived from text, check the recorded row identifier, variable and substituent name against the graph. Use the source page and region of each item independently, since the scaffold and the table row may be on different pages. A parser rendering or database match alone does not establish the attachment site.

Accept only if every assignment can be checked, the assembled graph matches the evidence and no variable remains unresolved. If any panel or attachment is unreadable, reject with low confidence and identify the missing evidence. If there is a visible mismatch, name the variable and describe the discrepancy. Do not infer a graph or generate SMILES.

Return one JSON object with `consistent` (boolean), `confidence` (`high`, `medium`, or `low`), `issues` (list of specific discrepancies or missing evidence), and `evidence` (a short account of the checks). Leave `issues` empty only when the assembly is consistent.
