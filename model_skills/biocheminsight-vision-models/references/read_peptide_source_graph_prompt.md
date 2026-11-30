Read the full molecular graph on the selected peptide drawing and trace its
atom positions. The following notation is source evidence for the same
record. Use it to check residue identities, modifications and stereochemistry.

{{SEQUENCE_EVIDENCE}}

Prior source-image review issues: {{PRIOR_REVIEW_ISSUES}}

Follow the drawn backbone through each residue and closure. Include each
visible linker, side chain, modified residue and stereochemical bond. Do
not infer an attachment, ring closure or stereoisomer that the drawing and
sequence evidence cannot establish.
Check each stereocenter against the direction of the source wedge and the
neighbor order in the returned SMILES. A wedge on an implicit hydrogen
represents the opposite direction from a wedge on the corresponding side chain.

Return smiles, atom_positions, confidence and evidence in a JSON object.
Use one [x,y] pair per atom in SMILES parse order, excluding implicit
hydrogens, with both axes running from 0 to 1000 and the origin at the top
left of the whole crop. Confidence is high, medium or low. If a complete
structure is ambiguous, return an empty SMILES and empty atom_positions,
and identify the unresolved evidence.
