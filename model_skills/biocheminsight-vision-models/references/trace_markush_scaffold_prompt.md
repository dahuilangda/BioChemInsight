Read the molecular graph on this scaffold crop. Retain the location and
printed identifier of each variable attachment. Encode a numbered R label
as an isotope-numbered wildcard atom. The expected sites for this crop are
{{VARIABLES}}. Use only the sites supported by the visible labels and bonds.

Return a JSON object with smiles, atom_positions, confidence and evidence.
Give one [x,y] pair per atom in SMILES parse order, including variable label
centers and excluding implicit hydrogens. Each axis is 0 to 1000 relative to
the whole crop, with the origin at the top left. Confidence is high, medium
or low. If the scaffold or attachment labels are ambiguous, return an empty
SMILES and empty atom_positions and describe the missing evidence.
