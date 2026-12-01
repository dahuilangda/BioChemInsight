Read the molecular graph on this scaffold crop. Retain the location and
printed identifier of each variable attachment. Encode a numbered R label
as an isotope-numbered wildcard atom. Upstream site hints are {{VARIABLES}}. Use only sites supported by visible
labels and bonds, including any visible site missing from the hints.

Return a JSON object with smiles, atom_positions, confidence and evidence.
Give one [x,y] pair per atom in SMILES parse order, including variable label
centers and excluding implicit hydrogens. Each axis is 0 to 1000 relative to
the whole crop, with the origin at the top left. Confidence is high, medium
or low. If the scaffold or attachment labels are ambiguous, return an empty
SMILES and empty atom_positions and describe the missing evidence.

For an explicitly printed condensed group, give its visible anchor a
position and use null for atoms internal to the label. Include an
abbreviations entry with the exact label and zero-based atom_indices,
with the visible attachment-side atom first.
