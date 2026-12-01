Task
Read the chemical structure from the highlighted image and output its SMILES
notation and trace each atom position on the same image. The image contains a fragment or substituent structure with a wavy
bond or R-group label indicating an attachment point. Represent the attachment
point with the wildcard atom `*` in the SMILES.

Rules
1. Read the structure exactly as drawn in the highlighted region.
2. Include every visible atom, bond, ring, and stereodescriptor.
3. Represent the attachment point (wavy bond, star, or R label) as `*`.
4. Output only valid SMILES that can be parsed by RDKit.
5. Give one coordinate pair per atom, in SMILES parse order, including the
   attachment endpoint and excluding implicit hydrogens. Trace label centers,
   bond junctions and endpoints in the original crop. Use 0 to 1000 on each
   axis, with the origin at the top left of the entire crop.
6. If the drawing cannot be read unambiguously, return an empty SMILES and
   an empty coordinate list.

Output contract
Return only one JSON object:
```json
{
  "smiles": "the SMILES string with * for attachment point",
  "atom_positions": [],
  "confidence": "high|medium|low",
  "evidence": "short description of the atoms and bonds read from the image"
}
```