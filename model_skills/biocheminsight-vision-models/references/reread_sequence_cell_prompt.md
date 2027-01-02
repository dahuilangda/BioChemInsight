Task
Transcribe exactly the sequence printed in this cell of a sequence table, shown at high
resolution. Other passes read the cell as the candidates below and a text OCR read it as the
print; they disagree. Decide from the image alone: every residue, modification, terminal group
and ring-closure annotation as printed, nothing else. A reading is only right when the image
prints it.

Candidates from other passes:
{{CANDIDATES}}

Return one JSON object {"sequence_one_letter": str, "sequence_text": str}. Fill
sequence_one_letter with the residues when the cell prints a plain unmodified one-letter
sequence and leave sequence_text empty. Otherwise leave sequence_one_letter empty and copy
the printed notation into sequence_text, including caps such as Ac- and CONH2, modified
residues in parentheses and closures such as [Cyc(5,11)] or C(3). Copy no identifier,
number or neighbouring cell. Return JSON only.
