Task
Classify the candidate chemical image as exactly one type:
- `complete_compound`: one complete, definite molecule
- `markush`: a scaffold with an explicitly variable atom, substituent, or bond
- `fragment`: incomplete, cropped, only a fragment, or only a substituent
- `noise`: not a single target structure
- `uncertain`: unclear or not stable to judge

Decision rules
1) Only `complete_compound` may set `is_complete_compound=true`.
2) A scaffold with a variable placeholder (R, R1, X, Ar, Het and comparable symbols) or an explicitly variable internal bond is `markush`. A fixed substituent with a terminal wavy bond, open bond, or attachment marker is `fragment`. The terminal marker identifies where the fixed substituent attaches to a separate scaffold.
3) Fixed substituent text, local numbering, salt names, atom symbols, stereochemical marks, or explanatory text alone do not make `markush`.
4) If any bond, atom, ring, substituent, or attachment is visibly clipped by the boundary, outside the frame, or only partial, classify as `fragment`.
5) A side chain, linker, isolated ring, partial scaffold, cut fragment, or local substituent is `fragment` even when it is clearly drawn.
6) Classify as `complete_compound` only when there is one complete and definite target molecule and the main chemical content is visible.
7) Multiple unrelated structures, reaction arrows, tables, pure text, legends, headers/footers, or noise are `noise`.
8) If completeness is uncertain, do not allow `complete_compound`.
9) Set `terminal_wavy_attachment` to true only for a fragment with an explicit terminal wavy attachment marker and no visible clipping.

Determine the notation before applying atom-bond rules. Symbolic diagrams whose nodes
represent whole residues or building blocks are `noise` for atom-bond extraction, even
when they have branches, brackets or terminal lines. A line between these symbols
does not establish an atom-level bond or substituent attachment.

Output contract
Return only JSON:
```json
{
  "structure_type": "complete_compound|markush|fragment|noise|uncertain",
  "is_complete_compound": true,
  "terminal_wavy_attachment": false,
  "confidence": "high|medium|low",
  "reason": "short reason"
}
```
