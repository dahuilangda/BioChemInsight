{{STRUCTURE_VIEW}}

## Task

Read what the document prints for the subject drawing: its identifier, its chemical name, the text attached to it and the results measured for it.

{{> rules/ownership}}

{{> rules/page_identifier}}

{{> rules/record}}

## Settling the reading

If the association is ambiguous, or the identifier is incomplete, illegible or not in this view, leave the identifier empty, report identifier_source "unresolved" and state the reason in gap; report name_source "unresolved" for a name in the same doubt. A drawing for which no identifier is printed has an empty identifier and identifier_source "none"; a drawing for which no name is printed has an empty name and name_source "none".

{{> rules/name}}

{{> rules/observation}}

Cite the indexed crop of each observed value on the marked page. If its location is uncertain, omit the observation and describe the gap.

## Output

Return JSON with exactly these fields:
{
 "compound_id": "verbatim printed identifier for this drawing, or empty",
 "identifier_source": "drawing|heading|none|unresolved",
 "name": "verbatim chemical name printed for this drawing, or empty",
 "name_source": "drawing|heading|none|unresolved",
 "annotation_text": "verbatim text attached to this drawing other than its identifier and name",
 "confidence": "high|medium|low",
 "observations": [{"subject_id": "same printed identifier", "endpoint": "visible measurement endpoint",
   "target": "visible biological target or empty", "unit": "visible unit or empty",
   "value": "verbatim value including comparison and uncertainty, without the unit",
   "source_kind": "experimental|predicted|calculated|unknown", "evidence": "verbatim supporting text",
   "source_id": 1}],
 "gap": "why the identifier is unresolved, or empty"
}
