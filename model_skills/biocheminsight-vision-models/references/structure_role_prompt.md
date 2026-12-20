{{STRUCTURE_VIEW}}

Task
Read the role of the subject drawing in what the page shows.

{{> rules/role}}

Output
Return only JSON:
```json
{
  "role": "final_product|product|intermediate|reactant|reagent_or_condition|table_entry|standalone_compound|unknown",
  "evidence": "short positional evidence"
}
```
