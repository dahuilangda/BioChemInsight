# Plan Markush evidence relationships

Page context: {{PAGE_CONTEXTS_JSON}}

Structure candidates: {{STRUCTURE_CANDIDATES_JSON}}

Identify the scaffold, its variable labels and the source region that establishes each substitution. For tables, follow the title, headings and row sequence across pages. Inherit labels or a scaffold only while that table continues. Reset the scope at a change of scaffold, table or variable mapping.

Create one relationship per drawn fragment and variable. Use the compound identifier visible in the same row or structure context. Link a fragment only to the variable that owns its cell or drawing. Keep text assignments in their own scope. A text entry may identify a substituent but does not provide a drawing or an attachment atom. Never assign one crop to several variables, pair a scaffold with itself, or infer a structure for missing evidence. If a relationship is ambiguous, use assembly_status uncertain for visual review.

Return one JSON object with `pages` and `relationships`.

- Each page has `page`, `role`, `use_prior_markush_context`, `context_source_page`, `confidence`, and `reason`. Include every input page. Use roles `markush_scaffold`, `fragment_table`, `continuation`, `complete_compound`, `non_structure`, or `unknown`. Use a null context source when no page is inherited.
- Each relationship has `record_id`, `compound_id`, `compound_id_source`, `source_pages`, `scaffold_ref`, `fragment_refs`, `variable_positions`, `assembly_status`, `pose_consistency`, `confidence`, and `reason`. Use the visible identifier or `None`. Use identifier sources `row_label`, `local_label`, `heading`, `caption`, `inherited_context`, `none`, or `unknown`.
- A fragment reference must point to separate drawn fragment evidence for the stated row and site. Never reuse the scaffold reference as a fragment. Leave fragment references empty when there is only text evidence or no grounded drawing.
- Use `ready` only with a scaffold or inherited scaffold context, a nonempty list of fragment references, the corresponding variable labels, and a source page. Use uncertain for a text-only assignment. Otherwise use `needs_context`, `uncertain`, or `not_applicable`. Use pose values `consistent`, `inconsistent`, `not_applicable`, or `unknown` and confidence values `high`, `medium`, or `low`. Do not return SMILES or assay data.
