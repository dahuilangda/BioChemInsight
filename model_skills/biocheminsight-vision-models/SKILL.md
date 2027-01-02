---
name: biocheminsight-vision-models
description: Use when a BioChemInsight vision model reads a document page or a structure image, to find the pages that hold structures, sequences or measured results, to classify structure candidates, to read the identifier, name and measured results of a structure from its page, to review Markush evidence, or to audit assay cells.
---

# BioChemInsight Vision Models

Model-facing reading tasks of BioChemInsight. Each call sends the model one text: the contract of the task with the rule modules that contract includes. The model loads nothing itself.

This skill inherits the shared conventions of `biocheminsight-model-common` and adds the vision tasks.

## Levels

1. This file: scope, the rules of the tasks, the rule modules and views, and the catalogue of tasks.
2. `references/<task>_prompt.md`: what one task reads, in which order, and the object it returns. A context fragment (`review_measurement_scope.md`, `sequence_page_text_context.md`) is wrapped around or appended to a contract by the code that calls the task.
3. `references/rules/` and `references/views/`: rules and view descriptions, written once for every task that needs them. A contract includes a rule module with `{{> rules/<name>}}`; the code that calls a task names the view it shows.

Run settings are in `references/runtime.json`. Output shapes are in `references/output_schemas.json`; a contract that states its own object carries it in its text.

## Scope

- Pages that hold structures, sequences or measured results
- Structure candidates, their boundaries and their recognition
- Identifier, name, role and measured results of a structure
- Markush scaffolds, fragments, substituent cells and their assembly
- Peptide and residue sequences

## Rules shared by every task

1. Visible evidence only: nothing is completed from chemistry, document order, earlier answers or neighboring records.
2. Printed text is transcribed as printed, never normalized, interpreted or completed.
3. What belongs to another drawing, record, row or cell is never read for the subject.
4. What the image does not settle is reported as unsettled, with its reason and a lowered confidence, never as a guess.
5. The returned object carries exactly the fields of the task contract.

## Rules of particular tasks

- A cropped or ambiguous candidate is not a complete compound; an explicit variable placeholder or variable bond is Markush.
- Page detection returns one decision for every page supplied.
- An assay-cell audit reports only the requested cells, with the value, unit and symbol visible in each.
- Markush assembly evidence is layered: text assignment, visual attachment and graph evidence are distinct.
- A structure without an identifier is reported without one, in the form its contract names; from a structure image that is `COMPOUND_ID="None"` with `ID_SOURCE="none"`.
- `identifier_source` and `name_source` of a structure reading name where each was read: "drawing" for what is printed with the drawing or in its table row, "heading" for what is read from the heading of its record, "none" when nothing is printed, "unresolved" when the reading is in doubt.
- A structure is read without being told its role. Whether a record heading may name it is settled by the code that calls the task, by the view it shows and by the role read from its page when the page holds several drawings: a reactant, a reagent or an intermediate keeps only what is printed with its own drawing.
- A drawing between two arrows is read as an intermediate. Whether it is a compound of the document is settled by the code that calls the task with the label printed for it: the label of a compound makes it a product; a label that names an intermediate, a preparation or an embodiment does not.

## Rule modules and views

- `rules/ownership.md`: which printed text belongs to a drawing.
- `rules/identifier.md`: what an identifier is, how it is transcribed and what is never one.
- `rules/page_identifier.md`: the identifier of a drawing read from its page: where it is printed and the source it is reported from.
- `rules/record.md`: the heading under which a page reading takes up records and schemes; it carries no rule text. The rule is stated by the view: the spread view carries the rule of a record that continues from the page before, and the page view leaves the section empty.
- `rules/name.md`: where a chemical name is read from, how it is transcribed and the source it is reported from.
- `rules/observation.md`: what a measured result reports.
- `rules/role.md`: the role of a drawing in what its page draws around it.
- `views/page.md`: one page with the subject drawing marked.
- `views/spread.md`: a page with the page before it, and the rule for a record that continues from it.
- `views/following.md`: a page with the page after it, for a record or heading that runs on to the next page.
- `views/generic.md`: added when the classifier typed the subject as a generic structure.

## Catalogue

Pages and candidates
- `detect_structure_pages_prompt.md`: pages that show structure drawings, from a contact sheet.
- `review_structure_pages_prompt.md`: second reading of candidate structure pages.
- `detect_sequence_pages_prompt.md`: pages that show printed residue sequences.
- `extract_page_entities_prompt.md`, `sequence_page_text_context.md`, `sequence_print_witness.md`: structures, their identifiers and names, variable sites and sequences of one page, for the SAR harness, with the text layer and the OCR reading of that page as second views.
- `classify_structure_candidate_prompt.md`: type of a candidate image.
- `classify_structure_crop_check_prompt.md`, `classify_structure_border_review_prompt.md`: whether a candidate is cut by its boundary.
- `review_structure_box_completeness_prompt.md`: whether a box holds exactly one complete structure for recognition.

Recognition of a drawing
- `read_structure_pose_prompt.md`, `trace_markush_scaffold_prompt.md`, `read_fragment_smiles_prompt.md`: structure, scaffold or fragment of a crop with the position of every atom.
- `read_peptide_source_graph_prompt.md`: molecular graph of a peptide drawing with the position of every atom.
- `review_structure_confidence_pose_prompt.md`: whether two depictions of a structure agree atom by atom.

Identifier, name and role
- `local_structure_evidence_prompt.md`: identifier, name, attached text and measured results of one structure, read from its whole page. Rules: ownership, page_identifier, record, name, observation. Views: page, spread; generic for a structure typed as a generic structure.
- `structure_role_prompt.md`: the role of one structure, read from its whole page. Rules: role.
- `structure_to_id_prompt.md`: identifier and role from a structure image. Rules: identifier.
- `review_structure_id_prompt.md`, `review_structure_primary_id_prompt.md`, `review_label_only_structure_role_prompt.md`: second readings built on the structure image contract.

Markush structures
- `review_markush_fragment_candidate_prompt.md`, `review_markush_fragment_pose_prompt.md`: visual evidence of a fragment and its attachment.
- `pair_fragments_with_scaffold_prompt.md`, `review_assembled_structure_prompt.md`: pairing of fragments with a scaffold and verification of an assembly.
- `locate_inventory_structures_prompt.md`, `match_compound_captions_prompt.md`, `review_template_scope_prompt.md`: drawings, captions and template scope of a page in the SAR harness.

Sequences
- `extract_sequence_table_prompt.md`: sequence table of a page.
- `reread_sequence_cell_prompt.md`: one sequence cell at high resolution when its readings disagree.

Measured results
- `discover_measurement_page_prompt.md`, `review_measurement_scope.md`: whether a page holds measured results and which endpoints.
- `read_measurement_table_prompt.md`: result records of a page.
- `review_measurement_records_prompt.md`: second reading of the result records of a page, against its image and its transcript.
- `associate_values_prompt.md`: which extracted structure the values of an identifier-less row describe, read from the whole page.
- `review_assay_values_prompt.md`: audit of requested cells of an assay table.
- `describe_assays_prompt.md`: what each measured-results column of a document measures, read from its passages; a text task without an image.
