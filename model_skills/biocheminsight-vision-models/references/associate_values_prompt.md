Task
This page prints result values in rows that carry no compound identifier. Each red numbered
badge marks one such row, beside the printed values it holds; each blue numbered badge marks
one structure drawing extracted from this page. Decide which structure each row's values
describe.

Rows, with the values printed in each:
{{ROWS_JSON}}

Structures extracted from this page:
{{STRUCTURES_JSON}}

Decision rules
1) Judge from the page: the table's row alignment, the cell that holds the drawing, captions,
headings and nearby text. Values belong to the structure printed in their own row unless the
page shows otherwise, for example values listed under a drawing or beside a scheme.
2) Return one entry for every row. structure is the number of the blue badge that row's
values describe, or null when the page does not establish one, such as a row of controls,
reference compounds or totals. Never guess.
3) Judge only what this page prints. A structure that a row's values cannot be tied to on
this page is null.
Return {"rows": [{"row": 1, "structure": 1 or null}, ...]} as JSON only.
