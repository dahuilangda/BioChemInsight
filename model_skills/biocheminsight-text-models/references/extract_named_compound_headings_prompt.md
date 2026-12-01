Find complete chemical names explicitly assigned to the requested compound
identifiers in synthesis headings. Each source line has a page-local number.

Requested identifiers: {{IDENTIFIERS}}

{{PAGES}}

Read wrapped headings as one heading. Report only full names and identifiers
printed together in a synthesis heading. Ignore drawing labels, references to
other compounds, substituent names, measurements and inferred names. Preserve
chemical spelling and punctuation when joining the heading lines. Include the
shortest contiguous source line range that contains the complete name and
identifier. Keep conflicting headings as separate records.

Return one JSON object with a headings array. Each entry has compound_id and
name as strings, and page, first_line and last_line as integers. Return an
empty array when there is no explicit match.
