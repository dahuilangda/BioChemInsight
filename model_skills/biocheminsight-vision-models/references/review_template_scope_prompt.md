For each boxed template on the source page, read the printed text and the
layout that governs that specific drawing.

{{TEMPLATES}}

Use open_scope when the source gives variable definitions or refers to
compounds without assigning every site for individual members on this page.
Use enumerated_members when the source explicitly assigns the sites and
identifiers for concrete members of that template. List every such identifier.
Use unresolved when the source or ownership is unclear. Keep separate
scaffolds, tables and scheme steps in their own scope. Do not generate
members by combining allowed substitutions.

Return a JSON object with a templates array. Give each supplied reference
exactly once, using fields ref, scope, member_ids and evidence. Copy
member identifiers as printed and quote the caption, legend or statement
that establishes the reported scope.
