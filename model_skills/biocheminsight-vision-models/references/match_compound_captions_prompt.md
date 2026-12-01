Match printed compound identifiers to full chemical names on the supplied page.
The requested identifiers are {{IDENTIFIERS}}. The page inventory lists these
candidate label and name pairs:

{{CAPTIONS}}

Check the drawing, label and name visually in the same layout. A printed type
word before an identifier may identify the same numbered subject. Preserve
the printed label and do not match different numbered subjects, nearby
captions or parts of an identifier. Return a JSON object with a matches array
of objects containing compound_id and source_label. Copy compound_id from
the requested identifiers and source_label from the verified inventory pair.
Return an empty array when no pair can be verified.
