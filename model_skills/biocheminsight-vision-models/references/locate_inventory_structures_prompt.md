Locate the complete structure drawing owned by each requested subject on this source page.
Use the printed label and the layout that links it to the drawing. A descriptive name
for an unlabeled template does not establish a printed subject identifier. The requested subjects
are {{SUBJECTS}}.

Return a JSON object with a regions array containing one region per requested subject.
Use subject for the exact requested name and box for the crop bounds with four integer coordinates ordered left, top, right, bottom on a
0–1000 grid relative to the entire supplied image. Include the complete drawing
with a small margin outside the outermost bonds and atom labels, excluding neighboring compounds.
Return a box only for a drawing that depicts the requested subject independently. A shared
template and its substitution legend do not constitute separate drawings. Use an empty box
when the requested subject lacks an independent drawing or ownership cannot be established.
