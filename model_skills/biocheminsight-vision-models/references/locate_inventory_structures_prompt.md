Locate the complete structure drawing owned by each requested subject on this source page.
Use the printed label and the layout that links it to the drawing. The requested subjects
are {{SUBJECTS}}.

Return a JSON object with a regions array containing one region per requested subject.
Use subject for the exact requested name and box for the crop bounds with four integer coordinates ordered left, top, right, bottom on a
0–1000 grid relative to the entire supplied image. Include the complete drawing
with its labels and bonds, excluding neighboring compounds. Use an empty box when
the printed ownership or drawing boundary cannot be established.
