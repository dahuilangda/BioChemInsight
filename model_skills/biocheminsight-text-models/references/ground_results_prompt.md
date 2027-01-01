Ground each extracted result on the printed page.

Every printed word has been numbered in reading order, one line per printed line:

{{TRANSCRIPT}}

Results read from this page. Each names its subject, the column it was read from and its value.

{{RESULTS}}

For every result return the number of the one word that prints its value. Find the row of the
subject, then the cell of that column within the row: other cells of the same row may print the
same character, so choose by the column, counting cells from the row identifier, and never by
the value alone. A subject printed across the columns of its table is still the row identifier of
its results. Return null when no numbered word prints the value; never guess a number.

Return one JSON object {"grounding": [{"word_id": N or null}, ...]} with exactly one entry per result, in the
order given. No Markdown, no extra keys.
