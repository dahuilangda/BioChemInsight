from __future__ import annotations

import re
import unicodedata
from html.parser import HTMLParser

MAX_CELLS = 2500


class _TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables = []
        self._table = None
        self._row = None
        self._cell = None

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag == 'table':
            self._table = []
        elif tag == 'tr' and self._table is not None:
            self._row = []
        elif tag in {'td', 'th'} and self._row is not None:
            attr = {str(key).lower(): value for key, value in attrs}
            self._cell = {'text': [], 'colspan': _span(attr.get('colspan')), 'rowspan': _span(attr.get('rowspan'))}

    def handle_data(self, data):
        if self._cell is not None:
            self._cell['text'].append(data)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in {'td', 'th'} and self._cell is not None:
            self._row.append({'text': ' '.join(''.join(self._cell['text']).split()),
                              'colspan': self._cell['colspan'], 'rowspan': self._cell['rowspan']})
            self._cell = None
        elif tag == 'tr' and self._row is not None:
            self._table.append(self._row)
            self._row = None
        elif tag == 'table' and self._table is not None:
            self.tables.append(self._table)
            self._table = None


def _span(value):
    try:
        number = int(value)
    except (TypeError, ValueError):
        return 1
    return number if number > 0 else 1


def parse_tables(html):
    parser = _TableParser()
    parser.feed(str(html or ''))
    return parser.tables


def expand_grid(rows):
    grid, pending, width = [], {}, 0
    for row in rows:
        cells, column = [], 0
        for cell in row:
            while column in pending:
                cells.append({'text': pending[column][0], 'row': pending[column][1], 'colspan': 1, 'rowspan': 1})
                if pending[column][1] > 1:
                    pending[column] = (pending[column][0], pending[column][1] - 1)
                else:
                    del pending[column]
                column += 1
            for offset in range(cell['colspan']):
                cells.append({'text': cell['text'] if offset == 0 else '', 'row': cell['rowspan'], 'colspan': cell['colspan'] if offset == 0 else 0, 'rowspan': cell['rowspan']})
                if cell['rowspan'] > 1:
                    pending[column] = (cell['text'], cell['rowspan'] - 1)
                column += 1
        while column in pending:
            cells.append({'text': pending[column][0], 'row': pending[column][1], 'colspan': 1, 'rowspan': 1})
            if pending[column][1] > 1:
                pending[column] = (pending[column][0], pending[column][1] - 1)
            else:
                del pending[column]
            column += 1
        width = max(width, len(cells))
        grid.append(cells)
    for cells in grid:
        cells.extend({'text': '', 'row': 1, 'colspan': 0, 'rowspan': 1} for _ in range(width - len(cells)))
    return grid


def fold(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', str(text or '')).replace('$', '').replace('\\', '')).strip().casefold()


class OcrTable:
    def __init__(self, index, block_id, grid, bbox, context):
        self.index = index
        self.block_id = block_id
        self.grid = grid
        self.bbox = bbox
        self.context = context
        self.text = [[fold(cell['text']) for cell in row] for row in grid]

    @property
    def rows(self):
        return len(self.grid)

    @property
    def columns(self):
        return len(self.grid[0]) if self.grid else 0

    def cell(self, row, column):
        return self.grid[row][column]['text'] if 0 <= row < self.rows and 0 <= column < self.columns else ''

    def phrase(self, row, column, value):
        cells = [cell['text'] for cell in self.grid[row]] if 0 <= row < self.rows else []
        if column + 1 < len(cells) and cells[column + 1]:
            return f'{value} {cells[column + 1]}'
        left = [text for text in cells[:column] if text and text != value]
        return f'{left[-1]} {value}' if left else value


def prints(cell_text, value):
    text = re.sub(r'[^\w+<>≤≥]', '', unicodedata.normalize('NFKC', str(value or '')).lower())
    return bool(text) and re.search(rf'(?<!\w){re.escape(text)}(?!\w)', cell_text) is not None


def normalise_bbox(bbox, width, height):
    if not (width and height) or not isinstance(bbox, list) or len(bbox) != 4:
        return None
    if not all(isinstance(v, (int, float)) for v in bbox) or not (0 <= bbox[0] < bbox[2] <= width and 0 <= bbox[1] < bbox[3] <= height):
        return None
    return [bbox[0] / width, bbox[1] / height, bbox[2] / width, bbox[3] / height]


def reading_units(layout):
    if not isinstance(layout, dict) or not layout.get('parsing_res_list'):
        return []
    blocks = [block for block in layout['parsing_res_list'] if isinstance(block, dict)]
    units = []
    for block in blocks:
        if block.get('block_label') != 'table':
            continue
        grids = [expand_grid(rows) for rows in parse_tables(block.get('block_content'))]
        grids = [grid for grid in grids if grid and len(grid[0]) >= 2]
        if not grids:
            continue
        bbox = normalise_bbox(block.get('block_bbox'), layout.get('width'), layout.get('height'))
        if bbox is None:
            continue
        preceding = ' '.join(str(item.get('block_content') or '') for item in blocks if item.get('block_id', 0) < block.get('block_id', 0)
                             and item.get('block_label') in {'text', 'title', 'table_title'})
        rows = sum(len(grid) for grid in grids)
        columns = max(len(grid[0]) for grid in grids)
        if rows * columns > MAX_CELLS or len(grids) > 1:
            continue
        units.append(OcrTable(len(units), block.get('block_id'), grids[0], bbox, preceding[-3000:]))
    return units
