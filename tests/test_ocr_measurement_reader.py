import json
from pathlib import Path

import pytest

from utils import measurement_evidence as evidence
from utils.ocr_tables import expand_grid, parse_tables, reading_units

LAYOUT = json.loads((Path(__file__).parent / 'fixtures' / 'ocr_layout_268.json').read_text())


def answer(tables, gaps=None):
    return json.dumps({'tables': tables, 'gaps': gaps or [], 'no_result_evidence': ''})


def table(rows, column=None, caption=''):
    column = {'ocr_column': 1, 'endpoint': 'SPR KD', 'target': 'DLL3', 'unit': '', 'source_kind': 'experimental',
              'conditions': '', 'header_evidence': 'SPR KD', **(column or {})}
    return {'caption': caption, 'notes': [], 'columns': [column], 'rows': [
        {'ocr_row': index, 'compound_id': subject, 'values': [{'value': value, 'printed': f'{subject} {value}'}], 'sequence_ref': '', 'sequence_reference_evidence': '', 'parameter': ''}
        for index, subject, value in rows]}


def test_the_page_layout_becomes_one_reading_unit_per_table():
    units = reading_units(LAYOUT)
    assert [(unit.index, unit.block_id, unit.rows, unit.columns) for unit in units] == [(0, 2, 7, 2), (1, 6, 17, 2), (2, 7, 17, 2), (3, 8, 17, 2)]
    assert [round(value, 3) for value in units[1].bbox] == [0.106, 0.556, 0.344, 0.875]
    assert 'Additional SPR studies' in units[1].context and 'Table 8' not in units[0].context.split('Table 8')[0]


def test_a_merged_title_row_and_a_headerless_continuation_expand_from_the_html():
    units = reading_units(LAYOUT)
    assert [cell['text'] for cell in units[1].grid[0]] == ['Table 8: SPR $ K_{{D}} $ Values', '']
    assert units[1].grid[0][0]['colspan'] == 2
    assert [cell['text'] for cell in units[1].grid[1]] == ['Cpd No.', 'SPR $ K_{{D}} $']
    assert [cell['text'] for cell in units[0].grid[0]] == ['83', '320']


def test_rowspan_cells_fill_the_grid():
    grid, = parse_tables('<table><tr><td rowspan="2">a</td><td>b</td></tr><tr><td>c</td></tr><tr><td>d</td><td>e</td></tr></table>')
    grid = expand_grid(grid)
    assert [[cell['text'] for cell in row] for row in grid] == [['a', 'b'], ['a', 'c'], ['d', 'e']]


@pytest.mark.parametrize('html', ['<table><tr><td>only one cell</td></tr></table>', 'not a table', ''])
def test_blocks_without_a_grid_are_not_reading_units(html):
    assert not reading_units({'width': 100, 'height': 100, 'parsing_res_list': [
        {'block_id': 0, 'block_label': 'table', 'block_content': html, 'block_bbox': [0, 0, 50, 50]}]})


def test_a_block_outside_the_page_is_skipped():
    assert not reading_units({'width': 100, 'height': 100, 'parsing_res_list': [
        {'block_id': 0, 'block_label': 'table', 'block_content': '<table><tr><td>a</td><td>b</td></tr><tr><td>c</td><td>d</td></tr></table>',
         'block_bbox': [0, 0, 150, 50]}]})


def test_a_value_the_ocr_cell_does_not_print_is_kept_for_review_and_recorded():
    units = reading_units(LAYOUT)
    result = evidence.parse_measurement_table(answer([
        table([(2, '1', 'B'), (5, '9', 'D'), (6, '10', 'X')])]), unit=units[1])
    assert [(row['compound_id'], row['values'], row['ocr_confirmed']) for row in result['tables'][0]['rows']] == [
        ('1', ['B'], [0]), ('9', ['D'], [0]), ('10', ['X'], [])]
    assert result['gaps'] == ["Value differs from OCR cell r6c1: 'X' (OCR reads 'D')"]


def test_a_citation_outside_the_ocr_grid_is_recorded_not_refused():
    units = reading_units(LAYOUT)
    result = evidence.parse_measurement_table(answer([table([(40, '322', 'B')])]), unit=units[1])
    assert result['tables'][0]['rows'][0]['values'] == ['B']
    assert result['gaps'] == ["OCR row 40 not in the OCR grid (OCR read 17 rows): '322'"]


@pytest.mark.parametrize('column', [{'ocr_column': -1}, {'ocr_column': '1'}])
def test_a_non_integer_or_negative_citation_is_a_contract_error(column):
    units = reading_units(LAYOUT)
    with pytest.raises(ValueError, match='non-negative integer'):
        evidence.parse_measurement_table(answer([table([(2, '1', 'B')], column=column)]), unit=units[1])
    with pytest.raises(ValueError, match='non-negative integer'):
        evidence.parse_measurement_table(answer([table([(-3, '1', 'B')])]), unit=units[1])


def read_page(tmp_path, monkeypatch, replies, layout=LAYOUT):
    from PIL import Image
    image = tmp_path / 'page.png'
    Image.new('RGB', (600, 800), 'white').save(image)
    pdf = tmp_path / 'source.pdf'
    import fitz
    with fitz.open() as document:
        document.new_page(width=600, height=800)
        document.save(pdf)
    (tmp_path / 'assay_layout').mkdir()
    (tmp_path / 'assay_layout' / '1.json').write_text(json.dumps(layout))
    asked = []

    def run(*, task_name, prompt, parser, image_files, **kwargs):
        asked.append((prompt, list(image_files), all(Path(path).is_file() for path in image_files)))
        return parser(replies[len(asked) - 1])

    monkeypatch.setattr('utils.llm_utils.run_vision_json_task', run)
    return evidence.read_measurement_page(str(pdf), 1, audit_path=str(tmp_path / 'model_calls.jsonl')), asked


def test_each_table_and_the_rest_of_the_page_are_read_once(tmp_path, monkeypatch):
    result, asked = read_page(tmp_path, monkeypatch, [
        answer([table([(0, '83', '320')])]),
        answer([table([(2, '1', 'B')], caption='Table 8: SPR KD Values')]),
        answer([]), answer([]),
        answer([], ['Prose states IC50 for compound 12'])])
    assert len(asked) == 5
    assert ['OCR read the table below' in prompt for prompt, _, _ in asked] == [True, True, True, True, False]
    assert 'r0: 83 | 320' in asked[0][0] and 'TABLE T3 (OCR block 8)' in asked[3][0]
    assert '[B5]' in asked[4][0] and 'source_block' in asked[4][0]
    assert all(present for _, _, present in asked)
    assert [(record['compound_id'], record['observations'][0]['value'], record['observations'][0]['source_bbox']) for record in result['records']] == [
        ('83', '320', reading_units(LAYOUT)[0].bbox), ('1', 'B', reading_units(LAYOUT)[1].bbox)]
    assert result['records'][0]['observations'][0]['ocr_cell'] == {'table': 0, 'row': 0, 'column': 1}
    assert result['window_count'] == 5 and result['window_errors'] == []


def test_a_prose_result_cites_its_block(tmp_path, monkeypatch):
    result, asked = read_page(tmp_path, monkeypatch, [
        answer([]), answer([]), answer([]), answer([]),
        answer([{'caption': '', 'notes': [], 'columns': [
            {'source_block': 5, 'endpoint': 'IC50', 'target': 'DLL3', 'unit': 'nM', 'source_kind': 'experimental', 'conditions': '', 'header_evidence': 'IC50'}],
            'rows': [{'source_block': 5, 'compound_id': '12', 'values': [{'value': '0.4', 'printed': 'IC50 of 0.4 nM'}], 'sequence_ref': '', 'sequence_reference_evidence': '', 'parameter': ''}]}])])
    cell = result['records'][0]['observations'][0]
    block = next(block for block in LAYOUT['parsing_res_list'] if block['block_id'] == 5)
    assert cell['value'] == '0.4' and cell['source_block'] == 5 and cell['ocr_cell'] is None
    assert cell['source_bbox'] == pytest.approx([value / (LAYOUT['width'] if index % 2 == 0 else LAYOUT['height']) for index, value in enumerate(block['block_bbox'])])


def test_a_page_without_ocr_tables_is_read_as_one_request(tmp_path, monkeypatch):
    layout = {'width': 100, 'height': 100, 'parsing_res_list': [
        {'block_id': 0, 'block_label': 'text', 'block_content': 'Compound 4 had an IC50 of 3 nM.', 'block_bbox': [0, 0, 100, 20]}]}
    result, asked = read_page(tmp_path, monkeypatch, [answer([], ['Nothing located'])], layout)
    assert len(asked) == 1 and '[B0] Compound 4 had an IC50 of 3 nM.' in asked[0][0]
    assert result['records'] == [] and 'Nothing located' in result['gaps']


def test_a_failed_table_request_is_reported_and_the_rest_of_the_page_is_kept(tmp_path, monkeypatch):
    from utils.model_harness import ModelRequestError
    replies = [ModelRequestError('bad gateway', status=502), answer([table([(2, '1', 'B')])]), answer([]), answer([]), answer([])]

    def run(*, task_name, prompt, parser, image_files, **kwargs):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return parser(reply)

    monkeypatch.setattr('utils.llm_utils.run_vision_json_task', run)
    from PIL import Image
    import fitz
    Image.new('RGB', (600, 800), 'white').save(tmp_path / 'page.png')
    with fitz.open() as document:
        document.new_page(); document.save(tmp_path / 'source.pdf')
    (tmp_path / 'assay_layout').mkdir()
    (tmp_path / 'assay_layout' / '1.json').write_text(json.dumps(LAYOUT))
    result = evidence.read_measurement_page(str(tmp_path / 'source.pdf'), 1, audit_path=str(tmp_path / 'model_calls.jsonl'))
    assert [record['compound_id'] for record in result['records']] == ['1']
    assert [(error['source_region'], error['error_type']) for error in result['window_errors']] == [('ocr:table', 'provider_error')]


def test_the_reviewer_sees_the_ocr_reading_and_the_image_decides(tmp_path, monkeypatch):
    cells = [{'subject_id': '9', 'parameter': '', 'value': 'D', 'endpoint': 'SPR KD', 'target': 'DLL3', 'unit': '', 'conditions': '',
              'source_kind': 'experimental', 'header_evidence': 'SPR KD', 'evidence': '9',
              'ocr_cell': {'table': 1, 'row': 5, 'column': 1}}]
    seen = {}

    def run(*, task_name, prompt, parser, **kwargs):
        seen['prompt'] = prompt
        return parser(json.dumps({'records': [{'cell_id': 'c1', 'supported': True, 'field': '', 'printed': '', 'issue': '',
                                                'evidence': ['9 D']}], 'omissions': []}))

    monkeypatch.setattr('utils.llm_utils.run_vision_json_task', run)
    import fitz
    from PIL import Image
    with fitz.open() as document:
        document.new_page(); document.save(tmp_path / 'source.pdf')
    image = tmp_path / 'page.png'
    Image.new('RGB', (600, 800), 'white').save(image)
    (tmp_path / 'assay_layout').mkdir()
    (tmp_path / 'assay_layout' / '1.json').write_text(json.dumps(LAYOUT))
    issues, omissions, unverified = evidence.review_measurement_records(str(tmp_path / 'source.pdf'), 1, [{'observations': cells}],
                                                            audit_path=str(tmp_path / 'model_calls.jsonl'), page_image=str(image))
    assert issues == [] and omissions == [] and unverified == []
    assert '"ocr_printed": "r5c1: \'D\', subject cell: \'9\'"' in seen['prompt']
    assert 'witness, not the judge' in seen['prompt']
    assert '"ocr_agrees": false, "word_located": false' in seen['prompt']
