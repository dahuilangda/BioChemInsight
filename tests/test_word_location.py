import json
from pathlib import Path

import pytest

from utils import measurement_evidence as evidence
from utils import word_locator as locator

FIXTURES = Path(__file__).parent / 'fixtures'
LAYOUT = json.loads((FIXTURES / 'ocr_layout_268.json').read_text())
WORDS = json.loads((FIXTURES / 'ppocr_words_268.json').read_text())
PAGE = (LAYOUT['width'], LAYOUT['height'])
WORDS_IN_LAYOUT = locator.layout_words(WORDS, WORDS['image_size'], PAGE)
TABLES = {block['block_id']: tuple(block['block_bbox']) for block in LAYOUT['parsing_res_list'] if block['block_label'] == 'table'}


def box(block, subject, value):
    found = locator.locate_cell(subject, value, TABLES[block], WORDS_IN_LAYOUT)
    return locator.to_page(found[1], PAGE) if found else None


@pytest.mark.parametrize('block,subject,value', [
    (6, '1', 'B'), (6, '9', 'D'), (6, '10', 'D'), (6, '33', 'C'), (7, '36', 'C'), (7, '71', 'D'),
    (8, '72', 'D'), (8, '300', 'A'), (2, '83', '320'), (2, '89', '8.1'),
])
def test_every_printed_result_is_located_to_its_own_word(block, subject, value):
    located = box(block, subject, value)
    assert located is not None
    assert 0 <= located[0] < located[2] <= 1 and 0 <= located[1] < located[3] <= 1
    assert located[2] - located[0] < .05 and located[3] - located[1] < .03


def test_a_repeated_value_in_the_same_column_is_told_apart_by_its_subject():
    assert box(6, '9', 'D') != box(6, '10', 'D')
    assert box(6, '9', 'D')[1] < box(6, '10', 'D')[1]


@pytest.mark.parametrize('block,subject,value', [(6, '36', 'C'), (6, '9', 'C'), (7, '300', 'A'), (6, '9', 'B')])
def test_a_value_the_block_does_not_print_is_not_located(block, subject, value):
    assert box(block, subject, value) is None


def test_word_boxes_are_taken_into_the_layout_coordinate_system():
    word = next(w for w, _ in WORDS_IN_LAYOUT if w == '83')
    raw = next(b for t, b in zip(WORDS['texts'], WORDS['boxes']) if t == '83')
    assert raw == [563, 243, 587, 279]
    assert locator.same_value(word, '83')
    first = WORDS_IN_LAYOUT[0][1]
    assert first[2] <= PAGE[0] and first[3] <= PAGE[1]


def answer(tables, gaps=None):
    return json.dumps({'tables': tables, 'gaps': gaps or [], 'no_result_evidence': ''})


def result_table(rows):
    column = {'ocr_column': 1, 'endpoint': 'SPR KD', 'target': 'DLL3', 'unit': '', 'source_kind': 'experimental',
              'conditions': '', 'header_evidence': 'SPR KD'}
    return {'caption': 'Table 8', 'notes': [], 'columns': [column], 'rows': [
        {'ocr_row': index, 'compound_id': subject, 'values': [value], 'sequence_ref': '', 'sequence_reference_evidence': '', 'parameter': ''}
        for index, subject, value in rows]}


def read_page(tmp_path, monkeypatch, replies, words=None, word_error=None):
    import fitz
    from PIL import Image
    image = tmp_path / 'page.png'
    Image.new('RGB', (1487, 2103), 'white').save(image)
    with fitz.open() as document:
        document.new_page(width=595, height=842)
        document.save(tmp_path / 'source.pdf')
    (tmp_path / 'assay_layout').mkdir()
    (tmp_path / 'assay_layout' / '1.json').write_text(json.dumps(LAYOUT))
    asked = []

    def run(*, task_name, prompt, parser, image_files, **kwargs):
        asked.append(prompt)
        return parser(replies[len(asked) - 1])

    def fetch(path, server_url, **options):
        if word_error:
            raise word_error
        return words

    monkeypatch.setattr('utils.llm_utils.run_vision_json_task', run)
    monkeypatch.setattr('utils.paddleocr_client.fetch_word_boxes', fetch)
    return evidence.read_measurement_page(str(tmp_path / 'source.pdf'), 1, audit_path=str(tmp_path / 'model_calls.jsonl')), asked


def test_confirmed_values_carry_the_word_box_of_their_printed_value(tmp_path, monkeypatch):
    result, _ = read_page(tmp_path, monkeypatch, [
        answer([]),
        answer([result_table([(2, '1', 'B'), (5, '9', 'D'), (6, '10', 'D')])]),
        answer([result_table([(2, '36', 'C')])]),
        answer([result_table([(15, '300', 'A')])]),
        answer([]),
    ], words=WORDS)
    cells = {(cell['subject_id'], cell['value']): cell for record in result['records'] for cell in record['observations']}
    assert set(cells) == {('1', 'B'), ('9', 'D'), ('10', 'D'), ('36', 'C'), ('300', 'A')}
    assert cells[('9', 'D')]['source_cell']['box'] == pytest.approx(box(6, '9', 'D'), abs=2 / PAGE[0])
    assert cells[('9', 'D')]['source_bbox'] == pytest.approx([value / (PAGE[0] if index % 2 == 0 else PAGE[1]) for index, value in enumerate(LAYOUT['parsing_res_list'][6]['block_bbox'])])
    assert cells[('300', 'A')]['source_cell']['box'] == pytest.approx(box(8, '300', 'A'), abs=2 / PAGE[0])
    assert not [gap for gap in result['gaps'] if 'Position not located' in gap]


def test_a_value_without_a_printed_word_keeps_its_block_and_reports_the_position(tmp_path, monkeypatch):
    without = {'texts': [text for text in WORDS['texts'] if text != 'D'], 'boxes': [box for text, box in zip(WORDS['texts'], WORDS['boxes']) if text != 'D']}
    result, _ = read_page(tmp_path, monkeypatch, [
        answer([]), answer([result_table([(5, '9', 'D')])]), answer([]), answer([]), answer([]),
    ], words={**without, 'image_size': WORDS['image_size']})
    cell = result['records'][0]['observations'][0]
    assert cell['value'] == 'D' and 'source_cell' not in cell
    assert cell['source_bbox'] == pytest.approx([value / (PAGE[0] if index % 2 == 0 else PAGE[1]) for index, value in enumerate(LAYOUT['parsing_res_list'][6]['block_bbox'])])
    assert result['gaps'] == ['Position not located on page 1: 9 · DLL3 · SPR KD · D']


def test_the_reading_survives_an_unavailable_word_service(tmp_path, monkeypatch):
    import requests
    result, asked = read_page(tmp_path, monkeypatch, [
        answer([]), answer([result_table([(5, '9', 'D')])]), answer([]), answer([]), answer([]),
    ], word_error=requests.ConnectionError('refused'))
    assert len(asked) == 5
    cell = result['records'][0]['observations'][0]
    assert cell['value'] == 'D' and 'source_cell' not in cell
    assert result['gaps'] == ['Word boxes are unavailable: refused']


def test_a_page_without_an_ocr_layout_skips_the_word_service(tmp_path, monkeypatch):
    import fitz
    with fitz.open() as document:
        document.new_page(); document.save(tmp_path / 'source.pdf')
    called = []
    monkeypatch.setattr('utils.paddleocr_client.fetch_word_boxes', lambda *args, **kwargs: called.append(1))
    monkeypatch.setattr('utils.llm_utils.run_vision_json_task', lambda *, prompt, parser, **kwargs: parser(answer([])))
    result = evidence.read_measurement_page(str(tmp_path / 'source.pdf'), 1, audit_path=str(tmp_path / 'model_calls.jsonl'))
    assert result['gaps'] == ['Word boxes are unavailable: no OCR layout or server.'] and not called
