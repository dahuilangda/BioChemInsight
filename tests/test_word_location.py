import json
from pathlib import Path

import pytest

from utils import measurement_evidence as evidence
from utils import word_locator as locator
from utils.ocr_tables import reading_units

FIXTURES = Path(__file__).parent / 'fixtures'


def page(name):
    layout = json.loads((FIXTURES / f'ocr_layout_{name}.json').read_text())
    words = json.loads((FIXTURES / f'ppocr_words_{name}.json').read_text())
    size = (layout['width'], layout['height'])
    return layout, size, locator.layout_words(words, words['image_size'], size)


LAYOUT, PAGE, WORDS = page('268')
P1_LAYOUT, P1_PAGE, P1_WORDS = page('p1')


def box_of(page_data, phrase, value):
    _, size, words = page_data
    placed = locator.locate_printed(phrase, value, words)
    return locator.to_page(placed['value'], size) if placed else None


@pytest.mark.parametrize('phrase,value', [('9 D', 'D'), ('10 D', 'D'), ('33 C', 'C'), ('300 A', 'A'), ('71 D', 'D'), ('83 320', '320'), ('89 8.1', '8.1')])
def test_a_value_is_placed_by_the_words_printed_around_it(phrase, value):
    box = box_of((LAYOUT, PAGE, WORDS), phrase, value)
    assert box is not None and box[2] - box[0] < .04 and box[3] - box[1] < .02


def test_the_same_value_printed_for_two_subjects_gets_two_different_boxes():
    nine, ten = box_of((LAYOUT, PAGE, WORDS), '9 D', 'D'), box_of((LAYOUT, PAGE, WORDS), '10 D', 'D')
    assert nine[1] < ten[1] and abs(nine[0] - ten[0]) < .002


def test_a_transposed_table_and_prose_are_placed_the_same_way():
    assert box_of((P1_LAYOUT, P1_PAGE, P1_WORDS), '3.408e-010', '3.408e-010')[0] > .6
    assert box_of((P1_LAYOUT, P1_PAGE, P1_WORDS), 'EC50 7.334e-009', '7.334e-009')[0] < .4


@pytest.mark.parametrize('phrase,value', [('D', 'D'), ('C', 'C'), ('nothing like this', '7'), ('1 1', '1')])
def test_a_phrase_that_does_not_identify_one_place_places_nothing(phrase, value):
    assert locator.locate_printed(phrase, value, WORDS) is None


def test_the_placed_value_is_whatever_is_printed_at_the_value_position():
    placed = locator.locate_printed('9 Z', 'Z', WORDS)
    assert placed['value'] == locator.locate_printed('9 D', 'D', WORDS)['value']
    assert placed['phrase'][0] < placed['value'][0] < placed['value'][2] <= placed['phrase'][2]


def test_a_value_the_word_boxes_misread_is_placed_by_its_neighbours_and_the_reviewer_decides():
    import copy
    corrupt = copy.deepcopy(json.loads((FIXTURES / 'ppocr_words_268.json').read_text()))
    after_nine = [index for index, text in enumerate(corrupt['texts']) if text == '9'][-1] + 1
    corrupt['texts'][after_nine] = '0'
    words = locator.layout_words(corrupt, corrupt['image_size'], PAGE)
    assert locator.locate_printed('9 D', 'D', words)['value'] == locator.locate_printed('9 D', 'D', WORDS)['value']
    corrupt['texts'][after_nine - 1] = 'q'
    assert locator.locate_printed('9 D', 'D', locator.layout_words(corrupt, corrupt['image_size'], PAGE)) is None


def answer(tables, gaps=None):
    return json.dumps({'tables': tables, 'gaps': gaps or [], 'no_result_evidence': ''})


def result_table(rows):
    column = {'ocr_column': 1, 'endpoint': 'SPR KD', 'target': 'DLL3', 'unit': '', 'source_kind': 'experimental',
              'conditions': '', 'header_evidence': 'SPR KD'}
    return {'caption': 'Table 8', 'notes': [], 'columns': [column], 'rows': [
        {'ocr_row': index, 'compound_id': subject, 'values': [None if value is None else {'value': value, 'printed': phrase}], 'sequence_ref': '', 'sequence_reference_evidence': '', 'parameter': ''}
        for index, subject, value, phrase in rows]}


def read_page(tmp_path, monkeypatch, replies, words=None, word_error=None, layout=None):
    import fitz
    from PIL import Image
    image = tmp_path / 'page.png'
    Image.new('RGB', (1487, 2103), 'white').save(image)
    with fitz.open() as document:
        document.new_page(width=595, height=842)
        document.save(tmp_path / 'source.pdf')
    (tmp_path / 'assay_layout').mkdir()
    (tmp_path / 'assay_layout' / '1.json').write_text(json.dumps(LAYOUT if layout is None else layout))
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


def test_confirmed_values_carry_the_box_of_their_printed_value(tmp_path, monkeypatch):
    result, _ = read_page(tmp_path, monkeypatch, [
        answer([]), answer([result_table([(2, '1', 'B', '1 B'), (5, '9', 'D', '9 D'), (6, '10', 'D', '10 D')])]), answer([]),
        answer([result_table([(15, '300', 'A', '300 A')])]), answer([]),
    ], words=json.loads((FIXTURES / 'ppocr_words_268.json').read_text()))
    cells = {(cell['subject_id'], cell['value']): cell for record in result['records'] for cell in record['observations']}
    assert set(cells) == {('1', 'B'), ('9', 'D'), ('10', 'D'), ('300', 'A')}
    assert cells[('9', 'D')]['source_cell']['box'] == pytest.approx(box_of((LAYOUT, PAGE, WORDS), '9 D', 'D'), abs=1 / PAGE[0])
    assert cells[('10', 'D')]['source_cell']['box'] == pytest.approx(box_of((LAYOUT, PAGE, WORDS), '10 D', 'D'), abs=1 / PAGE[0])
    assert cells[('9', 'D')]['source_cell']['box'] != cells[('10', 'D')]['source_cell']['box']
    assert cells[('9', 'D')]['printed'] == '9 D' and not [gap for gap in result['gaps'] if 'Position not located' in gap]


def test_a_value_whose_printed_phrase_is_not_unique_keeps_its_block_and_reports_it(tmp_path, monkeypatch):
    result, _ = read_page(tmp_path, monkeypatch, [
        answer([]), answer([result_table([(5, '9', 'D', 'D')])]), answer([]), answer([]), answer([]),
    ], words=json.loads((FIXTURES / 'ppocr_words_268.json').read_text()))
    cell = result['records'][0]['observations'][0]
    assert cell['value'] == 'D' and 'source_cell' not in cell
    block = next(block for block in LAYOUT['parsing_res_list'] if block['block_id'] == 6)
    assert cell['source_bbox'] == pytest.approx([value / (PAGE[0] if index % 2 == 0 else PAGE[1]) for index, value in enumerate(block['block_bbox'])])
    assert result['gaps'] == ["Position not located on page 1: 9 · DLL3 · SPR KD · D (printed as 'D')"]


def test_a_prose_result_is_placed_by_the_same_words_as_a_table_value(tmp_path, monkeypatch):
    layout = {'width': PAGE[0], 'height': PAGE[1], 'parsing_res_list': [
        {'block_id': 0, 'block_label': 'text', 'block_content': 'Compound 9 showed SPR KD of D.', 'block_bbox': [120, 1090, 420, 1140]}]}
    result, asked = read_page(tmp_path, monkeypatch, [
        answer([{'caption': '', 'notes': [], 'columns': [
            {'source_block': 0, 'endpoint': 'SPR KD', 'target': 'DLL3', 'unit': '', 'source_kind': 'experimental', 'conditions': '', 'header_evidence': 'SPR KD'}],
            'rows': [{'source_block': 0, 'compound_id': '9', 'values': [{'value': 'D', 'printed': '9 D'}], 'sequence_ref': '', 'sequence_reference_evidence': '', 'parameter': ''}]}]),
    ], words=json.loads((FIXTURES / 'ppocr_words_268.json').read_text()), layout=layout)
    assert len(asked) == 1 and 'OCR found the text blocks' in asked[0]
    cell = result['records'][0]['observations'][0]
    assert cell['source_cell']['box'] == pytest.approx(box_of((LAYOUT, PAGE, WORDS), '9 D', 'D'), abs=1 / PAGE[0])
    assert cell['source_bbox'] == pytest.approx([120 / PAGE[0], 1090 / PAGE[1], 420 / PAGE[0], 1140 / PAGE[1]])


def test_without_word_boxes_values_are_kept_and_the_service_is_reported_once(tmp_path, monkeypatch):
    import requests
    result, asked = read_page(tmp_path, monkeypatch, [
        answer([]), answer([result_table([(5, '9', 'D', '9 D')])]), answer([]), answer([]), answer([]),
    ], word_error=requests.ConnectionError('refused'))
    assert len(asked) == 5
    cell = result['records'][0]['observations'][0]
    assert cell['value'] == 'D' and 'source_cell' not in cell
    assert result['gaps'] == ['Word boxes are unavailable: refused']


def test_a_citation_outside_the_table_is_reported(tmp_path, monkeypatch):
    result, _ = read_page(tmp_path, monkeypatch, [
        answer([]), answer([result_table([(40, '322', 'B', '322 B')])]), answer([]), answer([]), answer([]),
    ], words=json.loads((FIXTURES / 'ppocr_words_268.json').read_text()))
    cell = result['records'][0]['observations'][0]
    assert cell['value'] == 'B' and 'source_cell' not in cell
    assert result['gaps'] == ["OCR row 40 not in the OCR grid (OCR read 17 rows): '322'",
                              "Position not located on page 1: 322 · DLL3 · SPR KD · B (printed as '322 B')"]


def test_a_phrase_that_does_not_contain_its_value_is_a_contract_error(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='printed must be the phrase the image shows around that value'):
        evidence.parse_measurement_table(answer([result_table([(5, '9', 'D', '9 C')])]), unit=reading_units(LAYOUT)[1])


def test_a_page_without_an_ocr_layout_skips_the_word_service(tmp_path, monkeypatch):
    import fitz
    with fitz.open() as document:
        document.new_page(); document.save(tmp_path / 'source.pdf')
    called = []
    monkeypatch.setattr('utils.paddleocr_client.fetch_word_boxes', lambda *args, **kwargs: called.append(1))
    monkeypatch.setattr('utils.llm_utils.run_vision_json_task', lambda *, prompt, parser, **kwargs: parser(answer([])))
    result = evidence.read_measurement_page(str(tmp_path / 'source.pdf'), 1, audit_path=str(tmp_path / 'model_calls.jsonl'))
    assert result['gaps'] == ['Word boxes are unavailable: no OCR layout or server.'] and not called
