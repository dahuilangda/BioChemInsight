import json

import pymupdf
import pytest
from PIL import Image, ImageDraw

from utils.measurement_evidence import observation_values, parse_measurement_table
from utils.vision_schema import measurement_schema
from utils.source_geometry import image_anchors, page_anchors


def test_duplicate_words_keep_physical_locations():
    with pymupdf.open() as document:
        page = document.new_page(width=400, height=200)
        page.insert_text((20, 40), '4.2')
        page.insert_text((240, 40), '4.2')
        anchors, _ = page_anchors(page)
        assert len(anchors) == 2
        assert anchors[1][0] == pytest.approx(.05)
        assert anchors[2][0] == pytest.approx(.6)
        page.set_rotation(90)
        rotated, _ = page_anchors(page)
        assert rotated[2] == pytest.approx([1-anchors[2][3], .6, 1-anchors[2][1], anchors[2][2]])
        clipped, _ = page_anchors(page, pymupdf.Rect(0, 200, 200, 400))
        assert clipped == {1: rotated[2]}


def test_scan_crop_projection(tmp_path):
    image = Image.new('L', (600, 200), 'white')
    draw = ImageDraw.Draw(image)
    for x in (60, 360):
        draw.rectangle((x, 100, x+10, 109), fill='black')
    image.save(tmp_path / 'crop.png')
    anchors = image_anchors(tmp_path / 'crop.png', tmp_path / 'indexed.png', (.25, .1, .5, .6))
    assert len(anchors) == 2
    assert anchors[1][0] == pytest.approx(.3, abs=.005)
    assert anchors[2][0] == pytest.approx(.55, abs=.005)
    assert anchors[1][1] == pytest.approx(.4, abs=.005)


@pytest.mark.parametrize('scale', [1, 2, 3])
def test_scanned_decimal_keeps_both_sides_and_excludes_adjacent_column(tmp_path, scale):
    image = Image.new('L', (1190, 1684), 'white')
    draw = ImageDraw.Draw(image)
    for x in (100, 112, 124, 142, 170, 182):
        draw.rectangle((x, 100, x+9, 115), fill='black')
    draw.rectangle((137, 113, 139, 115), fill='black')
    image.resize((1190*scale, 1684*scale), Image.Resampling.NEAREST).save(tmp_path / 'page.png')
    anchors = image_anchors(tmp_path / 'page.png', tmp_path / 'sheet.png')
    assert len(anchors) == 2
    assert anchors[1][0] == pytest.approx(100/1190, abs=.002)
    assert anchors[1][2] == pytest.approx(152/1190, abs=.003)
    assert anchors[2][0] > 165/1190


def test_restore_decimal_requires_matching_digit_counts_and_position():
    from utils.source_geometry import complete_decimal_box

    with pymupdf.open() as document:
        page = document.new_page(width=400, height=200)
        for x in (100, 112, 124, 142, 170):
            page.draw_rect((x, 100, x+9, 116), color=None, fill=(0,))
        page.draw_rect((137, 113, 139, 116), color=None, fill=(0,))
        suffix = [136/400, .5, 153/400, .58]
        assert complete_decimal_box(page, suffix, '123.4') == pytest.approx([.25, .5, 153/400, .58])
        assert complete_decimal_box(page, suffix, '12.34') == suffix
        adjacent = [170/400, .5, 179/400, .58]
        assert complete_decimal_box(page, adjacent, '123.4') == adjacent


def test_renamed_sample_keeps_its_original_measurements():
    column = "Target A · IC50 (µM)"
    record = {
        "COMPOUND_ID": "1002",
        "USER_ORIGINAL_SAMPLE_ID": "1001",
        "BIOACTIVITY_OBSERVATIONS": json.dumps([
            {"subject_id": "1001", "column": column, "value": "0.0042"},
            {"subject_id": "1002", "column": column, "value": "0.0036"},
        ]),
    }
    assert observation_values(record) == {column: "0.0042"}


def _review_page(tmp_path):
    pdf = tmp_path / 'review.pdf'
    with pymupdf.open() as document:
        document.new_page(width=400, height=200).insert_text((20, 40), '2.0% for')
        document.save(pdf)
    Image.new('RGB', (400, 200), 'white').save(tmp_path / 'page.png')
    (tmp_path / 'assay_layout').mkdir()
    (tmp_path / 'assay_layout' / '1.json').write_text(json.dumps({'width': 400, 'height': 200, 'parsing_res_list': [
        {'block_id': 0, 'block_label': 'text', 'block_content': '2.0% for', 'block_bbox': [20, 28, 90, 44]}]}))
    return pdf, [0.05, 0.14, 0.225, 0.22]


def _reading(unit):
    column = dict(source_block=0, endpoint='Uptake', unit=unit, target='', conditions='',
                  source_kind='experimental', header_evidence='Uptake')
    row = dict(source_block=0, compound_id='Tat', sequence_ref='', sequence_reference_evidence='', parameter='', values=[{'value': '2.0', 'printed': '2.0% for'}])
    return json.dumps(dict(tables=[dict(caption='', notes=[], columns=[column], rows=[row])], gaps=[], no_result_evidence=''))


def _review(supported, field='', printed='', issue='', omissions=()):
    return json.dumps({'records': [dict(cell_id='c1', supported=supported, field=field, printed=printed, issue=issue,
                                        evidence=['2.0% for'])], 'omissions': list(omissions)})


def _serve(monkeypatch, answer):
    from utils import llm_utils, paddleocr_client

    def run(*, prompt, parser, **kwargs):
        return parser(answer(prompt))
    monkeypatch.setattr(llm_utils, 'run_vision_json_task', run)
    monkeypatch.setattr(paddleocr_client, 'fetch_word_boxes', lambda *args, **kwargs: {'texts': [], 'boxes': []})
    monkeypatch.setattr(llm_utils, 'get_retry_delays', lambda *args, **kwargs: [0, 0, 0])


def test_reviewed_reader_revises_a_record_the_review_rejects(tmp_path, monkeypatch):
    from utils.measurement_evidence import read_reviewed_measurement_page

    pdf, box = _review_page(tmp_path)
    reads, reviews = [], []

    def answer(prompt):
        if 'CANDIDATE RECORDS' in prompt:
            reviews.append(prompt)
            return _review(True) if len(reviews) > 1 else _review(False, 'unit', '%', 'the page prints a percentage')
        reads.append(prompt)
        return _reading('fold' if len(reads) == 1 else '%')

    _serve(monkeypatch, answer)
    result = read_reviewed_measurement_page(str(pdf), 1, audit_path=str(tmp_path / 'model_calls.jsonl'))
    cell = result['records'][0]['observations'][0]
    assert cell['unit'] == '%' and cell['source_bbox'] == pytest.approx(box)
    assert result['gaps'] == ["Position not located on page 1: Tat · Uptake (%) · 2.0 (printed as '2.0% for')"]
    assert len(reads) == 2 and len(reviews) == 2
    assert 'Tat · Uptake (fold) = 2.0: the page prints a percentage (the page prints: %)' in reads[1]
    assert '"unit": "fold"' in reviews[0] and '"ocr_printed": "B0: \'2.0% for\'"' in reviews[0]


def test_reviewed_reader_rereads_for_an_omission_and_records_a_persistent_one(tmp_path, monkeypatch):
    from utils.measurement_evidence import read_reviewed_measurement_page

    pdf, _ = _review_page(tmp_path)
    prompts = []

    def answer(prompt):
        prompts.append(prompt)
        if 'CANDIDATE RECORDS' in prompt:
            return _review(True, omissions=[dict(subject='R9', value='4.5', endpoint='Uptake', evidence=['2.0% for'])])
        return _reading('%')

    _serve(monkeypatch, answer)
    result = read_reviewed_measurement_page(str(pdf), 1, audit_path=str(tmp_path / 'model_calls.jsonl'))
    assert [cell['value'] for record in result['records'] for cell in record['observations']] == ['2.0']
    assert result['gaps'] == ["Position not located on page 1: Tat · Uptake (%) · 2.0 (printed as '2.0% for')", 'Review omitted: R9 · Uptake · 4.5']
    reads = [prompt for prompt in prompts if 'CANDIDATE RECORDS' not in prompt]
    assert len(reads) == 2 and 'Omitted result: R9 · Uptake = 4.5' in reads[1]


def test_reviewed_reader_drops_a_record_the_review_keeps_rejecting(tmp_path, monkeypatch):
    from utils.measurement_evidence import read_reviewed_measurement_page

    pdf, _ = _review_page(tmp_path)
    prompts = []

    def answer(prompt):
        prompts.append(prompt)
        return _review(False, 'unit', '%', 'the page prints a percentage') if 'CANDIDATE RECORDS' in prompt else _reading('fold')

    _serve(monkeypatch, answer)
    result = read_reviewed_measurement_page(str(pdf), 1, audit_path=str(tmp_path / 'model_calls.jsonl'))
    assert result['records'] == [] and result['gaps'] == ["Position not located on page 1: Tat · Uptake (fold) · 2.0 (printed as '2.0% for')",
                                                         'Review rejected: Tat · Uptake (fold) · 2.0: the page prints a percentage']
    assert sum('CANDIDATE RECORDS' in prompt for prompt in prompts) == 2


def test_review_must_cover_every_record_with_printed_evidence():
    from utils.measurement_evidence import parse_measurement_review

    candidates = [('c1', {'subject_id': 'Tat', 'column': 'Uptake (%)', 'value': '2.0'}), ('c2', {'subject_id': 'R9', 'column': 'Uptake (%)', 'value': '4.5'})]
    page_text = 'cytosolic delivery efficiency 2.0% for Tat 4.5 for R9'
    verdicts = [
        dict(cell_id='c1', supported=True, field='', printed='', issue='', evidence=['2.0% for Tat']),
        dict(cell_id='c2', supported=False, field='unit', printed='%', issue='the page prints a percentage', evidence=['4.5 for R9']),
    ]
    omitted = dict(subject='Pen', value='1.8', endpoint='Uptake', evidence=['2.0% for Tat'])
    issues, omissions, unverified = parse_measurement_review(json.dumps({'records': verdicts, 'omissions': [omitted]}), candidates, page_text)
    assert [cell['subject_id'] for cell, _ in issues] == ['R9'] and issues[0][1]['printed'] == '%' and omissions == [omitted] and unverified == []
    for broken in (
        {'records': verdicts[:1]},
        {'records': [verdicts[0], verdicts[0]]},
        {'records': [verdicts[0], {**verdicts[1], 'evidence': []}]},
        {'records': [verdicts[0], {**verdicts[1], 'field': 'assay'}]},
        {'records': [verdicts[0], {**verdicts[1], 'issue': ' '}]},
        {'records': verdicts, 'omissions': [{**omitted, 'value': ''}]},
    ):
        with pytest.raises(ValueError):
            parse_measurement_review(json.dumps(broken), candidates, page_text)
    unsupported_quote = {'records': [verdicts[0], {**verdicts[1], 'evidence': ['60-fold higher than Tat']}], 'omissions': []}
    assert parse_measurement_review(json.dumps(unsupported_quote), candidates, page_text) == ([], [], [
        "Review evidence not printed verbatim: R9 · Uptake (%) · 4.5: '60-fold higher than Tat'"])
    assert parse_measurement_review(json.dumps({'records': verdicts, 'omissions': [{**omitted, 'evidence': ['not printed anywhere']}]}), candidates, page_text) == (
        [(candidates[1][1], verdicts[1])], [], ["Review omission evidence not printed verbatim: Pen · Uptake · 1.8: 'not printed anywhere'"])
    assert parse_measurement_review(json.dumps({'records': [dict(verdicts[0], evidence=['not printed anywhere'])], 'omissions': []}), candidates[:1], '') == ([], [], [
        "Review evidence not printed verbatim: Tat · Uptake (%) · 2.0: 'not printed anywhere'"])
    joined = dict(verdicts[0], evidence=['2.0% for ... 4.5 for R9'])
    assert parse_measurement_review(json.dumps({'records': [joined, verdicts[1]], 'omissions': []}), candidates, page_text) == ([(candidates[1][1], verdicts[1])], [], [])
    assert parse_measurement_review(json.dumps({'records': [dict(joined, evidence=['2.0% for Tat ... 60-fold']), verdicts[1]], 'omissions': []}), candidates, page_text)[2] == [
        "Review evidence not printed verbatim: Tat · Uptake (%) · 2.0: '2.0% for Tat ... 60-fold'"]


def test_an_assigned_assay_must_share_the_printed_unit():
    schema = measurement_schema('page', assays=['Uptake (%)'])

    def table(unit, assay):
        column = dict(source_block=0, endpoint='Uptake', unit=unit, target='', conditions='', source_kind='experimental',
                      header_evidence='Uptake', assay=assay)
        row = dict(source_block=0, compound_id='CPP1', values=[{'value': '3-12', 'printed': '3-12'}], sequence_ref='', sequence_reference_evidence='', parameter='')
        return json.dumps(dict(tables=[dict(caption='', notes=[], columns=[column], rows=[row])], gaps=[], no_result_evidence=''))

    assert parse_measurement_table(table('%', 'Uptake (%)'), schema=schema)['tables'][0]['columns'][0]['assay'] == 'Uptake (%)'
    assert parse_measurement_table(table('fold', ''), schema=schema)['tables'][0]['columns'][0]['column'] == 'Uptake (fold)'
    with pytest.raises(ValueError, match=r"prints 'fold' but assay 'Uptake \(%\)' is reported in '%'"):
        parse_measurement_table(table('fold', 'Uptake (%)'), schema=schema)


def test_the_last_attempt_keeps_the_table_and_rejects_only_the_malformed_row():
    from utils.measurement_evidence import parse_measurement_table

    column = dict(source_block=0, endpoint='Uptake', unit='%', target='', conditions='', source_kind='experimental', header_evidence='Uptake')
    good = dict(source_block=0, compound_id='Tat', sequence_ref='', sequence_reference_evidence='', parameter='', values=[{'value': '2.0', 'printed': '2.0'}])
    bad = dict(source_block=0, compound_id='Dup', sequence_ref='', sequence_reference_evidence='', parameter='', values=[{'value': '1.0', 'printed': '1.0'}, {'value': '9', 'printed': '9'}])
    table = json.dumps(dict(tables=[dict(caption='', notes=[], columns=[column], rows=[good, bad])], gaps=[], no_result_evidence=''))

    with pytest.raises(ValueError, match='2 values for 1 columns'):
        parse_measurement_table(table, schema=None)
    final = parse_measurement_table(table, schema=None, final=True)
    assert [row['compound_id'] for row in final['tables'][0]['rows']] == ['Tat']
    assert final['gaps'] == ['Rejected row: Row \'Dup\' has 2 values for 1 columns; give exactly one value per column in column order, null for blanks']
