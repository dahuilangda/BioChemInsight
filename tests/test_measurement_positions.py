import json
import re

import pymupdf
import pytest
from PIL import Image, ImageDraw

from utils.measurement_evidence import observation_values, parse_measurement_table, result_column
from utils.source_geometry import image_anchors, page_anchors, validate_table_positions
from utils.vision_schema import measurement_schema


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


@pytest.mark.parametrize('ids,expected', [([1, 2], ['4.2', '4.2']), ([1, 1], [None, None]), ([None, 2], [None, '4.2'])])
def test_sample_parameter_positions(ids, expected):
    schema = measurement_schema({}, include_page=True, assays=[], anchor_count=2)
    column = dict(grid='', endpoint='Rate', unit='%', target='', conditions='', source_kind='experimental', header_evidence='Rate')
    rows = [dict(grid='', compound_id='Sample', values=[dict(value='4.2', source_id=address)],
                 sequence_ref='', sequence_reference_evidence='', row_evidence='Sample', parameter=f'Parameter {i}')
            for i, address in enumerate(ids)]
    payload = dict(tables=[dict(caption='', notes=[], columns=[column], rows=rows)], gaps=[], no_result_evidence='')
    data = parse_measurement_table(json.dumps(payload), schema=schema)
    result = data['tables'][0]['rows']
    assert [row['values'][0] for row in result] == expected
    assert len(data['gaps']) == expected.count(None)
    assert result_column(result[0], column)['column'] != result_column(result[1], column)['column']


def test_cross_column_reference_is_not_silently_reassigned():
    rows = [dict(compound_id=str(i), values=['1', '1'], source_ids=[2*i+1, 2*i+2]) for i in range(5)]
    anchors = {i+1: [.1 + .5*(i%2), .1*(i//2), .15 + .5*(i%2), .1*(i//2)+.04] for i in range(10)}
    anchors[3] = [.75, .1, .8, .14]
    gaps = []
    validate_table_positions(dict(rows=rows, columns=[dict(column='A'), dict(column='B')]), anchors, gaps)
    assert rows[1]['values'] == [None, '1']
    assert len(gaps) == 1


def test_native_reader_preserves_repeated_values(tmp_path, monkeypatch):
    from utils import llm_utils
    from utils.measurement_evidence import read_measurement_page

    pdf = tmp_path / 'repeated.pdf'
    with pymupdf.open() as document:
        page = document.new_page(width=400, height=200)
        page.insert_text((20, 40), '4.2 4.2')
        document.save(pdf)
        expected = [word[0] / page.rect.width for word in page.get_text('words')]

    def read(*, parser, prompt, **kwargs):
        assert '[1]4.2 [2]4.2' in prompt
        columns = [dict(grid='', endpoint=name, unit='%', target='', conditions='',
                        source_kind='experimental', header_evidence=name) for name in ('A', 'B')]
        row = dict(grid='', compound_id='17', sequence_ref='', sequence_reference_evidence='',
                   row_evidence='17', parameter='', values=[dict(value='4.2', source_id=i) for i in (1, 2)])
        table = dict(caption='', notes=[], columns=columns, rows=[row])
        return parser(json.dumps(dict(tables=[table], gaps=[], no_result_evidence='')))

    monkeypatch.setattr(llm_utils, 'run_vision_json_task', read)
    result = read_measurement_page(str(pdf), 1)
    cells = [item['source_cell'] for item in result['records'][0]['observations']]
    assert [cell['page'] for cell in cells] == [1, 1]
    assert [cell['box'][0] for cell in cells] == pytest.approx(expected)


def test_native_reader_corrects_a_citation_that_does_not_print_the_value(tmp_path, monkeypatch):
    from utils import llm_utils, perception_provider
    from utils.measurement_evidence import read_measurement_page

    pdf = tmp_path / 'prose.pdf'
    with pymupdf.open() as document:
        page = document.new_page(width=400, height=200)
        page.insert_text((20, 40), '2.0% for')
        document.save(pdf)
        left, top, right, bottom = page.get_text('words')[0][:4]
    column = dict(grid='', endpoint='Uptake', unit='%', target='', conditions='',
                  source_kind='experimental', header_evidence='Uptake')

    def table(address):
        row = dict(grid='', compound_id='Tat', sequence_ref='', sequence_reference_evidence='',
                   row_evidence='Tat', parameter='', values=[dict(value='2.0', source_id=address)])
        return json.dumps(dict(tables=[dict(caption='', notes=[], columns=[column], rows=[row])], gaps=[], no_result_evidence=''))

    prompts = []

    def answer(image_file, prompt, **kwargs):
        prompts.append(prompt)
        return table(2 if len(prompts) == 1 else 1)

    monkeypatch.setattr(llm_utils, 'call_visual_model', answer)
    monkeypatch.setattr(llm_utils, 'get_retry_delays', lambda *args, **kwargs: [0, 0])
    monkeypatch.setattr(perception_provider, 'provider', lambda: 'deployment')
    result = read_measurement_page(str(pdf), 1)
    assert len(prompts) == 2 and 'Misplaced source addresses: [2] prints' in prompts[1]
    assert result['records'][0]['observations'][0]['source_cell']['box'] == pytest.approx([left / 400, top / 200, right / 400, bottom / 200])

    prompts.clear()

    def stubborn(image_file, prompt, **kwargs):
        prompts.append(prompt)
        return table(2)

    monkeypatch.setattr(llm_utils, 'call_visual_model', stubborn)
    with pytest.raises(ValueError, match='No located results'):
        read_measurement_page(str(pdf), 1)
    assert len(prompts) == 3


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


def test_named_assay_preserves_grid_addresses_without_structures(tmp_path, monkeypatch):
    import activity_parser
    from utils import llm_utils
    from utils.measurement_evidence import assay_source_columns

    pdf = tmp_path / 'table.pdf'
    with pymupdf.open() as document:
        page = document.new_page(width=400, height=400)
        for x in (50, 200, 350):
            page.draw_line((x, 50), (x, 350))
        for y in (50, 150, 250, 350):
            page.draw_line((50, y), (350, y))
        document.save(pdf)

    def read(*, parser, task_name, prompt, **kwargs):
        if task_name == 'review_measurement_records':
            return parser(json.dumps({'records': [dict(cell_id=cell_id, supported=True, field='', printed='', issue='', evidence=['4.2'])
                                                  for cell_id in re.findall(r'"cell_id": "(c\d+)"', prompt)], 'omissions': []}))
        column = dict(grid='C1', endpoint='IC50', unit='µM', target='', conditions='',
                      source_kind='experimental', header_evidence='IC50', assay='IC50')
        rows = [dict(grid=f'R{i}', compound_id=str(i), sequence_ref='', sequence_reference_evidence='',
                     row_evidence=str(i), parameter='', values=[dict(value='4.2', source_id=None)])
                for i in (2, 1)]
        table = dict(caption='', notes=[], columns=[column], rows=rows)
        return parser(json.dumps(dict(tables=[table], gaps=[], no_result_evidence='')))

    monkeypatch.setattr(activity_parser, 'load_assay_page_contents', lambda **kwargs: [''])
    monkeypatch.setattr(llm_utils, 'run_vision_json_task', read)
    results = activity_parser.extract_activity_data_multi(str(pdf), 1, 1, ['IC50'], [], str(tmp_path))
    for i in (1, 2):
        fields = assay_source_columns('IC50', results['IC50'][str(i)])
        cell = json.loads(fields['IC50__source_cell'])
        assert (cell['page'], cell['row'], cell['column']) == (1, f'R{i}', 'C1')
        assert cell['box'][1] == pytest.approx((50 + 100 * i) / 400, abs=.003)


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


def test_cited_word_must_print_the_value():
    from utils.measurement_evidence import prints_value
    from utils.source_geometry import anchor_words

    schema = measurement_schema({}, include_page=True, assays=[], anchor_count=3)
    column = dict(grid='', endpoint='Uptake', unit='%', target='', conditions='', source_kind='experimental', header_evidence='Uptake')
    words = {1: '20%,', 2: '2.0%', 3: 'for'}
    anchors = {key: [.1 * key, 0, .1 * key + .05, .02] for key in words}

    def table(address):
        rows = [dict(grid='', compound_id='Tat', values=[dict(value='2.0', source_id=address)],
                     sequence_ref='', sequence_reference_evidence='', row_evidence='Tat', parameter='')]
        return json.dumps(dict(tables=[dict(caption='', notes=[], columns=[column], rows=rows)], gaps=[], no_result_evidence=''))

    assert parse_measurement_table(table(2), schema=schema, anchors=anchors, words=words)['tables'][0]['rows'][0]['values'] == ['2.0']
    with pytest.raises(ValueError, match=r"Misplaced source addresses: \[3\] prints 'for', not '2.0' for Tat · Uptake \(%\)\. Cite the \[N\] of each printed result"):
        parse_measurement_table(table(3), schema=schema, anchors=anchors, words=words)
    final = parse_measurement_table(table(3), schema=schema, anchors=anchors, words=words, final=True)
    assert final['tables'][0]['rows'][0]['values'] == [None] and final['gaps'] == ['Misplaced position: Tat · Uptake (%) · 2.0']
    assert anchor_words('[388]2.0% [389]for\n[390]Tat).113–115') == {388: '2.0%', 389: 'for', 390: 'Tat).113–115'}
    assert [prints_value(word, value) for word, value in [
        ('2.0%', '2.0'), ('1,234', '1234'), ('>5', '5'), ('−0.5', '-0.5'), ('0.7', '0.70'), ('+++', '+++'), ('NT)', 'nt'),
        ('And', 'a'), ('for', '2.0'), ('12', 'NT'), ('0.5', '5'),
    ]] == [True] * 7 + [False] * 4


def _review_page(tmp_path):
    pdf = tmp_path / 'review.pdf'
    with pymupdf.open() as document:
        page = document.new_page(width=400, height=200)
        page.insert_text((20, 40), '2.0% for')
        document.save(pdf)
        left, top, right, bottom = page.get_text('words')[0][:4]
    return pdf, [left / 400, top / 200, right / 400, bottom / 200]


def _reading(unit):
    column = dict(grid='', endpoint='Uptake', unit=unit, target='', conditions='',
                  source_kind='experimental', header_evidence='Uptake')
    row = dict(grid='', compound_id='Tat', sequence_ref='', sequence_reference_evidence='',
               row_evidence='Tat', parameter='', values=[dict(value='2.0', source_id=1)])
    return json.dumps(dict(tables=[dict(caption='', notes=[], columns=[column], rows=[row])], gaps=[], no_result_evidence=''))


def _review(supported, field='', printed='', issue='', omissions=()):
    return json.dumps({'records': [dict(cell_id='c1', supported=supported, field=field, printed=printed, issue=issue,
                                        evidence=['2.0% for'])], 'omissions': list(omissions)})


def test_reviewed_reader_revises_a_record_the_review_rejects(tmp_path, monkeypatch):
    from utils import llm_utils, perception_provider
    from utils.measurement_evidence import read_reviewed_measurement_page

    pdf, box = _review_page(tmp_path)
    reads, reviews = [], []

    def answer(image_file, prompt, **kwargs):
        if 'CANDIDATE RECORDS' in prompt:
            reviews.append(prompt)
            return _review(True) if len(reviews) > 1 else _review(False, 'unit', '%', 'the page prints a percentage')
        reads.append(prompt)
        return _reading('fold' if len(reads) == 1 else '%')

    monkeypatch.setattr(llm_utils, 'call_visual_model', answer)
    monkeypatch.setattr(llm_utils, 'get_retry_delays', lambda *args, **kwargs: [0, 0, 0])
    monkeypatch.setattr(perception_provider, 'provider', lambda: 'deployment')
    result = read_reviewed_measurement_page(str(pdf), 1)
    cell = result['records'][0]['observations'][0]
    assert cell['unit'] == '%' and cell['source_cell']['box'] == pytest.approx(box) and result['gaps'] == []
    assert len(reads) == 2 and len(reviews) == 2
    assert 'Tat · Uptake (fold) = 2.0: the page prints a percentage (the page prints: %)' in reads[1]
    assert '"unit": "fold"' in reviews[0] and '"cited_word": "2.0%"' in reviews[0]


def test_reviewed_reader_rereads_for_an_omission_and_records_a_persistent_one(tmp_path, monkeypatch):
    from utils import llm_utils, perception_provider
    from utils.measurement_evidence import read_reviewed_measurement_page

    pdf, _ = _review_page(tmp_path)
    prompts = []

    def answer(image_file, prompt, **kwargs):
        prompts.append(prompt)
        if 'CANDIDATE RECORDS' in prompt:
            return _review(True, omissions=[dict(subject='R9', value='4.5', endpoint='Uptake', evidence=['2.0% for'])])
        return _reading('%')

    monkeypatch.setattr(llm_utils, 'call_visual_model', answer)
    monkeypatch.setattr(llm_utils, 'get_retry_delays', lambda *args, **kwargs: [0, 0, 0])
    monkeypatch.setattr(perception_provider, 'provider', lambda: 'deployment')
    result = read_reviewed_measurement_page(str(pdf), 1)
    assert [cell['value'] for record in result['records'] for cell in record['observations']] == ['2.0']
    assert result['gaps'] == ['Review omitted: R9 · Uptake · 4.5']
    reads = [prompt for prompt in prompts if 'CANDIDATE RECORDS' not in prompt]
    assert len(reads) == 2 and 'Omitted result: R9 · Uptake = 4.5' in reads[1]


def test_reviewed_reader_drops_a_record_the_review_keeps_rejecting(tmp_path, monkeypatch):
    from utils import llm_utils, perception_provider
    from utils.measurement_evidence import read_reviewed_measurement_page

    pdf, _ = _review_page(tmp_path)
    prompts = []

    def answer(image_file, prompt, **kwargs):
        prompts.append(prompt)
        return _review(False, 'unit', '%', 'the page prints a percentage') if 'CANDIDATE RECORDS' in prompt else _reading('fold')

    monkeypatch.setattr(llm_utils, 'call_visual_model', answer)
    monkeypatch.setattr(llm_utils, 'get_retry_delays', lambda *args, **kwargs: [0, 0, 0])
    monkeypatch.setattr(perception_provider, 'provider', lambda: 'deployment')
    result = read_reviewed_measurement_page(str(pdf), 1)
    assert result['records'] == [] and result['gaps'] == ['Review rejected: Tat · Uptake (fold) · 2.0: the page prints a percentage']
    assert sum('CANDIDATE RECORDS' in prompt for prompt in prompts) == 2


def test_review_must_cover_every_record_with_printed_evidence():
    from utils.measurement_evidence import parse_measurement_review

    candidates = [('c1', {'subject_id': 'Tat'}), ('c2', {'subject_id': 'R9'})]
    page_text = 'cytosolic delivery efficiency 2.0% for Tat 4.5 for R9'
    verdicts = [
        dict(cell_id='c1', supported=True, field='', printed='', issue='', evidence=['2.0% for Tat']),
        dict(cell_id='c2', supported=False, field='unit', printed='%', issue='the page prints a percentage', evidence=['4.5 for R9']),
    ]
    omitted = dict(subject='Pen', value='1.8', endpoint='Uptake', evidence=['2.0% for Tat'])
    issues, omissions = parse_measurement_review(json.dumps({'records': verdicts, 'omissions': [omitted]}), candidates, page_text)
    assert [cell['subject_id'] for cell, _ in issues] == ['R9'] and issues[0][1]['printed'] == '%' and omissions == [omitted]
    for broken in (
        {'records': verdicts[:1]},
        {'records': [verdicts[0], verdicts[0]]},
        {'records': [verdicts[0], {**verdicts[1], 'evidence': []}]},
        {'records': [verdicts[0], {**verdicts[1], 'evidence': ['60-fold higher than Tat']}]},
        {'records': [verdicts[0], {**verdicts[1], 'field': 'assay'}]},
        {'records': [verdicts[0], {**verdicts[1], 'issue': ' '}]},
        {'records': verdicts, 'omissions': [{**omitted, 'evidence': ['not printed anywhere']}]},
        {'records': verdicts, 'omissions': [{**omitted, 'value': ''}]},
    ):
        with pytest.raises(ValueError):
            parse_measurement_review(json.dumps(broken), candidates, page_text)
    assert parse_measurement_review(json.dumps({'records': [dict(verdicts[0], evidence=['not printed anywhere'])], 'omissions': []}), candidates[:1], '') == ([], [])
    joined = dict(verdicts[0], evidence=['2.0% for ... 4.5 for R9'])
    assert parse_measurement_review(json.dumps({'records': [joined, verdicts[1]], 'omissions': []}), candidates, page_text)[0] == [(candidates[1][1], verdicts[1])]
    with pytest.raises(ValueError, match="evidence for c1 is not printed verbatim: '2.0% for Tat ... 60-fold'"):
        parse_measurement_review(json.dumps({'records': [dict(joined, evidence=['2.0% for Tat ... 60-fold']), verdicts[1]], 'omissions': []}), candidates, page_text)


def test_an_assigned_assay_must_share_the_printed_unit():
    schema = measurement_schema({}, include_page=True, assays=['Uptake (%)'], anchor_count=2)

    def table(unit, assay):
        column = dict(grid='', endpoint='Uptake', unit=unit, target='', conditions='', source_kind='experimental',
                      header_evidence='Uptake', assay=assay)
        row = dict(grid='', compound_id='CPP1', values=[dict(value='3-12', source_id=1)],
                   sequence_ref='', sequence_reference_evidence='', row_evidence='CPP1', parameter='')
        return json.dumps(dict(tables=[dict(caption='', notes=[], columns=[column], rows=[row])], gaps=[], no_result_evidence=''))

    assert parse_measurement_table(table('%', 'Uptake (%)'), schema=schema)['tables'][0]['columns'][0]['assay'] == 'Uptake (%)'
    assert parse_measurement_table(table('fold', ''), schema=schema)['tables'][0]['columns'][0]['column'] == 'Uptake (fold)'
    with pytest.raises(ValueError, match=r"prints 'fold' but assay 'Uptake \(%\)' is reported in '%'"):
        parse_measurement_table(table('fold', 'Uptake (%)'), schema=schema)


def test_a_single_window_keeps_its_repeated_header_rule(tmp_path, monkeypatch):
    from utils import llm_utils, table_regions
    from utils.measurement_evidence import read_measurement_page

    pdf = tmp_path / 'window.pdf'
    with pymupdf.open() as document:
        document.new_page(width=400, height=200).insert_text((20, 40), 'Table 1')
        document.save(pdf)
    crop = tmp_path / 'window.png'
    crop.write_bytes(b'\x89PNG\r\n\x1a\n')
    monkeypatch.setattr(table_regions, 'table_windows', lambda *args, **kwargs: [
        dict(image=str(crop), table_index=1, source_region='r1', context='Table 1', row_start=2, header_rows=1)])
    prompts = []

    def read(*, parser, prompt, image_files, **kwargs):
        prompts.append((prompt, image_files))
        return parser(json.dumps(dict(tables=[], gaps=[], no_result_evidence='')))

    monkeypatch.setattr(llm_utils, 'run_vision_json_task', read)
    read_measurement_page(str(pdf), 1)
    instruction, images = prompts[0]
    assert 'Rows R0 to R0 are repeated header context only. Exclude them from the result rows.' in instruction
    assert 'Read the entire first page' in instruction and images[1] == str(crop)


def test_the_last_attempt_keeps_the_table_and_rejects_only_the_malformed_row():
    from utils.measurement_evidence import parse_measurement_table

    column = dict(grid='', endpoint='Uptake', unit='%', target='', conditions='', source_kind='experimental', header_evidence='Uptake')
    good = dict(grid='', compound_id='Tat', sequence_ref='', sequence_reference_evidence='', row_evidence='Tat', parameter='', values=['2.0'])
    bad = dict(grid='', compound_id='Dup', sequence_ref='', sequence_reference_evidence='', row_evidence='Dup', parameter='', values=['1.0', '9'])
    table = json.dumps(dict(tables=[dict(caption='', notes=[], columns=[column], rows=[good, bad])], gaps=[], no_result_evidence=''))

    with pytest.raises(ValueError, match='2 values for 1 columns'):
        parse_measurement_table(table, schema=None)
    final = parse_measurement_table(table, schema=None, final=True)
    assert [row['compound_id'] for row in final['tables'][0]['rows']] == ['Tat']
    assert final['gaps'] == ['Rejected row: Row \'Dup\' has 2 values for 1 columns; give exactly one value per column in column order, null for blanks']
