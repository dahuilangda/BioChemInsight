import json
import re

import pytest

from utils import assay_context
from utils.measurement_evidence import parse_page_evidence

COLUMN = 'PD-1/PD-L1 · HTRF IC50 (µM) · HTRF binding assay'
PROTOCOL_PAGE = """[table]

Biological Activity

[0079] The ability of the compounds of formula (I) to bind to PD-L1 was investigated using a PD-1/PD-L1 Homogenous Time-Resolved Fluorescence (HTRF) binding assay.

Homogenous Time-Resolved Fluorescence (HTRF) binding assay

[0080] The interaction of PD-1 and PD-L1 can be assessed using soluble, purified preparations of the extracellular domains of the two proteins. Inhibitors were pre-incubated with PD-L1-His (10 nM final) for 15m in 4 µl of assay buffer. The reaction mixture was allowed to equilibrate for 30 minutes and the resulting signal (665nm/620nm ratio) was obtained using an EnVision fluorometer.

Recombinant Proteins: Human PD-1 (25-167) with a C-terminal human Fc domain were expressed in HEK293T cells.
""".replace('[table]', '<table><tr><td>1001</td><td>0.0042</td></tr></table>')
RESULT_PAGE = """[0082] Table 1 lists the IC $ _{50} $ values for representative examples of this disclosure measured in the PD-1/PD-L1 Homogenous Time-Resolved Fluorescence (HTRF) binding assay.

<div style="text-align: center;">Table 1</div>

<table><tr><td>1001</td><td>0.0042</td></tr></table>
""".replace('[0082]', '[0082]')
LEGEND_PAGE = """[0090] Activity is reported as follows: +++ designates IC50 below 0.1 µM, ++ between 0.1 and 1 µM, + above 1 µM, and NT means not tested.
"""


def review(decision='no_results', **extra):
    payload = {'decision': decision, 'confidence': 'high', 'endpoints': [], 'evidence': 'Prose', 'gap': '',
               'protocol': False, 'protocol_evidence': ''}
    payload.update(extra)
    return parse_page_evidence(json.dumps(payload))


def test_page_review_reports_protocol_pages():
    assert review()['has_protocol'] is False
    protocol = review(protocol=True, protocol_evidence='PD-1/PD-L1 HTRF binding assay procedure')
    assert protocol['has_protocol'] is True
    assert protocol['protocol_evidence'].endswith('procedure')
    with pytest.raises(ValueError, match='protocol page requires evidence'):
        review(protocol=True, protocol_evidence=' ')
    legacy = parse_page_evidence(json.dumps({'decision': 'no_results', 'confidence': 'high', 'endpoints': [], 'evidence': 'Prose', 'gap': ''}))
    assert legacy['has_protocol'] is False
    spelled = review(protocol='true', protocol_evidence='HTRF binding assay procedure')
    assert spelled['has_protocol'] is True
    for value in ('false', 'no', 0, None, ''):
        assert review(protocol=value)['has_protocol'] is False


def test_protocol_pages_come_from_page_diagnostics():
    diagnostics = [
        {'page': 32, 'include': False, 'protocol': False, 'llm_page_detection': {'has_protocol': False}},
        {'page': 33, 'include': False, 'protocol': True, 'llm_page_detection': {'has_protocol': True}},
        {'page': 34, 'include': True, 'protocol': False, 'llm_page_detection': {'has_protocol': False}},
        {'page': None, 'detected_assay_names': [COLUMN]},
    ]
    assert assay_context.protocol_pages(diagnostics) == [33]


def test_passages_drop_tables_and_split_paragraphs():
    blocks = assay_context.page_passages(PROTOCOL_PAGE)
    assert all('0.0042' not in block for block in blocks)
    assert blocks[0] == 'Biological Activity'
    assert blocks[1].startswith('The ability of the compounds')
    assert 'PD-L1-His (10 nM final)' in blocks[3]


CODED_LEGEND = ('Results are shown in Table 1. The letter codes for EC50 include: A (<10 nM), B (10-100 nM), '
                'C (100-1000 nM), D (>1000nM), The sign codes for Emax include: + (<50 %), ++ (50-120), +++ (>120).')


def test_passages_keep_inequalities_and_drop_markup():
    page = f'<div style="margin: 12px;">{CODED_LEGEND}</div>\n\n<p>EC50 &lt; 0.01 &amp; Emax &gt; 80%<sup>1</sup></p>'
    assert assay_context.page_passages(page) == [CODED_LEGEND, 'EC50 < 0.01 & Emax > 80% 1']


def test_legend_passages_cover_lowercase_codes_and_signs():
    passages = {97: assay_context.page_passages(f'<div>{CODED_LEGEND}</div>')}
    assert assay_context.legend_passages(passages, ['b', 'c', 'd']) == [{'page': 97, 'text': CODED_LEGEND}]
    assert assay_context.legend_passages(passages, ['+', '++']) == [{'page': 97, 'text': CODED_LEGEND}]
    assert assay_context.legend_passages({97: ['Cells were incubated for 1 h between 37 °C and 40 °C.']}, ['c']) == []


def test_contexts_saved_by_an_older_extraction_are_not_served(tmp_path):
    stale = json.dumps([{'column': COLUMN, 'status': 'described'}])
    (tmp_path / 'assay_context.json').write_text(stale, encoding='utf-8')
    assert assay_context.load_assay_context(tmp_path) == []
    assay_context.save_assay_context(tmp_path, [{'column': COLUMN, 'status': 'described'}])
    assert assay_context.load_assay_context(tmp_path) == [{'column': COLUMN, 'status': 'described'}]


def test_method_passages_cover_the_procedure_and_its_table_caption():
    passages = {33: assay_context.page_passages(PROTOCOL_PAGE), 34: assay_context.page_passages(RESULT_PAGE)}
    assert assay_context.column_terms(COLUMN) == [('assay', 0.5), ('binding', 0.5), ('htrf', 3), ('ic50', 0.5), ('pd1pdl1', 3)]
    found = assay_context.protocol_passages(passages, assay_context.column_terms(COLUMN))
    text = ' '.join(item['text'] for item in found)
    assert {item['page'] for item in found} == {33, 34}
    assert 'pre-incubated with PD-L1-His' in text and 'EnVision fluorometer' in text
    assert 'Homogenous Time-Resolved Fluorescence (HTRF) binding assay The interaction of PD-1' in text
    assert 'Table 1 lists the IC50 values' in text
    assert all(len(item['text']) <= assay_context.PASSAGE_CHARS for item in found)


def test_legend_passages_find_symbol_definitions():
    passages = {35: assay_context.page_passages(LEGEND_PAGE)}
    assert assay_context.legend_passages(passages, ['+', '++', '+++']) == [{'page': 35, 'text': passages[35][0]}]
    assert assay_context.legend_passages(passages, []) == []
    assert assay_context.legend_passages({33: assay_context.page_passages(PROTOCOL_PAGE)}, ['+']) == []


def describe(response):
    return json.dumps({'assays': response})


def test_response_keeps_only_verified_quotes_and_known_symbols():
    sources = [
        {'id': 'p1', 'page': 33, 'text': 'Inhibitors were pre-incubated with PD-L1-His (10 nM final) for 15m.'},
        {'id': 'p2', 'page': 35, 'text': '+++ designates IC50 below 0.1 µM; + above 1 µM.'},
    ]
    columns = [{'column_id': 'c1', 'column': COLUMN, 'values': ['0.0042', '+++', '+'], 'passages': ['p1', 'p2']}]
    sources[1]['text'] += ' Compounds were tested up to 10 µM and each IC50 is the mean of two replicates.'
    described = assay_context.parse_response(describe([{
        'column_id': 'c1', 'assay_class': 'Pharmacology', 'result_type': 'IC50', 'unit': 'µM',
        'method': 'Inhibitors were pre-incubated with PD-L1-His for 15 minutes.', 'data_analysis': 'Mean of two replicates.',
        'value_meaning': 'Lower IC50 means stronger inhibition.',
        'legend': [{'symbol': '+++', 'meaning': 'IC50 below 0.1 µM'}, {'symbol': 'NT', 'meaning': 'not tested'}, {'symbol': '+', 'meaning': ''}],
        'related_results': [{'name': 'Max concentration tested (µM)', 'passage': 'p2', 'quote': 'tested up to 10 µM'},
                            {'name': 'Emax (%)', 'passage': 'p2', 'quote': 'tested up to 10 µM'},
                            {'name': 'Z-prime', 'passage': 'p2', 'quote': 'no such text'},
                            {'name': 'Cmax (nM)', 'passage': 'p2', 'quote': 'tested up to 10 µM'}],
        'evidence': [
            {'passage': 'p1', 'quote': 'pre-incubated with PD-L1-His (10 nM final)'},
            {'passage': 'p1', 'quote': 'the mixture was washed three times'},
            {'passage': 'p9', 'quote': 'anything'},
            {'passage': 'p2', 'quote': '+++ designates IC50 below 0.1 µM'},
        ],
    }]), columns, sources)[0]
    assert described['method'].startswith('Inhibitors were pre-incubated') and described['data_analysis'] == 'Mean of two replicates.'
    assert described['result_type'] == 'IC50 (µM)' and described['assay_class'] == 'Pharmacology' and described['unit'] == 'µM'
    assert described['protocol_pages'] == [33, 35]
    assert [entry['page'] for entry in described['evidence']] == [33, 35]
    assert described['legend'] == [{'symbol': '+++', 'meaning': 'IC50 below 0.1 µM'}]
    assert described['related_results'] == [{'name': 'Max concentration tested (µM)', 'page': 35, 'quote': 'tested up to 10 µM'}]
    assert described['standard_missing'] == ['ACTmax (%)', 'ACTmin (%)', 'ACTmax conc (µM)', 'ACTmin conc (µM)', 'R-squared', 'Z-prime', 'Activity class']
    assert described['status'] == 'described'


def test_response_without_support_clears_the_method_and_rejects_missing_columns():
    sources = [{'id': 'p1', 'page': 33, 'text': 'Unrelated prose about formulations.'}]
    columns = [{'column_id': 'c1', 'column': COLUMN, 'values': ['0.0042'], 'passages': ['p1']}]
    described = assay_context.parse_response(describe([{
        'column_id': 'c1', 'assay_class': 'Other', 'result_type': 'HTRF IC50', 'unit': '', 'method': 'Invented procedure.',
        'data_analysis': 'Invented fit.', 'value_meaning': '', 'legend': [], 'related_results': [],
        'evidence': [{'passage': 'p1', 'quote': 'Invented procedure.'}],
    }]), columns, sources)[0]
    assert described['method'] == described['data_analysis'] == '' and described['status'] == 'not_described'
    assert described['protocol_pages'] == [] and described['standard_missing'] == [] and described['result_type'] == 'HTRF IC50'
    with pytest.raises(ValueError, match='every column exactly once'):
        assay_context.parse_response(describe([]), columns, sources)
    with pytest.raises(ValueError, match='no JSON object'):
        assay_context.parse_response('not json', columns, sources)


def test_describe_uses_saved_page_text_and_stores_the_context(tmp_path, monkeypatch):
    from utils import llm_utils

    (tmp_path / 'assay_page_contents.json').write_text(json.dumps({'33': PROTOCOL_PAGE, '34': RESULT_PAGE}), encoding='utf-8')
    calls = []

    def run_text_json_task(**kwargs):
        calls.append(kwargs)
        sources = {entry['id']: entry['text'] for entry in _sources(kwargs['prompt'])}
        quote = 'pre-incubated with PD-L1-His (10 nM final)'
        passage = next(key for key, text in sources.items() if quote in text)
        return kwargs['parser'](describe([{
            'column_id': 'c1', 'assay_class': 'Pharmacology', 'result_type': 'IC50 (µM)', 'unit': 'µM',
            'method': 'Inhibitors are pre-incubated with PD-L1-His before PD-1-Ig is added.', 'data_analysis': '',
            'value_meaning': 'IC50 in µM; lower is more potent.', 'legend': [], 'related_results': [],
            'evidence': [{'passage': passage, 'quote': quote}],
        }]))

    monkeypatch.setattr(llm_utils, 'run_text_json_task', run_text_json_task)
    monkeypatch.setattr('pipeline.load_assay_name_sources', lambda *args, **kwargs: pytest.fail('OCR must not run for saved pages'))
    described = assay_context.describe_task_assays('source.pdf', tmp_path, 'en', {COLUMN: ['0.0042', '0.0036']}, [33], [34])
    assert described[0]['status'] == 'described' and described[0]['protocol_pages'] == [33]
    assert assay_context.load_assay_context(tmp_path) == described
    assert calls[0]['task_name'] == 'describe_assays' and calls[0]['response_schema']['properties']['assays']['items']['properties']['column_id']['enum'] == ['c1']
    assert 'Pharmacology' in calls[0]['response_schema']['properties']['assays']['items']['properties']['assay_class']['enum']
    assert described[0]['standard_missing'][:2] == ['ACTmax (%)', 'ACTmin (%)']
    assert 'PD-L1-His (10 nM final)' in calls[0]['prompt'] and '[p1] PDF page' in calls[0]['prompt']


def _sources(prompt):
    return [{'id': line.split(']')[0][1:], 'text': line.split(': ', 1)[1]}
            for line in prompt.splitlines() if line.startswith('[p') and ' PDF page ' in line]


def test_describe_skips_tasks_without_protocol_pages_or_values(tmp_path):
    assert assay_context.describe_task_assays('source.pdf', tmp_path, 'en', {COLUMN: ['0.0042']}, [], [34]) == []
    assert assay_context.describe_task_assays('source.pdf', tmp_path, 'en', {'COMPOUND_ID': ['x']}, [33], [34]) == []
    assert assay_context.load_assay_context(tmp_path) == []


def test_describe_leaves_out_helper_columns_and_splits_large_requests(tmp_path, monkeypatch):
    from utils import llm_utils

    targets = [f'Target{number}' for number in range(1, 14)]
    page = '\n\n'.join(f'{target} kinase assay with cells read by luminescence.' for target in targets) + '\n\n' + PROTOCOL_PAGE
    (tmp_path / 'assay_page_contents.json').write_text(json.dumps({'33': page}), encoding='utf-8')
    values = {f'{target} · IC50 (µM)': ['0.1'] for target in targets}
    values[COLUMN] = ['0.0042']
    values.update({f'{COLUMN}__{suffix}': ['x'] for suffix in ('source_page', 'source_cell', 'method', 'confidence')})
    calls = []

    def run_text_json_task(**kwargs):
        calls.append(kwargs)
        sources = _sources(kwargs['prompt'])
        return kwargs['parser'](describe([{
            'column_id': column_id, 'assay_class': 'Pharmacology', 'result_type': 'IC50 (µM)', 'unit': 'µM',
            'method': 'Cells were read by luminescence.', 'data_analysis': '', 'value_meaning': '', 'legend': [],
            'related_results': [], 'evidence': [{'passage': sources[0]['id'], 'quote': sources[0]['text'][:30]}],
        } for column_id in kwargs['response_schema']['properties']['assays']['items']['properties']['column_id']['enum']]))

    monkeypatch.setattr(llm_utils, 'run_text_json_task', run_text_json_task)
    described = assay_context.describe_task_assays('source.pdf', tmp_path, 'en', values, [33], [])
    assert [item['column'] for item in described] == [*values][:14]
    assert sorted(call['metadata']['column_count'] for call in calls) == [2, 6, 6]
    assert all(call['metadata']['split'] == 0 for call in calls)
    assert all('__' not in line for call in calls for line in call['prompt'].splitlines() if line.startswith('{'))
    assert assay_context.load_assay_context(tmp_path) == described


def test_describe_splits_a_step_that_hits_the_output_limit(tmp_path, monkeypatch):
    from utils import llm_utils
    from utils.model_harness import ModelOutputLimitError

    targets = [f'Target{number}' for number in range(1, 5)]
    page = '\n\n'.join(f'{target} kinase assay with cells read by luminescence.' for target in targets)
    (tmp_path / 'assay_page_contents.json').write_text(json.dumps({'33': page}), encoding='utf-8')
    values = {f'{target} · IC50 (µM)': ['0.1'] for target in targets}
    values.update({'SUBJECT_ID': ['s1'], 'RECORD_ID': ['r1']})
    sizes = []

    def run_text_json_task(**kwargs):
        ids = kwargs['response_schema']['properties']['assays']['items']['properties']['column_id']['enum']
        sources = _sources(kwargs['prompt'])
        sizes.append(len(ids))
        if len(ids) > 2:
            raise ModelOutputLimitError('describe_assays reached its output token limit')
        return kwargs['parser'](describe([{
            'column_id': column_id, 'assay_class': 'Pharmacology', 'result_type': 'IC50 (µM)', 'unit': 'µM',
            'method': 'Cells were read by luminescence.', 'data_analysis': '', 'value_meaning': '', 'legend': [],
            'related_results': [], 'evidence': [{'passage': sources[0]['id'], 'quote': sources[0]['text'][:30]}],
        } for column_id in ids]))

    monkeypatch.setattr(llm_utils, 'run_text_json_task', run_text_json_task)
    described = assay_context.describe_task_assays('source.pdf', tmp_path, 'en', values, [33], [])
    assert sorted(sizes) == [2, 2, 4]
    assert [item['column'] for item in described] == [f'{target} · IC50 (µM)' for target in targets]
    assert [item['status'] for item in described] == ['described'] * 4


def test_standard_fields_carry_the_reported_unit():
    sources = [{'id': 'p1', 'page': 28, 'text': 'presumably by inhibiting the HDAC activity (IC50 = 35.8 nM)'}]
    columns = [{'column_id': 'c1', 'column': 'HDAC · IC50 (nM)', 'values': ['35.8'], 'passages': ['p1']}]
    base = {'column_id': 'c1', 'assay_class': 'Pharmacology', 'unit': 'nM', 'method': 'Inhibits HDAC.', 'data_analysis': '',
            'value_meaning': '', 'legend': [], 'related_results': [], 'evidence': [{'passage': 'p1', 'quote': 'IC50 = 35.8 nM'}]}

    def described(**changes):
        return assay_context.parse_response(describe([{**base, **changes}]), columns, sources)[0]

    assert described(result_type='IC50 (µM)')['result_type'] == 'IC50 (nM)'
    assert described(result_type='IC50 (µM)', unit='µM')['result_type'] == 'IC50 (µM)'
    assert described(result_type='KD (nM)')['result_type'] == 'KD (nM)'
    serum = assay_context.parse_response(describe([{**base, 'assay_class': 'Metabolic and plasma stability', 'result_type': 'T-half (min)',
                                                    'unit': 'h', 'evidence': []}]), columns, sources)[0]
    assert serum['result_type'] == 'T-half (h)' and serum['standard_missing'] == [
        'CLint (µl/min/million cells)', 'CLint (µl/min/mg)', 'Percent remaining (%)']
    assert assay_context.missing_fields('Metabolic and plasma stability', 'CLint (µl/min/mg)', ['T-half (min)']) == [
        'CLint (µl/min/million cells)', 'Percent remaining (%)']


def test_readers_can_request_assay_descriptions_without_owning_the_task():
    from types import SimpleNamespace
    from frontend.backend.task_connection import can_access_task, http_request

    def request(method, route):
        path = '/api/tasks/first' + route
        return SimpleNamespace(method=method, url=SimpleNamespace(path=path), headers={}, cookies={}, state=SimpleNamespace(),
                               scope={'route': SimpleNamespace(path='/api/tasks/{task_id}' + route), 'path': path})

    token = http_request.set(request('GET', '/assay-context'))
    try:
        assert can_access_task(None, None, 'owner', 'first')
        http_request.set(request('POST', '/assay-context'))
        assert can_access_task(None, None, 'owner', 'first')
        http_request.set(request('POST', '/resume'))
        assert not can_access_task(None, None, 'owner', 'first')
    finally:
        http_request.reset(token)


def test_on_demand_descriptions_follow_the_task_provider():
    from types import SimpleNamespace
    from frontend.backend import main
    from utils import perception_provider

    seen = []

    def note():
        seen.append((perception_provider.provider(), perception_provider.current_task_id(), perception_provider.current_connection()))

    task = SimpleNamespace(id='first', params={'perception_provider': 'deployment'}, metadata={'connection': 'conn'})
    perception_provider.set_provider('agent')
    try:
        with main._task_model_scope(task):
            note()
        assert seen.pop() == ('deployment', '', '')
        task.params['perception_provider'] = 'agent'
        with main._task_model_scope(task):
            note()
        assert seen.pop() == ('agent', 'first', 'conn')
        assert perception_provider.current_task_id() == '' and perception_provider.current_connection() == ''
    finally:
        perception_provider.set_provider('')


def test_descriptions_finished_before_an_output_limit_are_kept(monkeypatch, tmp_path):
    from utils import assay_context, llm_utils
    from utils.model_harness import ModelOutputLimitError

    asked = []

    def run(**kwargs):
        ids = re.findall(r'"column_id": "(c\d+)"', kwargs["prompt"])
        asked.append(ids)
        if len(asked) == 1:
            answer = json.dumps({"assays": [_description(cid) for cid in ids[:2]]})
            raise ModelOutputLimitError("cut", answer[:-1] + ', {"column_id": "c3", "assay_class": "P')
        return kwargs["parser"](json.dumps({"assays": [_description(cid) for cid in ids]}))

    monkeypatch.setattr(llm_utils, "run_text_json_task", run)
    monkeypatch.setattr(assay_context, "STEP_COLUMNS", 4)
    monkeypatch.setattr(assay_context, "load_page_text", lambda output_dir: {"7": "Protocol\nCells were incubated for 1 h.\n", "9": "Results\n"})
    columns = {f"Assay {number}": [str(number)] for number in range(4)}
    described = assay_context.describe_task_assays("x.pdf", str(tmp_path), "en", columns, [7], [9])
    assert [len(ids) for ids in asked] == [4, 2]
    assert sorted(item["column"] for item in described) == [f"Assay {number}" for number in range(4)]


def _description(column_id):
    return {"column_id": column_id, "assay_class": "Other", "result_type": "", "unit": "", "method": "", "data_analysis": "",
            "value_meaning": "cells were incubated", "legend": [], "related_results": [], "evidence": []}
