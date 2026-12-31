import json

import pytest

from utils import llm_utils
from utils.model_harness import ModelContractError


def test_a_verifier_answer_that_omits_a_compound_is_a_contract_error(monkeypatch):
    seen = {}

    def run(*, parser, **kwargs):
        seen['parse'] = parser
        return {'1a': {}, '1b': {}}

    monkeypatch.setattr(llm_utils.perception_provider, 'resampling_enabled', lambda: True)
    monkeypatch.setattr(llm_utils, 'run_text_json_task', run)
    llm_utils.verify_compound_id_assignments('page text', ['1a', '1b'], {'1a': {'value': '1'}, '1b': {'value': '2'}})
    rejected = {'valid_current_id': False, 'canonical_compound_id': 'None', 'confidence': 'high', 'reason': 'not printed'}

    with pytest.raises(ModelContractError, match='missing compound IDs: 1b'):
        seen['parse'](json.dumps({'1a': rejected}))
    assert seen['parse'](json.dumps({'1a': rejected, '1b': rejected})) == {}


def test_a_link_beyond_the_alias_needs_printed_evidence(monkeypatch):
    seen = {}

    def run(*, parser, **kwargs):
        seen['parse'] = parser
        return {}

    monkeypatch.setattr(llm_utils, 'run_text_json_task', run)
    llm_utils.verify_compound_id_assignments(
        'Example 4 was compound B-21. Table 1 lists Ex. No. 4 with an EC50 of 3 nM.', ['B-21'], {'4': {'value': '3'}},
        ask_agent=True)
    decision = {'valid_current_id': True, 'canonical_compound_id': 'B-21', 'confidence': 'high', 'reason': 'example 4 is B-21'}

    unproven = seen['parse'](json.dumps({'4': decision}))
    assert list(unproven) == ['4'] and unproven['4']['assay_match']['structure_id_supported'] is False
    proven = seen['parse'](json.dumps({'4': {**decision, 'evidence': 'Example 4 was compound B-21'}}))
    assert list(proven) == ['B-21']
    assert proven['B-21']['assay_match']['structure_id_supported'] is True
    assert proven['B-21']['assay_match']['printed_compound_id'] == '4'
    assert seen['parse'](json.dumps({'4': {**decision, 'evidence': 'Example 9 was compound B-21'}}))['4']['assay_match']['structure_id_supported'] is False
