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
