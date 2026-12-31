import json
import threading

import pytest

from utils import model_steps, perception_provider
from utils import model_harness
from utils.model_harness import ModelOutputLimitError, ModelRequestError


def test_plan_steps_splits_by_size_and_by_budget():
    items = list(range(14))
    assert model_steps.plan_steps(items, 6) == [(0, items[:6], 0), (6, items[6:12], 0), (12, items[12:], 0)]
    assert model_steps.plan_steps([], 6) == []
    assert model_steps.plan_steps(items, 20) == [(0, items, 0)]
    weights = {0: 10, 1: 10, 2: 10, 3: 1, 4: 1, 5: 1, 6: 50}
    steps = model_steps.plan_steps([0, 1, 2, 3, 4, 5, 6], 6, lambda group: sum(weights[item] for item in group), 30)
    assert [(start, group) for start, group, _ in steps] == [(0, [0, 1, 2]), (3, [3, 4, 5]), (6, [6])]
    assert all(depth == 0 for _, _, depth in steps)


def test_steps_run_in_parallel_and_merge_in_item_order():
    seen = []

    def send(group, depth):
        seen.append(list(group))
        return [f'{item}!' for item in group]

    assert model_steps.run_item_steps(list('abcdefghijklm'), len, send, size=4, concurrency=3) == [f'{item}!' for item in 'abcdefghijklm']
    assert sorted(len(group) for group in seen) == [1, 4, 4, 4]


def test_output_limit_splits_a_step_until_it_fits():
    sizes = []

    def send(group, depth):
        sizes.append((len(group), depth))
        if len(group) > 2:
            raise ModelOutputLimitError('describe_assays reached its output token limit')
        return [{'column': item} for item in group]

    described = model_steps.run_item_steps(list('abcdefgh'), len, send, size=8)
    assert described == [{'column': item} for item in 'abcdefgh']
    assert sorted(sizes) == [(2, 2), (2, 2), (2, 2), (2, 2), (4, 1), (4, 1), (8, 0)]


def test_output_limit_on_a_single_item_or_beyond_the_split_budget_is_raised():
    def never_fits(group, depth):
        raise ModelOutputLimitError('limit')

    with pytest.raises(ModelOutputLimitError, match='limit'):
        model_steps.run_item_steps(['a'], len, never_fits, size=1)
    with pytest.raises(ModelOutputLimitError, match='limit'):
        model_steps.run_item_steps(list('abcd'), len, never_fits, size=4, splits=1)


def test_other_failures_surface_after_every_step_settled():
    finished = []

    def send(group, depth):
        if 1 in group:
            raise ValueError('contract')
        finished.append(list(group))
        return group

    with pytest.raises(ValueError, match='contract'):
        model_steps.run_item_steps(list(range(8)), len, send, size=2)
    assert sorted(finished) == [[2, 3], [4, 5], [6, 7]]


def test_agent_waits_are_flushed_and_resumed_from_cached_answers(monkeypatch):
    rounds, flushes = [], []

    class Batch:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def flush(self):
            flushes.append(True)
            return bool(rounds)

    def send(group, depth):
        if not flushes:
            rounds.append(list(group))
            raise perception_provider._Deferred('request')
        return [item * 2 for item in group]

    monkeypatch.setattr(perception_provider, 'CollectRequests', Batch)
    assert model_steps.run_item_steps(list(range(6)), len, send, size=2, concurrency=2) == [0, 2, 4, 6, 8, 10]
    assert sorted(rounds) == [[0, 1], [2, 3], [4, 5]] and flushes == [True]


def test_provider_output_limit_errors_are_not_retried(tmp_path):
    audit = tmp_path / 'model_calls.jsonl'
    calls = []

    def operation():
        calls.append(1)
        raise ModelRequestError('Error code: 502 - structured output was incomplete', status=502, kind='structured_output_incomplete')

    with pytest.raises(ModelOutputLimitError, match='structured output was incomplete'):
        model_harness.run_json_task(task_name='describe_assays', channel='text', operation=operation, parser=json.loads,
                                    retry=3, audit_path=audit)
    assert len(calls) == 1
    record = json.loads(audit.read_text().strip().splitlines()[-1])
    assert record['attempts'] == 1 and record['error_type'] == 'output_limit' and record['ok'] is False
    assert model_harness.as_output_limit_error(ModelRequestError('connection reset', kind='connection')) is None
    assert model_harness.classify_exception(ModelOutputLimitError('limit')) == 'output_limit'
    assert not model_harness.is_retryable_exception(ModelOutputLimitError('limit'))


def test_nested_collection_restores_the_outer_collector():
    ident = threading.get_ident()
    outer = perception_provider.CollectRequests()
    with outer:
        with perception_provider.CollectRequests() as inner:
            assert perception_provider._COLLECTORS[ident] is inner
        assert perception_provider._COLLECTORS[ident] is outer
    assert ident not in perception_provider._COLLECTORS


def _cut_response(items, done):
    body = ', '.join(json.dumps({'id': item, 'value': f'v{item}'}) for item in items[:done])
    return ModelOutputLimitError('cut', '{"assays": [' + body + ', {"id": 3, "va')


def test_salvaged_items_are_kept_and_only_the_rest_is_asked_again():
    asked = []

    def send(group, depth):
        asked.append((list(group), depth))
        if len(group) > 2 and depth == 0:
            raise _cut_response(group, 2)
        return [{'id': item, 'value': f'v{item}'} for item in group]

    def salvage(group, exc):
        done = [item['id'] for item in (exc.complete[0] or {}).get('assays', [])]
        kept = []
        for item, decided in zip(group, done):
            if item != decided:
                break
            kept.append({'id': item, 'value': f'v{item}'})
        return kept[:2], kept[:2]

    done = model_steps.run_item_steps(list(range(5)), len, send, size=5, salvage=salvage)
    assert [item['id'] for item in done] == [0, 1, 2, 3, 4]
    assert asked == [([0, 1, 2, 3, 4], 0), ([2, 3, 4], 1)]


def test_a_cut_response_with_no_complete_items_splits_the_step():
    asked = []

    def send(group, depth):
        asked.append((list(group), depth))
        if depth == 0:
            raise ModelOutputLimitError('cut', '{"assays": [{"id')
        return group

    assert model_steps.run_item_steps(list(range(4)), len, send, size=4, salvage=lambda group, exc: []) == [0, 1, 2, 3]
    assert asked == [([0, 1, 2, 3], 0), ([0, 1], 1), ([2, 3], 1)]


def test_a_contract_error_is_reasked_once_before_it_fails():
    asked = []

    def send(group, depth):
        asked.append(list(group))
        if len(asked) == 1:
            raise model_harness.ModelContractError('column c2 lacks evidence')
        return [f'{item}!' for item in group]

    assert model_steps.run_item_steps(list('abc'), len, send, size=3, reasks=1) == ['a!', 'b!', 'c!']
    assert asked == [['a', 'b', 'c'], ['a', 'b', 'c']]

    def stubborn(group, depth):
        raise model_harness.ModelContractError('no')

    with pytest.raises(model_harness.ModelContractError):
        model_steps.run_item_steps(list('abc'), len, stubborn, size=3, reasks=1)
