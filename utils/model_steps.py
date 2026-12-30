from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from utils import perception_provider
from utils.model_harness import ModelOutputLimitError


def plan_steps(items, size, measure=len, budget=0):
    steps, start = [], 0
    for index in range(1, len(items) + 1):
        too_many = index - start >= size
        too_long = bool(budget) and index - start > 1 and measure(items[start:index]) > budget
        if too_many or too_long:
            end = index if too_many else index - 1
            steps.append((start, items[start:end], 0))
            start = end
    if start < len(items):
        steps.append((start, items[start:], 0))
    return steps


def run_item_steps(items, measure, send, *, size, budget=0, concurrency=1, splits=3):
    steps = plan_steps(items, size, measure, budget)
    done, failure = {}, None
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool, perception_provider.CollectRequests() as batch:
        while steps:
            futures = [(step, pool.submit(perception_provider.propagate(send), step[1], step[2])) for step in steps]
            steps, waiting = [], []
            for step, future in futures:
                try:
                    done[step[0]] = future.result()
                except perception_provider._Deferred:
                    waiting.append(step)
                except ModelOutputLimitError as exc:
                    start, group, depth = step
                    if len(group) == 1 or depth >= splits:
                        failure = failure or exc
                        continue
                    half = (len(group) + 1) // 2
                    steps += [(start, group[:half], depth + 1), (start + half, group[half:], depth + 1)]
                except BaseException as exc:
                    failure = failure or exc
            steps += waiting
            if waiting and not batch.flush():
                break
    if failure is not None:
        raise failure
    return [item for start in sorted(done) for item in done[start]]
