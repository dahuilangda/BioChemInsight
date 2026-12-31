from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

from utils import perception_provider
from utils.model_harness import ModelContractError, ModelOutputLimitError


class Step(NamedTuple):
    start: int
    items: list
    depth: int = 0


def plan_steps(items, size, measure=len, budget=0):
    steps, start = [], 0
    for index in range(1, len(items) + 1):
        full = index - start >= size
        oversize = bool(budget) and index - start > 1 and measure(items[start:index]) > budget
        if full or oversize:
            end = index if full else index - 1
            steps.append(Step(start, items[start:end]))
            start = end
    if start < len(items):
        steps.append(Step(start, items[start:]))
    return steps


def run_item_steps(items, measure, send, *, size, budget=0, concurrency=1, splits=3, salvage=None, reasks=0):
    steps = plan_steps(items, size, measure, budget)
    done, failure, reasked = {}, None, {}
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool, perception_provider.CollectRequests() as batch:
        while steps:
            futures = [(step, pool.submit(perception_provider.propagate(send), step.items, step.depth)) for step in steps]
            steps, waiting = [], []
            for step, future in futures:
                try:
                    done[step.start] = future.result()
                except perception_provider._Deferred:
                    waiting.append(step)
                except ModelOutputLimitError as exc:
                    kept = salvage(step.items, exc) if salvage else ()
                    offset = len(kept[0]) if kept else 0
                    rest = step.items[offset:]
                    if offset:
                        done[step.start] = kept[1]
                    elif len(rest) == 1 or step.depth >= splits:
                        failure = failure or exc
                        continue
                    if not rest:
                        continue
                    if offset or len(rest) == 1 or step.depth >= splits:
                        steps.append(Step(step.start + offset, rest, step.depth + 1))
                    else:
                        half = (len(rest) + 1) // 2
                        steps += [Step(step.start + offset, rest[:half], step.depth + 1),
                                  Step(step.start + offset + half, rest[half:], step.depth + 1)]
                except ModelContractError as exc:
                    if reasked.get(step.start, 0) >= reasks:
                        failure = failure or exc
                    else:
                        reasked[step.start] = reasked.get(step.start, 0) + 1
                        steps.append(step)
                except BaseException as exc:
                    failure = failure or exc
            steps += waiting
            if waiting and not batch.flush():
                break
    if failure is not None:
        raise failure
    return [item for start in sorted(done) for item in done[start]]
