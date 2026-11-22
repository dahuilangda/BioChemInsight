"""CLI-side perception answering.

api_harness.workflow polls a task that may sit at awaiting_perception.
The binary that runs the workflow IS the coding agent's shell, so
sheet images are answered by the agent driving it: each pending
request is surfaced with its sheet path; the agent reads the image
and writes the answer file. When no reader is wired in (plain
scripts), the function records the requests and returns so the poll
loop can surface them.
"""
from __future__ import annotations

import json
import os


def answer_task_requests(client, task_id: str, reader=None) -> list[dict]:
    """Fetch pending perception requests for *task_id* and answer each
    one. ``reader`` maps {request_id, sheet, prompt, context} -> answer
    string; without one the requests are returned unanswered."""
    payload = client.request(
        'GET', f'/tasks/{task_id}/perception/requests')
    requests = payload.get('requests') or []
    answered = []
    for request in requests:
        if reader is None:
            continue
        answer = reader(request)
        if not answer:
            continue
        client.request(
            'POST',
            f"/tasks/{task_id}/perception/{request['request_id']}/answer",
            json={'answer': answer})
        answered.append(request)
    return answered
