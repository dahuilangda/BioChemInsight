from __future__ import annotations

import json
import os


def answer_task_requests(client, task_id: str, reader=None) -> list[dict]:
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
