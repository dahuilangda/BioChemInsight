from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Callable

from utils.model_harness import UNANSWERED_ERRORS

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TextTask:
    name: str
    prompt: Callable[[dict], str]
    schema: Callable[[dict], dict] | None
    parse: Callable[[str, dict], Any]
    timeout_seconds: float | None = 150

    def run(self, request: dict, *, audit_path=None, check_cancel=None, metadata=None, **options) -> Any:
        from utils.llm_utils import run_text_json_task

        if check_cancel:
            check_cancel()
        return run_text_json_task(
            task_name=self.name, prompt=self.prompt(request), parser=lambda text: self.parse(text, request),
            response_schema=self.schema(request) if self.schema else None, audit_path=audit_path,
            timeout_seconds=self.timeout_seconds, metadata=metadata, **options,
        )


@dataclass(frozen=True)
class VisionTask:
    name: str
    prompt: Callable[..., str]
    parse: Callable[[str], dict]
    failure: Callable[[BaseException], dict]
    response_key: str | None = 'raw_response'
    ok_key: str = 'model_call_ok'

    def run(self, image_file, *prompt_args, prompt=None, audit_path=None, metadata=None, **options) -> dict:
        from utils.llm_utils import run_vision_json_task

        if not os.path.exists(image_file):
            raise FileNotFoundError(f"Image file for {self.name} not found: {image_file}")

        def parse(text):
            parsed = self.parse(text)
            if self.response_key:
                parsed[self.response_key] = text or ''
            return parsed

        try:
            payload = run_vision_json_task(
                task_name=self.name, image_file=image_file, prompt=prompt or self.prompt(*prompt_args),
                parser=parse, audit_path=audit_path, metadata=metadata, **options,
            )
            payload[self.ok_key] = True
            return payload
        except UNANSWERED_ERRORS:
            raise
        except Exception as exc:
            logger.warning("%s failed for %s: %s", self.name, image_file, exc)
            return self.failure(exc)
