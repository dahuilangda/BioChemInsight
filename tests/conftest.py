"""Shared test configuration.

Model calls default to the agent file protocol so the suite never reaches
the configured models: an un-stubbed call raises PerceptionPromptNeeded at
once instead of a network request or a wait. Ledgers go to a scratch
directory, never to the deployment's. Individual tests opt back into a
model explicitly when the model is the subject.
"""
import os
import tempfile

import pytest

_scratch = tempfile.mkdtemp(prefix="bci-tests-")
os.environ.setdefault("PERCEPTION_PROVIDER", "agent")
os.environ.setdefault("PERCEPTION_WAIT_SECONDS", "0")
os.environ.setdefault("PERCEPTION_REQUEST_DIR", os.path.join(_scratch, "perception"))
os.environ.setdefault("METER_DIR", os.path.join(_scratch, "metering"))


@pytest.fixture(autouse=True)
def no_live_ocr(monkeypatch):
    import constants
    import requests
    from utils import paddleocr_client
    monkeypatch.setattr(constants, "PADDLEOCR_SERVER_URL", "http://127.0.0.1:9", raising=False)

    def refused(*args, **kwargs):
        raise requests.ConnectionError("the test suite does not reach the OCR service")
    monkeypatch.setattr(paddleocr_client, "fetch_word_boxes", refused)
