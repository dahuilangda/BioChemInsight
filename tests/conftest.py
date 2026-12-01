"""Shared test configuration.

Model calls default to the agent file protocol so the suite never reaches
the configured models: an un-stubbed call raises PerceptionPromptNeeded at
once instead of a network request or a wait. Ledgers go to a scratch
directory, never to the deployment's. Individual tests opt back into a
model explicitly when the model is the subject.
"""
import os
import tempfile

_scratch = tempfile.mkdtemp(prefix="bci-tests-")
os.environ.setdefault("PERCEPTION_PROVIDER", "agent")
os.environ.setdefault("PERCEPTION_WAIT_SECONDS", "0")
os.environ.setdefault("PERCEPTION_REQUEST_DIR", os.path.join(_scratch, "perception"))
os.environ.setdefault("METER_DIR", os.path.join(_scratch, "metering"))
