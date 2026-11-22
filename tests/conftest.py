"""Shared test configuration.

Vision calls default to the agent file protocol so the suite never
reaches the configured vision model: an un-stubbed call raises
PerceptionPromptNeeded instead of a network request. Individual tests
opt back into the model explicitly when the model is the subject.
"""
import os

os.environ.setdefault("PERCEPTION_PROVIDER", "agent")
