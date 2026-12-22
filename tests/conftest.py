"""Tests never depend on which voice models happen to be installed on this machine."""

import os

os.environ["DEEPCUTS_VOICE_MODELS"] = os.path.join(os.path.dirname(__file__), "no-voice-models")
os.environ.pop("DEEPCUTS_VOICE_MODEL", None)
