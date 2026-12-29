from __future__ import annotations

import os

try:
    import constants as project_constants
except ImportError:
    project_constants = None


def setting(name: str, default):
    env_value = os.getenv(name)
    if env_value not in (None, ""):
        return env_value
    if project_constants is not None and hasattr(project_constants, name):
        return getattr(project_constants, name)
    return default


def int_setting(name: str, default: int) -> int:
    return int(setting(name, default))


def float_setting(name: str, default: float) -> float:
    return float(setting(name, default))


DEFAULT_OCR_LANG = str(setting("PADDLEOCR_LANG", "auto") or "auto")
PADDLEOCR_SERVER_URL = str(setting("PADDLEOCR_SERVER_URL", "") or "")
API_ALLOWED_ORIGINS = [origin.strip() for origin in str(setting("API_ALLOWED_ORIGINS", "") or "").split(",") if origin.strip()]
