import os
from pathlib import Path
from threading import Lock

from utils.molsight_service import MolsightService

WORKER = Path(__file__).with_name("markushglyph_worker.py")


class MarkushGlyphService(MolsightService):
    def __init__(self):
        super().__init__()
        self.python = os.environ.get("MARKUSHGLYPH_PYTHON", "")
        self.adapter = os.environ.get("MARKUSHGLYPH_ADAPTER", "")
        self.base_model = os.environ.get("MARKUSHGLYPH_BASE_MODEL", "")
        self._startup_timeout = float(os.environ.get("MARKUSHGLYPH_STARTUP_TIMEOUT_S", "120"))
        self._prediction_timeout = float(os.environ.get("MARKUSHGLYPH_PREDICTION_TIMEOUT_S", "180"))

    @property
    def enabled(self) -> bool:
        return bool(
            self.python
            and self.adapter
            and self.base_model
            and WORKER.is_file()
            and Path(self.python).is_file()
            and (Path(self.adapter) / "adapter_model.safetensors").is_file()
            and (Path(self.adapter) / "adapter_config.json").is_file()
            and (Path(self.base_model) / "config.json").is_file()
        )

    def _worker_command(self) -> list[str]:
        return [
            self.python,
            str(WORKER),
            "--adapter",
            self.adapter,
            "--base-model",
            self.base_model,
            "--device",
            os.environ.get("MARKUSHGLYPH_DEVICE", "cuda:0"),
        ]

    def _worker_environment(self) -> dict[str, str]:
        env = dict(os.environ)
        if gpu := env.get("MARKUSHGLYPH_GPU"):
            env["CUDA_VISIBLE_DEVICES"] = gpu
        return env

    def _worker_log(self) -> str:
        return os.environ.get("MARKUSHGLYPH_WORKER_LOG", "/tmp/markushglyph_worker_stderr.log")


_SERVICE: MarkushGlyphService | None = None
_SERVICE_LOCK = Lock()


def markushglyph_service() -> MarkushGlyphService:
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is None:
            _SERVICE = MarkushGlyphService()
        return _SERVICE
