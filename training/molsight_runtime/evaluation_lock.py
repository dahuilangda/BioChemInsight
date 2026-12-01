from collections.abc import Iterator
from contextlib import contextmanager
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path


@contextmanager
def evaluation_lock(directory: Path) -> Iterator[None]:
    lock = directory / ".capability-evaluation.lock"
    with lock.open("a") as stream:
        try:
            flock(stream, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another evaluation is writing to {directory}") from None
        yield
