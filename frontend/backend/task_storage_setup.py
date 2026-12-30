import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .task_database import TaskDatabase, task_database_path


def provision(path):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".task-setup-", dir=path.parent) as directory:
        staging = Path(directory) / path.name
        database = TaskDatabase.initialize(staging)
        with database.connect() as db:
            if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise RuntimeError("Task database failed integrity check")
            if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
                raise RuntimeError("Task database failed foreign key check")
            if db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                raise RuntimeError("Task database checkpoint is busy")
        os.link(staging, path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--initialize", action="store_true", required=True)
    parser.parse_args()
    provision(task_database_path())


if __name__ == "__main__":
    main()
