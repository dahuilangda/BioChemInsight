import hashlib
import os
import json
import tempfile
import threading
from functools import lru_cache


@lru_cache(maxsize=64)
def _digest(path, size, mtime_ns):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def file_sha256(path):
    stat = os.stat(path)
    return _digest(os.path.abspath(path), stat.st_size, stat.st_mtime_ns)


def temporary_file(suffix: str) -> str:
    descriptor, path = tempfile.mkstemp(suffix=suffix)
    os.close(descriptor)
    return path


_JSONL_CACHE = {}
_JSONL_CACHE_LOCK = threading.Lock()


def read_jsonl(path):
    try:
        stat = os.stat(path)
    except FileNotFoundError:
        forget_jsonl(path)
        return []
    file_id = (stat.st_dev, stat.st_ino)
    with _JSONL_CACHE_LOCK:
        cached = _JSONL_CACHE.get(path)
        appended = bool(cached) and cached[0] == file_id and cached[1] <= stat.st_size
        if appended and (cached[1], cached[2]) == (stat.st_size, stat.st_mtime_ns):
            return list(cached[3])
        offset, rows, last = (cached[1], list(cached[3]), cached[4]) if appended else (0, [], b"")
    with open(path, "rb") as handle:
        if last:
            handle.seek(offset - len(last))
            if handle.read(len(last)) != last:
                offset, rows = 0, []
        handle.seek(offset)
        for raw in handle:
            if not raw.endswith(b"\n"):
                try:
                    rows.append(json.loads(raw))
                except ValueError:
                    pass
                break
            offset += len(raw)
            last = raw
            try:
                rows.append(json.loads(raw))
            except ValueError:
                continue
    with _JSONL_CACHE_LOCK:
        if len(_JSONL_CACHE) >= 512:
            _JSONL_CACHE.clear()
        _JSONL_CACHE[path] = (file_id, offset, stat.st_mtime_ns, tuple(rows), last)
    return rows


def forget_jsonl(path):
    with _JSONL_CACHE_LOCK:
        _JSONL_CACHE.pop(path, None)


def read_text_file(file_path, encoding='utf-8'):
    with open(file_path, 'r', encoding=encoding) as file:
        return file.read()

def write_text_file(file_path, content, encoding='utf-8'):
    with open(file_path, 'w', encoding=encoding) as file:
        file.write(content)

def read_json_file(file_path, encoding='utf-8'):
    with open(file_path, 'r', encoding=encoding) as file:
        return json.load(file)

def write_json_file(file_path, data, encoding='utf-8', indent=2):
    with open(file_path, 'w', encoding=encoding) as file:
        json.dump(data, file, ensure_ascii=False, indent=indent)

def create_directory(directory_path):
    os.makedirs(directory_path, exist_ok=True)

def get_file_basename(file_path):
    return os.path.splitext(os.path.basename(file_path))[0]

def get_absolute_path(file_path):
    return os.path.abspath(file_path)
