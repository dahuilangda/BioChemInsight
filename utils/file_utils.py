import hashlib
import os
import json
from functools import lru_cache


@lru_cache(maxsize=64)
def _digest(path, size, mtime_ns):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def file_sha256(path):
    stat = os.stat(path)
    return _digest(os.path.abspath(path), stat.st_size, stat.st_mtime_ns)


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
