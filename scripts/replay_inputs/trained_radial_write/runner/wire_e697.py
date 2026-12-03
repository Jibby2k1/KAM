"""Local-only mode-restricted packets for the E697 split source and score roles."""
from hashlib import sha256
import json
import os
from pathlib import Path
from stat import S_IMODE

import numpy as np


def need(check, reason):
    if not check:
        raise ValueError(reason)


def file_digest(path):
    with path.open("rb") as file:
        return sha256_stream(file)


def sha256_stream(file):
    digest = sha256()
    for block in iter(lambda: file.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")


def private(path, maximum):
    need(path.is_absolute() and path.is_file() and path.resolve() == path
         and S_IMODE(path.stat().st_mode) == 0o600 and path.stat().st_uid == os.geteuid()
         and 0 < path.stat().st_size <= maximum, "e697-local-private-file")
    return path


def room(path):
    need(path.is_absolute() and path.is_dir() and path.resolve() == path
         and S_IMODE(path.stat().st_mode) == 0o700 and path.stat().st_uid == os.geteuid(),
         "e697-local-private-directory")
    return path


def write_wire(path, obj):
    with path.open("xb") as file:
        file.write(encoded(obj))
    private(path, 1 << 20)
    return file_digest(path)


def read_wire(path, pin):
    data = private(path, 1 << 20).read_bytes()
    need(sha256(data).hexdigest() == pin, "e697-local-receipt-digest")
    obj = json.loads(data)
    need(encoded(obj) == data, "e697-canonical-receipt")
    return obj


def save_array(path, array):
    with path.open("xb") as file:
        np.save(file, array, allow_pickle=False)
    private(path, 100 << 20)
    return file_digest(path)


def read_array(path, pin, shape, dtype):
    need(file_digest(private(path, 100 << 20)) == pin, "e697-array-digest")
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    need(values.shape == shape and values.dtype == np.dtype(dtype) and values.flags.c_contiguous,
         "e697-array-descriptor")
    need(np.isfinite(values).all(), "e697-array-finite")
    return values
