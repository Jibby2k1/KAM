"""Owner artifact plumbing for the E424 train and blind rank stages."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat


HEX = re.compile(r"[0-9a-f]{64}\Z")


class Stop(ValueError):
    """Source-safe failing gate."""


def need(condition, code):
    if not condition:
        raise Stop(code)


def pin(value):
    return type(value) is str and HEX.fullmatch(value) is not None


def encode(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")


def digest(data):
    return sha256(data).hexdigest()


def stable_json(data):
    try:
        obj = json.loads(data)
        need(encode(obj) == data, "noncanonical-json")
    except (ValueError, TypeError, UnicodeError, RecursionError, OverflowError) as error:
        if isinstance(error, Stop):
            raise
        raise Stop("malformed-json") from None
    return obj


def inode(path, limit, *, private=True):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    handle = os.fdopen(fd, "rb")
    info = os.fstat(handle.fileno())
    mode = stat.S_IMODE(info.st_mode)
    try:
        need(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
             and mode in ((0o600,) if private else (0o600, 0o644))
             and 0 < info.st_size <= limit, "owner-file-or-size")
    except BaseException:
        handle.close()
        raise
    return handle, info.st_size


def read_bytes(path, want, limit, *, private=True):
    need(pin(want), "missing-expected-artifact-pin")
    handle, size = inode(path, limit, private=private)
    with handle:
        raw = handle.read(size + 1)
    need(len(raw) == size and digest(raw) == want, "artifact-hash-or-size")
    return raw


def lines(raw, rows):
    records = raw.split(b"\n")
    need(len(records) == rows + 1 and records[-1] == b"" and all(records[:-1]), "role-row-denominator")
    return [stable_json(line + b"\n") for line in records[:-1]]


def write_new(path, raw):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
    return digest(raw)


def fresh_owner(path):
    need(path.is_absolute() and path.parent == path.parent.resolve()
         and not path.exists() and not path.is_symlink(), "fresh-owner-path")
    path.mkdir(mode=0o700)


def manifest_file(path):
    with path.open("rb") as stream:
        return __import__("hashlib").file_digest(stream, "sha256").hexdigest()


def stage_lock(here, filename, wanted, roster):
    raw = (here / filename).read_bytes()
    need(digest(raw) == wanted, "stage-manifest-pin")
    members = {}
    for line in raw.decode("ascii").splitlines():
        member_pin, name = line.split(maxsplit=1)
        location = here / name
        need(name in roster and name not in members and pin(member_pin) and Path(name).name == name
             and not location.is_symlink() and manifest_file(location) == member_pin, "stage-member-pin")
        members[name] = member_pin
    need(set(members) == set(roster), "stage-member-roster")
    return members
