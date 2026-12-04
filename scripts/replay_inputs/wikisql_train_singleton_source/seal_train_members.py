#!/usr/bin/env python3
"""Seal the three WikiSQL publisher-train members without materializing their contents."""

from argparse import ArgumentParser
import bz2
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import stat
import tarfile
from tempfile import NamedTemporaryFile


STUDY = "kam-wikisql-publisher-train-member-seal-v1"
ARCHIVE_BYTES = 26_164_664
ARCHIVE_SHA = "755c728ab188e364575705c8641f3fafd86fb089cb8b08e8c03f01832aae0881"
REVISION = "cffb423077756d04c1bac5bcd45167c86903fbcb"
E641_LOCK_SHA = "68442675b0f29df372fa1bd2534a59104f93764f161b645d6cb5d3a359ba2343"
E641_CODE_SHA = "ca4d4a5be36758951e33ec41d54315ac4c3a4c80c06755b3ee466795646ffb62"
E641_STAGE_SHA = "8c8f41deedac6b15c569816c9e96b31de66d73cb2347800f0fa29a0e464c9414"
E641_RECEIPT_SHA = "b90e5dc68243fc648db0735cc8ab077e4733c39f6614d8bf292adac6cf1449e3"
TRANSPORT = {"tar_headers": 10, "expanded_bytes": 184_821_760}
PROTOCOL_SHA = "99f01afcd8488ebb7719b464b76f512f2098bbcf9dbf4112387f5f3081316093"
SHA = re.compile(r"[a-f0-9]{64}\Z", flags=re.ASCII)
BLOCK = 512
CHUNK = 1024 * 1024
SUFFIXES = ("jsonl", "tables.jsonl", "db")
TRAIN = frozenset(f"data/train.{suffix}" for suffix in SUFFIXES)
DEV = frozenset(f"data/dev.{suffix}" for suffix in SUFFIXES)
OTHER = DEV | frozenset(f"data/test.{suffix}" for suffix in SUFFIXES)


class SealStop(Exception):
    """A bounded source admission failure with a safe cause code."""


def require(ok, cause):
    if not ok:
        raise SealStop(cause)


def canonical(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def canonical_file(path):
    require(path.is_absolute() and path.resolve(strict=True) == path and path.is_file(), "archive-or-authority-path")


def signed_bytes(path, pin, max_bytes):
    canonical_file(path)
    require(isinstance(pin, str) and SHA.fullmatch(pin), "authority-pin")
    with path.open("rb") as source:
        payload = source.read(max_bytes + 1)
    require(0 < len(payload) <= max_bytes and sha256(payload).hexdigest() == pin, "authority-checksum")
    return payload


def e641_authority(lock_path, receipt_path):
    lock = json.loads(signed_bytes(lock_path, E641_LOCK_SHA, 32_000))
    receipt = json.loads(signed_bytes(receipt_path, E641_RECEIPT_SHA, 128_000))
    require(lock["archive_bytes"] == ARCHIVE_BYTES and lock["archive_sha256"] == ARCHIVE_SHA
            and lock["publisher_revision"] == REVISION and set(lock["development_members"]) == DEV
            and set(lock["excluded_member_names"]) == TRAIN | (OTHER - DEV), "e641-archive-identity")
    require(receipt["archive_bytes"] == ARCHIVE_BYTES and receipt["archive_sha256"] == ARCHIVE_SHA
            and receipt["producer_revision"] == REVISION and receipt["source_lock_sha256"] == E641_LOCK_SHA
            and receipt["source_sha256"] == E641_CODE_SHA and receipt["stage_sha256"] == E641_STAGE_SHA
            and receipt["publisher_train_test_parsed"] is False and receipt["official_test_opened"] is False
            and all(receipt["transport"][key] == count for key, count in TRANSPORT.items()), "e641-transport-parity")
    return lock


def archive_snapshot(archive, lock):
    canonical_file(archive)
    fd = os.open(archive, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
                and stat.S_IMODE(info.st_mode) == 0o600, "archive-not-owner-mode-0600")
        require(info.st_size == lock["archive_bytes"] <= lock["compressed_max_bytes"], "archive-length")
        archive_bytes = stream.read(lock["archive_bytes"] + 1)
    require(len(archive_bytes) == lock["archive_bytes"], "archive-length")
    require(sha256(archive_bytes).hexdigest() == lock["archive_sha256"], "archive-checksum")
    return archive_bytes


def member_seals(archive, lock):
    """Adapt E641's bounded TAR traversal with hash-only sinks for train members."""
    snapshot = archive_snapshot(archive, lock)
    seen, seals = set(), {}
    expanded, headers = 0, 0
    with bz2.BZ2File(io.BytesIO(snapshot), "rb") as decoded:
        def take(count, *, eof_ok=False):
            nonlocal expanded
            blob = decoded.read(count)
            expanded += len(blob)
            require(expanded <= lock["expanded_max_bytes"], "expanded-archive-budget")
            require(eof_ok or len(blob) == count, "archive-truncated")
            return blob

        while True:
            header = take(BLOCK)
            if header == bytes(BLOCK):
                require(take(BLOCK) == bytes(BLOCK), "tar-double-end-marker")
                while trailer := take(CHUNK, eof_ok=True):
                    require(not any(trailer), "tar-nonzero-trailer")
                break
            headers += 1
            require(headers <= lock["member_header_max"], "tar-header-budget")
            try:
                item = tarfile.TarInfo.frombuf(header, "utf-8", "strict")
            except (tarfile.HeaderError, UnicodeError):
                raise SealStop("malformed-tar-header") from None
            name = item.name.removeprefix("./")
            if item.isdir():
                name = name.removesuffix("/")
            require(name == "data" or name in TRAIN or name in OTHER, "unapproved-tar-member")
            require(name not in seen, "duplicate-canonical-tar-member")
            seen.add(name)
            require(not item.linkname and type(item.mode) is int and 0 <= item.mode <= 0o777,
                    "unsafe-member-link-or-mode")
            if name == "data":
                require(item.isdir() and item.size == 0, "bad-data-directory")
                continue
            require(item.type in {tarfile.REGTYPE, tarfile.AREGTYPE} and
                    0 < item.size <= lock["member_max_bytes"], "bad-member-type-or-size")
            remaining = item.size
            if name in TRAIN:
                checksum = sha256()
                while remaining:
                    blob = take(min(CHUNK, remaining))
                    checksum.update(blob)
                    remaining -= len(blob)
                seals[name] = {"bytes": item.size, "sha256": checksum.hexdigest()}
            else:
                while remaining:
                    remaining -= len(take(min(CHUNK, remaining)))
            require(not any(take((-item.size) % BLOCK)), "tar-nonzero-padding")
    require(set(seals) == TRAIN and seen == TRAIN | OTHER | {"data"}, "incomplete-publisher-member-roster")
    return {"tar_headers": headers, "expanded_bytes": expanded,
            "train_members": seals, "nontrain_members_traversed": len(seen & OTHER)}


def check_output(path):
    owner = path.parent
    require(path.is_absolute() and owner.resolve(strict=True) == owner and owner.is_dir(), "output-path")
    info = owner.stat()
    require(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o700, "output-parent-not-owner-mode-0700")
    require(not path.exists() and not path.is_symlink(), "output-already-exists")


def write_receipt(path, record):
    check_output(path)
    payload = canonical(record)
    with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as target:
        temp = Path(target.name)
        try:
            os.fchmod(target.fileno(), 0o600)
            target.write(payload)
            target.flush()
            os.fsync(target.fileno())
            os.link(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    return sha256(payload).hexdigest()


def run(args):
    require(args.protocol_sha256 == PROTOCOL_SHA, "unregistered-protocol")
    signed_bytes(args.protocol, PROTOCOL_SHA, 100_000)
    lock = e641_authority(args.e641_lock, args.e641_receipt)
    check_output(args.output)
    transport = member_seals(args.archive, lock)
    require(all(transport[key] == count for key, count in TRANSPORT.items()), "e641-expanded-geometry-parity")
    seal = {"study": STUDY, "archive_bytes": ARCHIVE_BYTES, "archive_sha256": ARCHIVE_SHA,
            "publisher_revision": REVISION, "protocol_sha256": PROTOCOL_SHA, "e641_lock_sha256": E641_LOCK_SHA,
            "e641_receipt_sha256": E641_RECEIPT_SHA, "e641_transport_code_sha256": E641_CODE_SHA,
            "operator_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), **transport,
            "train_members_parsed": False, "nontrain_member_hashes_computed": False,
            "nontrain_members_parsed": False, "any_members_materialized": False}
    return write_receipt(args.output, seal)


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("protocol", "e641-lock", "e641-receipt", "archive", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    try:
        print(run(parser.parse_args()))
    except SealStop as exc:
        raise SystemExit(f"WikiSQL train-member sealing stopped ({exc})") from None
    except (OSError, ValueError, tarfile.TarError, EOFError, KeyError, ArithmeticError):
        raise SystemExit("WikiSQL train-member sealing stopped (bounded-decode-or-io)") from None


if __name__ == "__main__":
    main()
