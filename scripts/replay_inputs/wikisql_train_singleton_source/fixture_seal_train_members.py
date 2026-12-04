"""Invent TAR members and validate the checksum-only operator without publisher data."""

import bz2
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import stat
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import seal_train_members as seal


MEMBERS = {name: b"\xff\x00 invented non-JSON and non-SQLite: " + name.encode()
           for name in sorted(seal.TRAIN | seal.OTHER)}


def tar_payload(members, *, without=(), addition=None):
    raw = BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        parent = tarfile.TarInfo("data")
        parent.type = tarfile.DIRTYPE
        archive.addfile(parent)
        for name, body in members.items():
            if name not in without:
                header = tarfile.TarInfo(name)
                header.size = len(body)
                archive.addfile(header, BytesIO(body))
        if addition is not None:
            header, body = addition
            archive.addfile(header, BytesIO(body))
    return raw.getvalue()


def write_archive(path, raw):
    compressed = bz2.compress(raw)
    path.write_bytes(compressed)
    path.chmod(0o600)
    return {"archive_bytes": len(compressed), "archive_sha256": sha256(compressed).hexdigest(),
            "compressed_max_bytes": 1_000_000, "expanded_max_bytes": 1_000_000,
            "member_header_max": 32, "member_max_bytes": 100_000}


def rejects(action, reason):
    try:
        action()
    except seal.SealStop as exc:
        assert str(exc) == reason, str(exc)
    else:
        raise AssertionError(f"admitted malformed fixture: {reason}")


def regular(name, body=b"abc", mode=0o644):
    header = tarfile.TarInfo(name)
    header.size, header.mode = len(body), mode
    return header, body


def header_checks(path, original, lock):
    malformed = (
        (tar_payload(MEMBERS, addition=regular("./data/train.jsonl")), "duplicate-canonical-tar-member"),
        (tar_payload(MEMBERS, addition=regular("data/../train.db")), "unapproved-tar-member"),
        (tar_payload(MEMBERS, addition=regular("/data/train.db")), "unapproved-tar-member"),
        (tar_payload(MEMBERS, without={"data/dev.db"}), "incomplete-publisher-member-roster"),
        (tar_payload(MEMBERS, without={"data/train.db"}), "incomplete-publisher-member-roster"),
        (tar_payload(MEMBERS, without={"data/train.db"}, addition=regular("data/train.db", mode=0o4644)),
         "unsafe-member-link-or-mode"),
        (tar_payload(MEMBERS, without={"data/train.db"}, addition=regular("data/train.db", b"")),
         "bad-member-type-or-size"),
    )
    for payload, failure in malformed:
        fixture_lock = write_archive(path, payload)
        rejects(lambda: seal.member_seals(path, fixture_lock), failure)

    for kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
        header = tarfile.TarInfo("data/test.db")
        header.type, header.linkname = kind, "data/train.db"
        fixture_lock = write_archive(path, tar_payload(MEMBERS, without={header.name}, addition=(header, b"")))
        rejects(lambda: seal.member_seals(path, fixture_lock), "unsafe-member-link-or-mode")
    extension = tarfile.TarInfo("data/test.db")
    extension.type = tarfile.XHDTYPE
    extension.size = 3
    fixture_lock = write_archive(path, tar_payload(MEMBERS, without={extension.name}, addition=(extension, b"abc")))
    rejects(lambda: seal.member_seals(path, fixture_lock), "bad-member-type-or-size")

    first = next(iter(MEMBERS.values()))
    pad = 2 * seal.BLOCK + len(first)
    fixture_lock = write_archive(path, original[:pad] + b"!" + original[pad+1:])
    rejects(lambda: seal.member_seals(path, fixture_lock), "tar-nonzero-padding")
    double_marker = (1 + 2 * len(MEMBERS) + 1) * seal.BLOCK
    assert original[double_marker:double_marker+seal.BLOCK] == bytes(seal.BLOCK)
    fixture_lock = write_archive(path, original[:double_marker] + b"!" + original[double_marker+1:])
    rejects(lambda: seal.member_seals(path, fixture_lock), "tar-double-end-marker")
    fixture_lock = write_archive(path, original[:-1] + b"!")
    rejects(lambda: seal.member_seals(path, fixture_lock), "tar-nonzero-trailer")
    fixture_lock = write_archive(path, b"!" + original[1:])
    rejects(lambda: seal.member_seals(path, fixture_lock), "malformed-tar-header")
    write_archive(path, original)
    for bad, failure in (({"member_header_max": 2}, "tar-header-budget"),
                         ({"member_max_bytes": 1}, "bad-member-type-or-size"),
                         ({"expanded_max_bytes": 513}, "expanded-archive-budget")):
        rejects(lambda: seal.member_seals(path, lock | bad), failure)


def run_fixture():
    with TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        archive, destination = root / "invented.tar.bz2", root / "member-seal.safe.json"
        original = tar_payload(MEMBERS)
        lock = write_archive(archive, original)
        seals = seal.member_seals(archive, lock)
        assert seals == {"tar_headers": 10, "expanded_bytes": len(original), "nontrain_members_traversed": 6,
                         "train_members": {name: {"bytes": len(MEMBERS[name]), "sha256": sha256(MEMBERS[name]).hexdigest()}
                                           for name in seal.TRAIN}}
        assert set(root.iterdir()) == {archive}, "member bytes were written"
        # A valid parse of invalid member bytes would fail even outside train. Their bytes remain uninterpreted.
        changed = MEMBERS | {"data/dev.jsonl": b"\x00\xff more invalid skipped bytes"}
        mutated = write_archive(archive, tar_payload(changed))
        assert seal.member_seals(archive, mutated)["train_members"] == seals["train_members"]
        rejects(lambda: seal.member_seals(archive, mutated | {"archive_sha256": lock["archive_sha256"]}), "archive-checksum")
        archive.chmod(0o644)
        rejects(lambda: seal.member_seals(archive, mutated), "archive-not-owner-mode-0600")
        archive.chmod(0o600)
        symlink = root / "linked.tar.bz2"
        symlink.symlink_to(archive)
        rejects(lambda: seal.member_seals(symlink, mutated), "archive-or-authority-path")
        symlink.unlink()
        header_checks(archive, original, lock)

        protocol = root / "PROTOCOL.md"
        protocol.write_bytes(b"Invented exact scope for a generated TAR fixture.\n")
        pin = sha256(protocol.read_bytes()).hexdigest()
        args = SimpleNamespace(protocol_sha256=pin, protocol=protocol, e641_lock=None, e641_receipt=None,
                               archive=archive, output=destination)
        with patch.object(seal, "PROTOCOL_SHA", pin), patch.object(seal, "ARCHIVE_BYTES", lock["archive_bytes"]), \
                patch.object(seal, "ARCHIVE_SHA", lock["archive_sha256"]), \
                patch.object(seal, "TRANSPORT", {"tar_headers": 10, "expanded_bytes": len(original)}), \
                patch.object(seal, "e641_authority", return_value=lock):
            args.protocol_sha256 = "1" * 64
            rejects(lambda: seal.run(args), "unregistered-protocol")
            args.protocol_sha256 = pin
            assert not destination.exists()
            result_sha = seal.run(args)
            rejects(lambda: seal.run(args), "output-already-exists")
        assert stat.S_IMODE(destination.stat().st_mode) == 0o600
        receipt = json.loads(destination.read_bytes())
        assert result_sha == sha256(destination.read_bytes()).hexdigest()
        assert receipt["train_members"] == seals["train_members"]
        assert all(receipt[key] is False for key in ("train_members_parsed", "nontrain_member_hashes_computed",
                                                     "nontrain_members_parsed", "any_members_materialized"))
        assert b"invented non-JSON" not in destination.read_bytes()
        assert set(root.iterdir()) == {archive, destination, protocol}, "unexpected artifact was written"


if __name__ == "__main__":
    run_fixture()
    print("Generated WikiSQL checksum-only seal and malformed archive fixtures passed.")
