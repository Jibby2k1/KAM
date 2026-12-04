#!/usr/bin/env python3
"""Authenticated owner wrapper for the E641 fixed-winner development census."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys
from types import ModuleType

from literal_pairs import audit_archive, require


PROTOCOL_PIN = "a3d2e083ab9dd52dcf941e7173973361f87b766712aa489cc4af3c3f03a2ac26"
E641_STAGE_PIN = "8c8f41deedac6b15c569816c9e96b31de66d73cb2347800f0fa29a0e464c9414"
E641_CODE_PIN = "ca4d4a5be36758951e33ec41d54315ac4c3a4c80c06755b3ee466795646ffb62"
E641_LOCK_PIN = "68442675b0f29df372fa1bd2534a59104f93764f161b645d6cb5d3a359ba2343"
E641_RECEIPT_PIN = "b90e5dc68243fc648db0735cc8ab077e4733c39f6614d8bf292adac6cf1449e3"


def checked_file(path, pin, maximum=200_000):
    require(path.is_absolute() and path.is_file() and path.resolve(strict=True) == path, "noncanonical-authority-file")
    size = path.stat().st_size
    require(0 < size <= maximum, "authority-file-size")
    raw = path.read_bytes()
    require(len(raw) == size and sha256(raw).hexdigest() == pin, "authority-digest")
    return raw


def authenticate(args):
    require(args.protocol_sha256 == PROTOCOL_PIN, "unregistered-protocol-pin")
    checked_file(args.protocol, args.protocol_sha256)
    stage = args.e641_stage
    require(stage.is_absolute() and stage.is_dir() and stage.resolve(strict=True) == stage, "noncanonical-e641-stage")
    source = stage / "qualify_e641.py"
    code = checked_file(source, E641_CODE_PIN)
    e641 = ModuleType("_literal_pairs_e641")
    e641.__file__ = str(source)
    sys.modules[e641.__name__] = e641
    exec(compile(code, str(source), "exec"), e641.__dict__)
    e641.verify_stage(E641_STAGE_PIN)
    lock = e641.parse_json(checked_file(stage / "SOURCE_LOCK.json", E641_LOCK_PIN))
    prior = e641.parse_json(checked_file(args.e641_receipt, E641_RECEIPT_PIN))
    expected = {"study": lock["study"], "scope": lock["scope"], "source_lock_sha256": E641_LOCK_PIN,
                "archive_sha256": lock["archive_sha256"], "archive_bytes": lock["archive_bytes"],
                "producer_revision": lock["publisher_revision"], "source_sha256": E641_CODE_PIN,
                "stage_sha256": E641_STAGE_PIN,
                "protocol_sha256": sha256((stage / "PROTOCOL.md").read_bytes()).hexdigest(),
                "model_executed": False, "prior_history_joined": False,
                "publisher_train_test_parsed": False, "official_test_opened": False,
                "held_evaluation_authorized": False, "status": "source-capacity-miss"}
    require(all(prior[key] == value for key, value in expected.items()), "e641-receipt-authority")
    require(tuple(lock["development_members"]) == ("data/dev.jsonl", "data/dev.tables.jsonl", "data/dev.db"),
            "closed-publisher-development-role")
    return e641, lock, prior


def run(args):
    e641, lock, prior = authenticate(args)
    require(args.output.is_absolute() and args.output.parent.resolve(strict=True) == args.output.parent
            and args.output.parent.stat().st_mode & 0o077 == 0 and not args.output.exists(), "fresh-private-output")
    require(args.archive.is_absolute() and args.archive.is_file() and args.archive.resolve(strict=True) == args.archive
            and args.archive.stat().st_mode & 0o077 == 0, "owner-only-canonical-archive")
    result = audit_archive(e641, args.archive, lock, prior)
    result.update(protocol_sha256=args.protocol_sha256, e641_stage_sha256=E641_STAGE_PIN,
                  e641_code_sha256=E641_CODE_PIN, e641_lock_sha256=E641_LOCK_PIN,
                  e641_receipt_sha256=E641_RECEIPT_PIN, publisher_archive_sha256=lock["archive_sha256"],
                  publisher_revision=lock["publisher_revision"],
                  runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  census_sha256=sha256(Path(__file__).with_name("literal_pairs.py").read_bytes()).hexdigest())
    e641.write_exclusive(args.output, result)
    return sha256(args.output.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "e641-stage", "e641-receipt", "archive", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    try:
        print(run(parser.parse_args()))
    except Exception as failure:
        message = str(failure)
        if message.startswith("wikisql-literal-pair-") and message.removeprefix("wikisql-literal-pair-").replace("-", "").isalnum():
            raise SystemExit(message) from None
        raise SystemExit("wikisql-literal-pair-owner-authentication-or-replay-stop") from None


if __name__ == "__main__":
    main()
