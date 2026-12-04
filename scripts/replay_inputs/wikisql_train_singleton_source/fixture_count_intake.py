"""Exercise the actual public input contracts without any owner archive."""

from pathlib import Path
from types import SimpleNamespace

from run_train_singleton_source import PROTOCOL, authenticate


def main():
    stage = Path(__file__).resolve().parent
    earlier = stage.parent / "wikisql_structured_source"
    args = SimpleNamespace(protocol=stage / "COUNT_PROTOCOL.md", protocol_sha256=PROTOCOL,
                           member_seal=stage / "member-seal.safe.json",
                           e641_lock=earlier / "SOURCE_LOCK.json",
                           e641_receipt=earlier / "receipts/development-source.safe.json")
    lock, admitted = authenticate(args)
    expected = {"data/train.jsonl", "data/train.tables.jsonl", "data/train.db",
                "data/dev.jsonl", "data/dev.tables.jsonl"}
    excluded = {"data/test.jsonl", "data/test.tables.jsonl", "data/test.db", "data/dev.db"}
    if set(admitted) != expected or set(lock["development_members"]) != expected or \
            set(lock["excluded_member_names"]) != excluded:
        raise AssertionError("public member commitments gave the wrong parser allowlist")
    print("The authenticated public commitments admit exactly five members and exclude all test members.")


if __name__ == "__main__":
    main()
