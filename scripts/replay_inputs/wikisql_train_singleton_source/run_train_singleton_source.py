"""Count authorized WikiSQL train source components without opening new test members."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import closing
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sqlite3
import stat
from tempfile import TemporaryDirectory

import historical_test
import literal_pairs
import qualify_e641 as e641
import reserve_triad_pool
import seal_train_members as seal
import singleton_train_census
import source_graph


STUDY = "kam-wikisql-publisher-train-singleton-source-result-v1"
PROTOCOL = "186f7c6102eefb590de1df7945deea40283424482ba607e4ec8ff8d919a6c99c"
MEMBER_SEAL = "a18da5a212a53db471cdce04545cb073f5daa11d56c0e76b52f3d566c921365d"
SEAL_OPERATOR = "716141abd729aa8e3cad299cb49b67d469aae67bb85898352318c77ef83dbe8c"
PUBLISHER = "wikisql"
DEV_NAME = "publisher-development"
EXPECTED_DEV_TABLES = 2716
EXPECTED_DEV_QUESTIONS = 8421
ADMITTED_DEV = frozenset(("data/dev.tables.jsonl", "data/dev.jsonl"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def authenticate(args):
    seal.require(args.protocol_sha256 == PROTOCOL, "unregistered-census-protocol")
    seal.signed_bytes(args.protocol, PROTOCOL, 100_000)
    lock = seal.e641_authority(args.e641_lock, args.e641_receipt)
    e641.verify_stage(seal.E641_STAGE_SHA)
    receipt = json.loads(seal.signed_bytes(args.e641_receipt, seal.E641_RECEIPT_SHA, 128_000))
    members = json.loads(seal.signed_bytes(args.member_seal, MEMBER_SEAL, 100_000))
    seal.require(members["study"] == seal.STUDY and members["operator_sha256"] == SEAL_OPERATOR
                 and members["protocol_sha256"] == seal.PROTOCOL_SHA
                 and members["archive_sha256"] == seal.ARCHIVE_SHA
                 and members["archive_bytes"] == seal.ARCHIVE_BYTES
                 and members["e641_lock_sha256"] == seal.E641_LOCK_SHA
                 and members["e641_receipt_sha256"] == seal.E641_RECEIPT_SHA
                 and set(members["train_members"]) == seal.TRAIN
                 and all(members[key] is False for key in ("train_members_parsed", "nontrain_member_hashes_computed",
                                                          "nontrain_members_parsed", "any_members_materialized")),
                 "incorrect-raw-member-authority")
    selected = {**members["train_members"],
                **{name: receipt["transport"]["dev_member_seals"][name] for name in ADMITTED_DEV}}
    complete = set(lock["development_members"]) | set(lock["excluded_member_names"])
    require_members = seal.TRAIN | ADMITTED_DEV
    seal.require(set(selected) == require_members and all(
        type(row) is dict and set(row) == {"bytes", "sha256"} and type(row["bytes"]) is int
        and 0 < row["bytes"] <= lock["member_max_bytes"] and seal.SHA.fullmatch(row["sha256"])
        for row in selected.values()), "unexpected-member-allowlist")
    transport_lock = {**lock, "development_members": sorted(require_members),
                      "excluded_member_names": sorted(complete - require_members)}
    return transport_lock, selected


def owner_archive(args):
    seal.canonical_file(args.archive)
    info = args.archive.lstat()
    seal.require(stat.S_IMODE(info.st_mode) == 0o600 and info.st_uid == os.geteuid(), "archive-owner-custody")
    seal.check_output(args.output)


def project(e641_module, raw_tables, raw_queries, split):
    tables = {}
    for raw_table in raw_tables:
        table = e641_module.Table.parse(raw_table)
        seal.require(table.table_id not in tables, "duplicate-physical-source-table")
        tables[table.table_id] = table
    questions = defaultdict(list)
    for item in raw_queries:
        question, table_id = item.get("question"), item.get("table_id")
        seal.require(table_id in tables and type(question) is str and bool(e641_module.text_key(question)),
                     "broken-source-identity-question-join")
        questions[table_id].append(question)
    rows = [source_graph.identity_from_e641(e641_module, table, source_graph.Ref(PUBLISHER, split, table_id),
                                           questions[table_id])
            for table_id, table in tables.items()]
    return rows, frozenset(source_graph.Ref(PUBLISHER, split, table_id) for table_id in questions if questions[table_id])


def run(args):
    os.umask(0o077)
    lock, allowed = authenticate(args)
    owner_archive(args)
    test_rows, historic_components, historical_roles, history_pins = historical_test.load_historical_test(
        PUBLISHER, args.old_table_bundle, args.old_half_qualification,
        first_receipt=args.old_first_capacity, second_receipt=args.old_second_capacity, count_protocol=args.protocol)
    with TemporaryDirectory(prefix=".train-source-count-", dir=args.output.parent) as directory:
        area = Path(directory)
        archive = e641.verified_member_stream(args.archive, area, lock)
        seal.require(all(archive[k] == count for k, count in seal.TRANSPORT.items())
                     and archive["dev_member_seals"] == allowed and archive["excluded_members_traversed"] == 4
                     and archive["excluded_members_decoded_as_records"] == archive["excluded_members_written"] == 0,
                     "sealed-members-replay")
        train_tables = list(e641.json_lines(area / "train.tables.jsonl", lock["row_max_bytes"]))
        train_questions = list(e641.json_lines(area / "train.jsonl", lock["row_max_bytes"]))
        dev_tables = list(e641.json_lines(area / "dev.tables.jsonl", lock["row_max_bytes"]))
        dev_questions = list(e641.json_lines(area / "dev.jsonl", lock["row_max_bytes"]))
        seal.require(len(dev_tables) == EXPECTED_DEV_TABLES and len(dev_questions) == EXPECTED_DEV_QUESTIONS,
                     "historical-development-incomplete")
        current, candidates = project(e641, train_tables, train_questions, "train")
        development, _ = project(e641, dev_tables, dev_questions, "dev")
        dev_role = source_graph.Role(DEV_NAME, "complete", (seal.E641_RECEIPT_SHA,), EXPECTED_DEV_TABLES,
                                     tuple(row.ref for row in development), dict.fromkeys(source_graph.KINDS, "complete"))
        roles = [dev_role, *historical_roles]
        graph = source_graph.audit(current, [*development, *test_rows], historic_components, roles,
                                   required_roles=frozenset(role.name for role in roles), candidate_refs=candidates,
                                   lineage={"count-protocol-sha256": PROTOCOL, "member-seal-sha256": MEMBER_SEAL,
                                            "original-development-sha256": seal.E641_RECEIPT_SHA, **history_pins},
                                   development_role=DEV_NAME, test_roles=frozenset(role.name for role in historical_roles))
        database = (area / "train.db").as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(database, uri=True)) as connection:
            connection.execute("PRAGMA query_only=ON")
            connection.execute("PRAGMA trusted_schema=OFF")
            census = singleton_train_census.census(
                train_tables, train_questions, connection,
                {ref.table_id: root for ref, root in graph.component_by_current_ref.items()},
                reserved_components=graph.reserved_components)
    archive["admitted_member_seals"] = archive.pop("dev_member_seals")
    safe = {"study": STUDY, "protocol_sha256": PROTOCOL, "train_member_seal_sha256": MEMBER_SEAL,
            "source_role": "publisher_train", "transport": archive, "source_history": graph.safe,
            "census": census, "official_test_members_decoded": False, "earlier_scores_opened": False,
            "role_assigned": False, "model_executed": False, "source_or_identifiers_exported": False,
            "programs": {Path(module.__file__).name: digest(Path(module.__file__))
                         for module in (e641, seal, source_graph, singleton_train_census, reserve_triad_pool, historical_test,
                                        literal_pairs)},
            "worker_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}
    return seal.write_receipt(args.output, safe)


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("protocol", "member-seal", "e641-lock", "e641-receipt", "archive", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("old-table-bundle", "old-half-qualification", "old-first-capacity", "old-second-capacity"):
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    try:
        print(run(parser.parse_args()), flush=True)
    except seal.SealStop as failure:
        raise SystemExit(f"WikiSQL source count stopped ({failure})") from None
    except (OSError, ValueError, TypeError, KeyError, e641.SourceStop, sqlite3.Error):
        raise SystemExit("WikiSQL source count stopped (input-authority-or-replay)") from None


if __name__ == "__main__":
    main()
