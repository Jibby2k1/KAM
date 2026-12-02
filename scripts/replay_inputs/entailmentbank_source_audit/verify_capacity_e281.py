#!/usr/bin/env python3
"""Independently verify the headline E281 counts from the pinned v3 ZIP."""

from collections import Counter, defaultdict, deque
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import unicodedata
import zipfile


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def proof_keys(row):
    clauses = defaultdict(list)
    for statement in row["proof"].strip().split(";"):
        if statement.strip():
            left, right = statement.split(" -> ", 1)
            clauses[right.split(":", 1)[0].strip()].append(frozenset(left.strip().split(" & ")))
    leaves = set()
    visited = set()
    frontier = deque(["hypothesis"])
    while frontier:
        node = frontier.popleft()
        if node in visited:
            continue
        visited.add(node)
        if node in row["meta"]["triples"]:
            leaves.add(node)
        else:
            assert len(clauses[node]) == 1
            frontier.extend(clauses[node][0])
    return leaves, clauses


def collect(archive):
    data = []
    roles = ("train", "dev", "test")
    for role in roles:
        member = f"entailment_trees_emnlp2021_data_v3/dataset/task_2/{role}.jsonl"
        for line in archive.read(member).splitlines():
            row = json.loads(line)
            triples = row["meta"]["triples"]
            leaves, clauses = proof_keys(row)
            gold = frozenset(normalized(triples[key]) for key in leaves)
            context = {normalized(fact) for fact in triples.values()}
            distractors = {normalized(triples[key]) for key in row["meta"]["distractors"]} - gold
            candidate = (
                len(clauses) == 1 and clauses.get("hypothesis") == [leaves]
                and len(gold) == len(leaves) == 2 and len(distractors) >= 2
            )
            identity = [
                ("publisher_id", row["id"]),
                ("question", normalized(row["question"])),
                ("hypothesis", normalized(row["hypothesis"])),
                ("whole_gold", gold),
            ]
            data.append((role, candidate, identity, gold, context))
    return data


def walk_families(data, level):
    inverted = defaultdict(list)
    memberships = {}
    for row_number, (_, _, identity, gold, context) in enumerate(data):
        keys = list(identity)
        if level == 2:
            keys.extend(("leaf", leaf) for leaf in gold)
        if level == 3:
            keys.extend(("fact", fact) for fact in context)
        memberships[row_number] = keys
        for key in keys:
            inverted[key].append(row_number)

    covered_rows = set()
    expanded_keys = set()
    families = []
    for row_number in range(len(data)):
        if row_number in covered_rows:
            continue
        fringe = deque([row_number])
        family = []
        covered_rows.add(row_number)
        while fringe:
            current = fringe.popleft()
            family.append(current)
            for key in memberships[current]:
                if key in expanded_keys:
                    continue
                expanded_keys.add(key)
                for neighbor in inverted[key]:
                    if neighbor not in covered_rows:
                        fringe.append(neighbor)
                        covered_rows.add(neighbor)
        families.append(family)

    eligible_test_only = 0
    role_mixing = Counter()
    for family in families:
        roles = {data[i][0] for i in family}
        if len(roles) > 1:
            role_mixing.update(data[i][0] for i in family)
        if roles == {"test"} and any(data[i][1] for i in family):
            eligible_test_only += 1
    return len(families), max(map(len, families)), eligible_test_only, role_mixing


def verify(archive_path, aggregate_path):
    assert archive_path.stat().st_uid == os.getuid()
    assert stat.S_IMODE(archive_path.stat().st_mode) == 0o600
    assert hashlib.sha256(archive_path.read_bytes()).hexdigest() == (
        "fe05a02f181bb3d27fa2f8bafda824f7a988af9df59f848d694458925be7c497"
    )
    with zipfile.ZipFile(archive_path) as archive:
        rows = collect(archive)
    roles = ("train", "dev", "test")
    assert Counter(row[0] for row in rows) == dict(zip(roles, (1313, 187, 340)))
    aggregate = json.loads(aggregate_path.read_text())
    candidates = Counter(row[0] for row in rows if row[1])
    assert candidates == dict(zip(roles, (269, 41, 77)))
    names = (
        "p1_identity_and_complete_gold", "p2_add_any_gold_leaf", "p3_add_any_presented_context"
    )
    for level, name in enumerate(names, 1):
        found_count, found_size, found_held, found_mixing = walk_families(rows, level)
        want = aggregate["task2_exact_overlap"]["partitions"][name]
        assert (found_count, found_size, found_held) == (
            want["components"], want["largest_component_rows"], want["eligible_test_exclusive_components"]
        )
        assert all(found_mixing[role] == want["rows_in_cross_role_components"][role] for role in roles)
        print(f"{name} components={found_count} largest={found_size} eligible_test_only={found_held}")
    assert aggregate["task2_independent_held_capacity"]["decision"] == "stop_insufficient_source_components"


if __name__ == "__main__":
    try:
        verify(Path(sys.argv[1]), Path(sys.argv[2]))
    except (AssertionError, OSError, ValueError, KeyError, TypeError, IndexError):
        sys.exit("Independent verification stopped")
