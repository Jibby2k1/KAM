#!/usr/bin/env python3
"""Count independent native linked foils for a possible 2Wiki reader study."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re

import pyarrow.parquet as pq

from audit_kam_hotpot_replication_capacity import ROLES, capacity, eligible
from audit_kam_natural_data import digest, stable, words
from kam_math_kl_protocol import write_json
from prepare_kam_long_hotpot_transfer import candidate, documents
from prepare_kam_natural_router import title_key

PROTOCOL = "kam-native-twowiki-link-capacity-v1"
EXPECTED_SOURCE = "408e2dbb28edc6c8b9ca3ba0c94d4fc7bf17ffb923766593a3a7f546ab4cba59"
ID = re.compile(rb"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])")
ARCHIVED_STUDIES = (
    "coverage_gate_v1", "dataset_breadth_v1", "link_feature_ablation_v1",
    "link_noise_training_v1", "link_noise_v1", "matched_pools_v1",
    "native_twowiki_v1", "native_twowiki_refit_v1",
)
TYPES = {"compositional", "inference"}


def question_key(question):
    return "question:" + stable(" ".join(words(question)))


def reserved_ids(root, valid):
    sources = {}
    for name in ARCHIVED_STUDIES:
        directory = root / name
        files = sorted(path for path in directory.iterdir()
                       if path.suffix in (".json", ".gz") and (name.startswith("native_twowiki")
                          or path.name.startswith("twowiki-")))
        assert files, directory
        matched = set()
        for path in files:
            with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as source:
                for line in source:
                    matched.update(ident for raw in ID.findall(line) if (ident := raw.decode()) in valid)
        sources[name] = {"ids": sorted(matched), "file_sha256": {path.name: digest(path) for path in files}}
    return sources


def hotpot_titles(source, earlier, staged):
    staged_plan = json.loads(staged.read_text())
    assert staged_plan["source_sha256"] == digest(source)
    assert staged_plan["prior_questions_sha256"] == digest(earlier)
    staged_rows = {row["id"]: row for row in staged_plan["questions"]}
    assert len(staged_rows) == 256
    all_ids = set(pq.read_table(source, columns=["id"])["id"].to_pylist())
    _, used = eligible(source, all_ids, staged_rows)
    previous = {title_key(row[role]["title"]) for row in json.loads(earlier.read_text())["cases"] for role in ROLES}
    assert previous.isdisjoint(used)
    return previous | used


def audit(source, archive_root, *, hotpot=None, reservations=None, save=None):
    checksum = digest(source)
    assert checksum == EXPECTED_SOURCE
    data = pq.read_table(source).to_pylist()
    ids = {row["id"] for row in data}
    assert len(ids) == len(data) == 12_576
    if reservations is None:
        receipt = {"protocol": PROTOCOL, "source_sha256": checksum,
                   "history": reserved_ids(archive_root, ids),
                   "hotpot_title_hashes": sorted(stable(title) for title in hotpot_titles(*hotpot)) if hotpot else []}
    else:
        receipt = json.loads(gzip.decompress(reservations.read_bytes()))
        assert not hotpot and receipt["protocol"] == PROTOCOL and receipt["source_sha256"] == checksum
    assert set(receipt["history"]) == set(ARCHIVED_STUDIES)
    if save is not None:
        encoded = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        save.write_bytes(gzip.compress(encoded, mtime=0))
    previous_ids = {value for group in receipt["history"].values() for value in group["ids"]}
    previous = {name: len(group["ids"]) for name, group in receipt["history"].items()}
    assert previous_ids <= ids
    previous_titles = {title_key(title) for row in data if row["id"] in previous_ids
                       for title in row["supporting_facts"]["title"]}
    previous_questions = {question_key(row["question"]) for row in data if row["id"] in previous_ids}
    count_by_type = Counter()
    verified = Counter()
    records = {}
    for row in data:
        kind = row["type"]
        if kind not in TYPES:
            continue
        count_by_type[kind] += 1
        support = row["supporting_facts"]
        context = row["context"]
        native = row | {"_id": row["id"], "type": "bridge", "level": "hard",
                        "supporting_facts": list(zip(support["title"], support["sent_id"], strict=True)),
                        "context": list(zip(context["title"], context["sentences"], strict=True))}
        adapted = candidate(native, documents(native), "dev")
        if adapted is None:
            continue
        titles = tuple(title_key(adapted[role]["title"]) for role in ROLES)
        if len(set(titles)) != len(ROLES):
            continue
        linked = bool(adapted["anchored_foil"])
        verified[f"{kind}/{linked}"] += 1
        question = question_key(row["question"])
        if row["id"] in previous_ids or question in previous_questions or set(titles) & previous_titles:
            continue
        records[row["id"]] = {"linked": linked, "titles": (*titles, question)}
    result = {"protocol": PROTOCOL, "source_sha256": checksum, "source_rows": len(ids),
            "archived_model_cases_matched": previous, "reservation_count": len(previous_ids),
            "reserved_support_titles": len(previous_titles), "reserved_question_wordings": len(previous_questions),
            "reserved_ids_sha256": stable("\n".join(sorted(previous_ids)) + "\n"),
            "reserved_titles_sha256": stable("\n".join(sorted(previous_titles)) + "\n"),
            "source_type_counts": count_by_type, "eligible_before_reservations": verified,
            "strict_balanced": capacity(records, balance=True, title_count=4),
            "strict_available_mix": capacity(records, balance=False, title_count=4)}
    titles = set(receipt["hotpot_title_hashes"])
    if titles:
        disjoint = {key: row for key, row in records.items() if not {stable(t) for t in row["titles"][:3]} & titles}
        result["hotpot_titles_reserved"] = len(titles)
        result["hotpot_reserved_title_hashes_sha256"] = stable("\n".join(sorted(titles)) + "\n")
        result["strict_balanced_also_excluding_hotpot_titles"] = capacity(disjoint, balance=True, title_count=4)
        result["strict_available_mix_also_excluding_hotpot_titles"] = capacity(disjoint, balance=False, title_count=4)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "archive_root", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--hotpot", type=Path, nargs=3, metavar=("SOURCE", "EARLIER", "STAGED"))
    parser.add_argument("--reservations", type=Path)
    parser.add_argument("--save-reservations", type=Path)
    args = parser.parse_args()
    write_json(args.output, audit(args.source, args.archive_root, hotpot=args.hotpot,
                                  reservations=args.reservations, save=args.save_reservations))
