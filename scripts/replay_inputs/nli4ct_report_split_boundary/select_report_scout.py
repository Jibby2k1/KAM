#!/usr/bin/env python3
"""Seal the sample before obtaining report membership attestations or reading report bytes."""

from collections import defaultdict
from itertools import pairwise, product
import json

from census import BASE, LABELS, components, contiguous, digest, load_train, require, unique_fields


def main():
    protocol = (BASE / "report-scout-protocol.json").read_bytes()
    lock = json.loads((BASE / "report-scout-lock.json").read_bytes())
    require(digest(protocol) == lock["protocol_sha256"], "report-scout protocol SHA mismatch")
    raw = (BASE / "train.private.json").read_bytes()
    require(digest(raw) == json.loads(protocol)["source_annotation_sha256"], "train SHA mismatch")
    rows, _ = load_train(raw, json.loads((BASE / "census-protocol.json").read_bytes()))
    original = list(json.loads(raw, object_pairs_hook=unique_fields).items())
    families = components(rows, with_statement=True)
    full_evidence = defaultdict(set)
    candidates = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        for trial, indices in zip(row.reports, row.gold, strict=True):
            full_evidence[trial, row.section].update(indices)
        if row.type_ == "Single" and contiguous(row.gold[0]) and len(row.gold[0]) <= 8:
            candidates[row.reports[0], row.section, row.gold[0]][row.label].append(i)
    pool = []
    for (trial, section, gold), polarities in candidates.items():
        items = sorted(full_evidence[trial, section])
        two_gaps = sum(max(0, b - a - 3) // len(gold) for a, b in pairwise(items)) >= 2
        for pos, neg in product(*(polarities[label] for label in LABELS)):
            pos_id, pos_row = original[pos]
            neg_id, neg_row = original[neg]
            if pos_row["Statement"] == neg_row["Statement"]:
                continue
            require(families[pos] == families[neg], "inconsistent report family")
            pair_ids = sorted((pos_id, neg_id))
            order = digest(("KAM/NLI4CT/source-scout/v1/" + "/".join(pair_ids)).encode())
            pool.append((order, two_gaps, families[pos], trial, section, pair_ids, gold))
    pool.sort()
    chosen = []
    used = set()
    for item in [item for item in pool if item[1]][:4] + [item for item in pool if not item[1]]:
        if item[2] not in used and len(chosen) < 8:
            used.add(item[2])
            chosen.append({
                "two_gap_locations": item[1], "report_id": item[3], "section": item[4],
                "train_pair_ids": item[5], "gold_indices": item[6],
            })
    require(len(chosen) == 8, "insufficient report candidates for frozen sample")
    with (BASE / "report-scout-sample.private.json").open("x") as f:
        f.write(json.dumps(chosen, sort_keys=True, indent=2) + "\n")
    safe = {
        "protocol_sha256": digest(protocol),
        "sample_commitment_sha256": digest((BASE / "report-scout-sample.private.json").read_bytes()),
        "train_annotated_pairs_eligible": len(pool),
        "family_count": len({item[2] for item in pool}),
        "chosen_families": len(chosen),
        "chosen_with_two_gap_locations": sum(item["two_gap_locations"] for item in chosen),
        "chosen_unique_report_sections": len({(item["report_id"], item["section"]) for item in chosen}),
        "protected_split_membership_certificate": None,
        "report_payload_requests": 0,
        "report_source_result": "blocked on documented train-only report ownership",
    }
    with (BASE / "report-scout-aggregate.json").open("x") as f:
        f.write(json.dumps(safe, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
