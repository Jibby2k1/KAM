#!/usr/bin/env python3
"""Count matched statements whose answer changes across source evidence."""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path

from census import BASE, LABELS, components, digest, load_train, require, unique_fields


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = (BASE / "context-switch-protocol.json").read_bytes()
    lock = json.loads((BASE / "context-switch-lock.json").read_bytes())
    require(digest(protocol) == lock["protocol_sha256"], "source-switch protocol SHA mismatch")
    data = args.train.read_bytes()
    rows, _ = load_train(data, json.loads((BASE / "census-protocol.json").read_bytes()))
    raw_statements = [entry["Statement"] for entry in json.loads(data, object_pairs_hook=unique_fields).values()]
    family = components(rows, with_statement=True)
    groups = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        groups[row.normalized_statement][row.label].append(i)
    criteria = (
        "opposite_label_pairs",
        "identical_statement_text",
        "same_ordered_report_scope",
        "same_report_set",
        "same_section",
        "same_report_section_and_index_sets",
        "separate_report_scopes",
        "exact_statement_distinct_gold_context",
        "exact_statement_same_section_separate_report_scopes",
    )
    counts = {name: {"annotation_pairs": 0, "components": set()} for name in criteria}
    for by_label in groups.values():
        for i, j in product(*(by_label[label] for label in LABELS)):
            a, b = rows[i], rows[j]
            same_scope = set(a.reports) == set(b.reports)
            separate_scopes = set(a.reports).isdisjoint(b.reports)
            same_section = a.section == b.section
            gold_a = set(zip(a.reports, a.gold, strict=True))
            gold_b = set(zip(b.reports, b.gold, strict=True))
            same_gold = same_section and gold_a == gold_b
            raw_exact = raw_statements[i] == raw_statements[j]
            require(family[i] == family[j], "duplicate statement split across families")
            conditions = (
                True, raw_exact, a.reports == b.reports, same_scope, same_section,
                same_gold, separate_scopes,
                raw_exact and not same_gold,
                raw_exact and same_section and separate_scopes,
            )
            for name, present in zip(criteria, conditions, strict=True):
                if present:
                    counts[name]["annotation_pairs"] += 1
                    counts[name]["components"].add(family[i])
    for item in counts.values():
        item["components"] = len(item["components"])
    output = {
        "scope": "Train annotations only. Context means annotated source locator and evidence-index coordinates.",
        "protocol_sha256": digest(protocol),
        "train_member_sha256": digest(data),
        "result": counts,
    }
    with args.output.open("x") as f:
        f.write(json.dumps(output, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
