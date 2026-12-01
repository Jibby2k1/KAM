#!/usr/bin/env python3
"""Release only label and evidence-index geometry from pinned NLI4CT training annotations."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import pairwise
import json
from pathlib import Path
import unicodedata
from typing import NamedTuple


BASE = Path(__file__).resolve().parent
LABELS = ("Entailment", "Contradiction")
SECTIONS = {"Eligibility", "Eligibility criteria", "Intervention", "Results", "Adverse Events", "Adverse events"}


class Row(NamedTuple):
    type_: str
    label: str
    section: str
    reports: tuple[str, ...]
    gold: tuple[tuple[int, ...], ...]
    normalized_statement: str


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unique_fields(items):
    output = dict(items)
    require(len(items) == len(output), "duplicate JSON key")
    return output


def load_train(raw, plan):
    require(digest(raw) == plan["input_sha256"], "train member SHA mismatch")
    values = json.loads(raw, object_pairs_hook=unique_fields)
    require(isinstance(values, dict) and len(values) == plan["expected"]["rows"], "unexpected train row count")
    repairs = {side: Counter() for side in ("Primary", "Secondary")}
    rows = []
    for record in values.values():
        type_, label, section = (record[key] for key in ("Type", "Label", "Section_id"))
        require(type_ in ("Single", "Comparison") and label in LABELS and section in SECTIONS,
                "invalid training row strata")
        statement = record["Statement"]
        require(isinstance(statement, str) and statement.strip(), "invalid statement")
        statement = " ".join(unicodedata.normalize("NFKC", statement).casefold().split())
        reports, gold = [], []
        for side in (("Primary",) if type_ == "Single" else ("Primary", "Secondary")):
            report = record[side + "_id"]
            require(isinstance(report, str) and report, "invalid report identifier schema")
            indices = record[side + "_evidence_index"]
            require(isinstance(indices, list) and all(type(index) is int and index >= 0 for index in indices),
                    "invalid evidence index schema")
            repairs[side].update(
                lists=1,
                empty=int(not indices),
                not_sorted=int(indices != sorted(indices)),
                duplicate_offsets=int(len(indices) != len(set(indices))),
            )
            reports.append(report)
            gold.append(tuple(sorted(set(indices))))
        rows.append(Row(type_, label, section, tuple(reports), tuple(gold), statement))
    return rows, repairs


def components(rows, with_statement):
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    key_to_row = {}
    for i, row in enumerate(rows):
        keys = [("report", report) for report in row.reports]
        if with_statement:
            keys.append(("statement", row.normalized_statement))
        for key in keys:
            other = key_to_row.setdefault(key, i)
            parent[root(other)] = root(i)
    return [root(i) for i in range(len(rows))]


def contiguous(indices):
    return bool(indices) and len(indices) == indices[-1] - indices[0] + 1


def by_label(rows, ixs):
    counts = Counter(rows[i].label for i in ixs)
    return {label: counts[label] for label in LABELS}


def row_summary(rows, ixs, family):
    family_labels = defaultdict(set)
    for i in ixs:
        family_labels[family[i]].add(rows[i].label)
    return {
        "rows": len(ixs),
        "rows_by_label": by_label(rows, ixs),
        "components": len(family_labels),
        "components_with_both_labels": sum(len(labels) == 2 for labels in family_labels.values()),
        "components_by_available_label": {
            label: sum(label in labels for labels in family_labels.values()) for label in LABELS
        },
    }


def graph_summary(rows, family):
    counts = Counter(family)
    return row_summary(rows, range(len(rows)), family) | {
        "largest_component_rows": max(counts.values()),
        "singleton_components": sum(count == 1 for count in counts.values()),
    }


def analyze(rows, repairs):
    report_groups = components(rows, with_statement=False)
    families = components(rows, with_statement=True)
    groups = defaultdict(set)
    claim_labels = defaultdict(set)
    for row in rows:
        claim_labels[row.normalized_statement].add(row.label)
        for report, indices in zip(row.reports, row.gold, strict=True):
            groups[report, row.section].update(indices)
    single = [i for i, row in enumerate(rows) if row.type_ == "Single"]
    comparison = [i for i, row in enumerate(rows) if row.type_ == "Comparison"]
    contiguous_single = [i for i in single if contiguous(rows[i].gold[0])]
    contiguous_comparison = [i for i in comparison if all(map(contiguous, rows[i].gold))]
    short_single = [i for i in contiguous_single if len(rows[i].gold[0]) <= 8]
    groups_by_width = defaultdict(lambda: defaultdict(list))
    for i in short_single:
        row = rows[i]
        groups_by_width[row.reports[0], row.section, len(row.gold[0])][row.label].append(i)
    contrast_ixs = defaultdict(set)
    contrast_pairs = Counter()
    contrast_keys = defaultdict(set)
    for key, part in groups_by_width.items():
        for pos in part[LABELS[0]]:
            for neg in part[LABELS[1]]:
                a, b = rows[pos].gold[0], rows[neg].gold[0]
                kinds = ["same_width"]
                overlap = not (a[-1] < b[0] or b[-1] < a[0])
                kinds.append("overlapping" if overlap else "disjoint")
                if a == b:
                    kinds.append("identical_indices")
                for kind in kinds:
                    contrast_ixs[kind].update((pos, neg))
                    contrast_pairs[kind] += 1
                    contrast_keys[kind].add(key[:2])

    gaps = {
        key: [right - left - 3 for left, right in pairwise(sorted(indices)) if right - left > 3]
        for key, indices in groups.items()
    }
    two_gap_windows = []
    for i in short_single:
        row = rows[i]
        width = len(row.gold[0])
        positions = gaps[row.reports[0], row.section]
        if sum(free // width for free in positions) >= 2:
            two_gap_windows.append(i)
    combined = set(two_gap_windows) & contrast_ixs["same_width"]
    short_widths = Counter(len(rows[i].gold[0]) for i in short_single)
    return {
        "rows": len(rows),
        "unique_trial_ids": len({report for row in rows for report in row.reports}),
        "unique_trial_sections": len(groups),
        "exact_normalized_statement_count": len(claim_labels),
        "exact_normalized_statements_with_both_labels": sum(len(labels) == 2 for labels in claim_labels.values()),
        "index_repair_diagnostics": repairs,
        "graphs": {
            "shared_report": graph_summary(rows, report_groups),
            "shared_report_or_exact_normalized_statement": graph_summary(rows, families),
        },
        "all_single": row_summary(rows, single, families),
        "all_comparison": row_summary(rows, comparison, families),
        "contiguous_single": row_summary(rows, contiguous_single, families),
        "contiguous_on_every_referenced_report_comparison": row_summary(rows, contiguous_comparison, families),
        "short_contiguous_single": row_summary(rows, short_single, families)
        | {"gold_width_1_to_8": {str(width): short_widths[width] for width in range(1, 9)}},
        "short_same_report_section_opposition": {
            kind: row_summary(rows, contrast_ixs[kind], families)
            | {"annotation_pairs": contrast_pairs[kind], "report_sections": len(contrast_keys[kind])}
            for kind in ("same_width", "overlapping", "identical_indices", "disjoint")
        },
        "short_with_two_equal_line_index_gap_windows": row_summary(rows, two_gap_windows, families),
        "short_with_opposition_and_two_equal_line_index_gap_windows": row_summary(rows, sorted(combined), families),
        "source_verified_text_width_matches": None,
        "semantic_donors_verified": 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = (BASE / "census-protocol.json").read_bytes()
    lock = json.loads((BASE / "census-lock.json").read_bytes())
    require(digest(protocol) == lock["protocol_sha256"], "census protocol SHA mismatch")
    rows, repairs = load_train(args.train.read_bytes(), json.loads(protocol))
    result = {
        "scope": "Private, author-pinned training annotations only. Clinical trial report and development/test payloads untouched.",
        "claims": "Counts of annotation-line geometry. Evidence sufficiency and equal token widths require context; internal index gaps are prospective locations only.",
        "protocol_sha256": digest(protocol),
        "train_member_sha256": json.loads(protocol)["input_sha256"],
        "result": analyze(rows, repairs),
    }
    with args.output.open("x") as f:
        f.write(json.dumps(result, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
