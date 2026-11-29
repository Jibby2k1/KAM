#!/usr/bin/env python3
"""Freeze paired compact prompts differing only in the order of two visible bridges."""
import argparse
from collections import Counter
from pathlib import Path

from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_compact_retrieve_read import prepare, select
from prepare_kam_evidence_loss import read

PROTOCOL = "kam-native-compact-bridge-order-v1"
DIRECTORY = "compact-bridge-order"
POLICIES = ("chain", "swapped")
CHUNKS = ((0, 56), (56, 116))


def segmented_candidate_tokens(encode, passages):
    tokens = encode("Candidate passages:")
    separator = encode("\n\n")
    for passage in passages:
        tokens.extend(separator)
        tokens.extend(encode(passage))
    return tokens


def bridge_order(row, displayed, status, fit):
    selected = select(row, displayed, status, fit)["annotated"]
    earlier = row["support_ids"][:-1]
    terminal = row["support_ids"][-1]
    by_support = {}
    for index in selected:
        identity = row[status][index]["id"]
        if identity in row["support_ids"]:
            by_support.setdefault(identity, index)
    backgrounds = [i for i in selected if i not in by_support.values()]
    tail = [by_support[terminal]] if terminal in by_support else []

    def order(bridge_ids):
        return backgrounds + [by_support[k] for k in bridge_ids if k in by_support] + tail

    forward, swapped = order(earlier), order(reversed(earlier))
    assert sorted(forward) == sorted(swapped) == selected
    return dict(zip(POLICIES, (forward, swapped), strict=True))


def freeze(root, work, gold):
    reference = work / "compact-retrieve-read" / "manifest.json"
    prepare(root, work, gold, selector=bridge_order, modes=POLICIES, directory=DIRECTORY,
            protocol=PROTOCOL, extra={"compact_reference_sha256": digest(reference), "passage_token_isolation": True},
            encode_candidates=segmented_candidate_tokens)
    directory = work / DIRECTORY
    manifest = directory / "manifest.json"
    spec = read(manifest)
    unfiltered = read(reference)
    assert [r["id"] for r in spec["cases"]] == [r["id"] for r in unfiltered["cases"]]
    paths = {mode: directory / f"tokens-{mode}.json" for mode in POLICIES}
    decoded = [read(paths[mode]) for mode in POLICIES]
    assert all(len(rows) == 232 for rows in decoded)
    filtered = {mode: [] for mode in POLICIES}
    cases = []
    margins = {"present": 0, "missing": 0}
    for i, (row, prior) in enumerate(zip(spec["cases"], unfiltered["cases"], strict=True)):
        assert all(row["coverage"][status][mode] == prior["coverage"][status]["annotated"]
                   for status in margins for mode in POLICIES)
        changed = {}
        for offset, status in enumerate(margins):
            a, b = [tokens[2 * i + offset] for tokens in decoded]
            assert (a["id"], a["status"], a["answers"]) == (b["id"], b["status"], b["answers"])
            assert (a["id"], a["status"]) == (row["id"], status)
            assert Counter(a["ids"]) == Counter(b["ids"]), (row["id"], status)
            changed[status] = a["ids"] != b["ids"]
            if row["depth"] == 2:
                assert not changed[status]
                continue
            assert row["depth"] == 3
            margins[status] += int(changed[status])
            filtered[POLICIES[0]].append(a)
            filtered[POLICIES[1]].append(b)
        if row["depth"] == 3:
            cases.append({k: row[k] for k in ("id", "depth", "family", "terminal_missing")} | {"changed": changed})
    assert len(cases) == 58 and margins["present"] == 58
    for mode, inputs in filtered.items():
        assert len(inputs) == CHUNKS[-1][1]
        write_json(paths[mode], inputs)
    spec.update(cases=cases, chunks=CHUNKS, input_sha256={mode: digest(path) for mode, path in paths.items()},
                changed_contexts=margins, exact_token_bag_checks=232, two_hop_null_checks=116)
    write_json(manifest, spec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "work", "gold"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    freeze(args.root, args.work, args.gold)
