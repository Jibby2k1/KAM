#!/usr/bin/env python3
"""Measure the exact training-only coverage of a fixed five-position route."""
import argparse
from collections import Counter
from itertools import combinations
from math import log
from pathlib import Path

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_route_position_training import PROTOCOL, SHIFTS

AUDIT = "kam-static-position-training-prior-v1"
BLOCK = 64
SLOTS = 5


def best_fixed(targets):
    candidates = sorted(set().union(*targets))
    indices = {block: 1 << i for i, block in enumerate(candidates)}
    masks = Counter(sum(indices[b] for b in blocks) for blocks in targets)
    total = len(targets)
    counts = Counter(next(iter(blocks)) for blocks in targets if len(blocks) == 1)
    singles = sum(counts.values())
    assert total > 0 and singles > 0
    best, chosen = -1, ()
    for pins in combinations(candidates, min(SLOTS, len(candidates))):
        route = sum(indices[b] for b in pins)
        hits = sum(count for bits, count in masks.items() if bits & route)
        if hits > best:
            best, chosen = hits, pins
    return {
        "targets": total,
        "unique_blocks": len(candidates),
        "question_singletons": singles,
        "singleton_empirical_entropy_nats": -sum(
            (count / singles) * log(count / singles) for count in counts.values()
        ),
        "head_independent_best_five_blocks": chosen,
        "head_independent_best_five_hits": best,
        "head_independent_best_five_fraction": best / total,
        "single_label_counts": dict(counts),
    }


def summarize(plan_path, bridge_path):
    plan, prior = map(read, (plan_path, bridge_path))
    assert plan["protocol"] == PROTOCOL and tuple(plan["allowed_shifts"]) == SHIFTS
    assert plan["source_bridge_labels_sha256"] == digest(bridge_path)
    rows, old = plan["positions"], prior["questions"]
    assert len(rows) == 128 and set(rows) == set(old)
    offsets = {str(seed): plan["placement_by_seed"][str(seed)] for seed in SEEDS}
    assignments = {"fixed": dict.fromkeys(rows, 0)} | offsets
    output = {}
    for key, choose in assignments.items():
        assert set(choose) == set(rows)
        targets = {
            q: {(token + choose[q]) // BLOCK for span in row["mentions"] for token in span} - {0}
            for q, row in rows.items()
        }
        assert all(targets.values()) and all(0 < b < 62 for target in targets.values() for b in target)
        output[key] = {
            "all": best_fixed(list(targets.values())),
            "linked": best_fixed([targets[q] for q in rows if old[q]["linked"]]),
            "unlinked": best_fixed([targets[q] for q in rows if not old[q]["linked"]]),
        }
    return {
        "protocol": AUDIT,
        "training_only": True,
        "position_plan_sha256": digest(plan_path),
        "bridge_audit_sha256": digest(bridge_path),
        "optional_slots": SLOTS,
        "outcomes": output,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("training_plan", "bridge_audit", "output"):
        parser.add_argument(key, type=Path)
    a=parser.parse_args()
    write_json(a.output, summarize(a.training_plan, a.bridge_audit))
