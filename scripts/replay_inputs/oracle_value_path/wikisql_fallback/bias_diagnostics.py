"""Separate mirrored option preference from signed answer signal on owner tapes."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median


def private(path):
    if path.parent.stat().st_mode & 0o077 or path.is_symlink() or path.stat().st_mode & 0o077:
        raise ValueError("expected a private path")
    return json.loads(path.read_bytes())


def diagnose(stage):
    layout = stage / "layout.safe.json"
    layout_sha = sha256(layout.read_bytes()).hexdigest()
    keys = private(stage / "layout.key.private.json")["rows"]
    primary = private(stage / "competence.safe.json")
    if primary["layout_manifest_sha256"] != layout_sha or len(keys) != primary["held_pairs"]:
        raise ValueError("paired metrics must use the same frozen panel")
    tapes = [private(stage / f"competence-{seed}.private.json") for seed in primary["seeds"]]
    per_view = {}
    for view in primary["views"]:
        counts = Counter()
        slot, signal = [], []
        for tape in tapes:
            if tape["layout_manifest_sha256"] != layout_sha:
                raise ValueError("unexpected score tape")
            for key, row in zip(keys, tape["records"], strict=True):
                if key["id"] != row["id"]:
                    raise ValueError("unexpected wire order")
                oriented = {}
                worlds = row["views"][view]
                by_role = {label["role"]: (pair, label["expected"][0])
                           for label, pair in zip(key["worlds"], worlds, strict=True)}
                for role in ("factual", "changed"):
                    pair, first_label = by_role[role]
                    left, right = pair
                    if not all(map(isfinite, pair)):
                        raise ValueError("finite raw margins are required")
                    common, contrast = (left + right) / 2, (left - right) / 2
                    q = (2 * first_label - 1) * contrast
                    oriented[role] = q
                    slot.append(abs(common))
                    signal.append(abs(q))
                    counts["always_a_worlds"] += left < 0 and right < 0
                    counts["always_b_worlds"] += left > 0 and right > 0
                    counts["positive_signal_lost_to_slot"] += 0 < q <= abs(common)
                    counts["positive_signal_worlds"] += q > 0
                    counts["zero_signal_worlds"] += q == 0
                    counts["both_world_orders_correct_total"] += q > abs(common)
                counts["raw_margin_unchanged_under_fact_swap"] += by_role["factual"][0] == by_role["changed"][0]
                counts["pooled_margin_follows_both_worlds"] += all(q > 0 for q in oriented.values())
        per_view[view] = {"counts": dict(counts), "scored_world_seed_pairs": len(slot),
                          "median_absolute_slot_term": median(slot), "median_absolute_answer_term": median(signal)}
    return {"protocol": "kam-wikisql-mirror-diagnostic-v1", "layout_sha256": layout_sha,
            "paired_cases_per_seed": len(keys), "views": per_view}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    print(json.dumps(diagnose(parser.parse_args().stage), sort_keys=True, allow_nan=False))
