"""Aggregate sealed WikiSQL sender geometry without reading outcomes or exporting rows."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median

from edge_read import source_positions
from native_intervene import BLOCK, HELD_PAIRS, read_json
from residual_patch import STRICT_LAYOUT_SHA256


def audit(layout_dir):
    layout, layout_sha = read_json(layout_dir / "short.safe.json")
    sealed, key_sha = read_json(layout_dir / "short.key.private.json", private=True)
    rows = sealed["rows"]
    if (layout_sha != STRICT_LAYOUT_SHA256 or key_sha != layout["key_sha256"] or len(rows) != HELD_PAIRS
            or len({row["family"] for row in rows}) != HELD_PAIRS):
        raise ValueError("The strict compact layout and source cohort do not match their commitments")

    counts = Counter()
    overlaps = {arm: Counter() for arm in ("evidence", "background")}
    position_gaps = []
    for row in rows:
        geometry = row["geometries"]["aligned_short"]
        evidence, background = source_positions(geometry["evidence_blocks"], geometry["foil_blocks"],
                                                 geometry["question_start"], BLOCK)
        gold_cell = set(range(*geometry["gold_span"]))
        sham_cell = set(range(*geometry["sham_span"]))
        if (not gold_cell or not sham_cell or not gold_cell.issubset(evidence)
                or set(evidence) & set(background) or len(evidence) != len(background)):
            raise ValueError("The native sender and background rules disagree with their source geometry")
        counts[len(evidence)] += 1
        position_gaps.append(mean(background) - mean(evidence))
        for arm, positions in (("evidence", evidence), ("background", background)):
            overlaps[arm]["intersects_same_answer_edited_cell"] += bool(sham_cell.intersection(positions))
            overlaps[arm]["covers_entire_same_answer_edited_cell"] += sham_cell.issubset(positions)
            overlaps[arm]["touches_protected_always_retained_first_block"] += any(pos < BLOCK for pos in positions)

    return {"study": "kam-wikisql-edge-source-overlap-v1", "paired_source_components": len(rows),
            "strict_layout_sha256": layout_sha, "strict_key_sha256": key_sha,
            "equal_sender_token_count_all_components": True, "evidence_and_background_disjoint_all_components": True,
            "evidence_covers_gold_cell_all_components": True, "matched_sender_token_count_histogram": dict(counts),
            "overlap_cases_by_arm": overlaps,
            "background_minus_evidence_mean_token_position": {"minimum": min(position_gaps),
                                                              "median": median(position_gaps),
                                                              "maximum": max(position_gaps)},
            "source_only": True}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--layout-stage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.layout_stage)
    with args.output.open("x") as handle:
        json.dump(result, handle, allow_nan=False, indent=2, sort_keys=True)
        handle.write("\n")
