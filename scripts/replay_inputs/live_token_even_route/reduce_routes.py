"""Verify and pool the three aggregate-only native shortlist receipts."""

import argparse
import hashlib
import json
import math
from pathlib import Path


STUDY = "kam-live-token-even-route-v1"
SEEDS = (731201, 731211, 731221)
AGES = ("64", "256")
MODES = ("odd", "amplify")
COHORTS = {"all": 192, "linked": 96, "unlinked": 96}


def load(path):
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-12)


def audit(tape, seed, index, previous):
    if (tape["study"] != STUDY or tape["seed"] != seed or tape["layer"] != 23 or tape["arm"] != "top4-silu"
            or set(tape["ages"]) != set(AGES) or tape["observed_site"] != "last query only"
            or tape["edited_rows"] != "all queries at this adapter" or not str(tape["job"]).isdecimal()
            or tape["prior_even_reference_sha256"] != previous["private_tape_sha256"][index]
            or any(tape[flag] is not True for flag in ("stock_words_exact", "same_native_key_and_value_words",
                                                      "actual_native_topk_and_routed_words_exact"))):
        raise ValueError("native shortlist tape lost its sealed source or exact replay checks")
    for age in AGES:
        cohorts = tape["ages"][age]["results"]
        if set(cohorts) != set(COHORTS):
            raise ValueError("native distractor cohort missing")
        pieces = [cohorts[name]["heads"]["all"] for name in ("linked", "unlinked")]
        full = cohorts["all"]["heads"]["all"]
        for name, questions in COHORTS.items():
            group = cohorts[name]
            heads = group["heads"]
            if (group["questions"] != questions or group["presentations"] != 2 * questions
                    or set(heads) != {"0", "1", "2", "3", "all"}):
                raise ValueError("source denominator or exact head geometry changed")
            for head, values in heads.items():
                rows = 2 * questions * (4 if head == "all" else 1)
                if values["rows"] != rows or values["contestable_rows"] != rows or values["selected_slots"] != 4 * rows:
                    raise ValueError("a frozen receiver lost its legal top-four denominator")
                for mode in MODES:
                    changed, replaced = (values[f"{mode}_{field}"] for field in ("changed_rows", "replaced_slots"))
                    if not 0 <= changed <= replaced <= 4 * changed or changed > rows:
                        raise ValueError("invalid native shortlist replacement counts")
                    if not close(values[f"{mode}_changed_fraction"], changed / rows):
                        raise ValueError("stored route fraction disagrees with its numerator")
        for field in ("rows", "selected_slots", "stock_tied_boundary_rows",
                      *(f"{mode}_changed_rows" for mode in MODES), *(f"{mode}_replaced_slots" for mode in MODES)):
            if full[field] != sum(piece[field] for piece in pieces):
                raise ValueError("linked and unlinked counts do not reconstruct the full panel")
        for mode in ("stock", *MODES):
            actual = cohorts["all"]["reader"][mode]
            reference = previous["age_results"][age][mode]
            if (not close(actual["strict_both_order_count"] / COHORTS["all"],
                          reference["strict_retrieval"]["level"]["mean_by_seed"][index])
                    or not close(actual["oriented_margin_mean"], reference["oriented_margin"]["level"]["mean_by_seed"][index])):
                raise ValueError("native route study did not reproduce the published reader summary")


def pooled(rows):
    count = sum(row["rows"] for row in rows)
    slots = sum(row["selected_slots"] for row in rows)
    keys = sum(row["valid_keys"] for row in rows)
    coordinates = sum(row["query_coordinates"] for row in rows)
    summary = {"presentations_by_head": count, "stock_boundary_ties": sum(row["stock_tied_boundary_rows"] for row in rows),
               "stock_mean_boundary_gap": math.fsum(row["stock_gap_sum"] for row in rows) / count,
               "amplification_cosine_to_even_in_query_by_seed": [row["query_amplify_cosine_to_even"] for row in rows],
               "amplification_cosine_to_even_in_centered_scores_by_seed": [row["centered_score_amplify_cosine_to_even"] for row in rows]}
    for mode in MODES:
        replaced = sum(row[f"{mode}_replaced_slots"] for row in rows)
        changed = sum(row[f"{mode}_changed_rows"] for row in rows)
        summary[mode] = {"changed": changed, "change_by_seed": [row[f"{mode}_changed_fraction"] for row in rows],
                         "changed_fraction": changed / count, "replaced_slots": replaced,
                         "union_weighted_jaccard": (slots - replaced) / (slots + replaced),
                         "query_rms": math.sqrt(math.fsum(row[f"{mode}_query_delta_sq"] for row in rows) / coordinates),
                         "centered_score_rms": math.sqrt(math.fsum(row[f"{mode}_centered_delta_sq"] for row in rows) / keys),
                         "score_oscillation_mean": math.fsum(row[f"{mode}_oscillation_sum"] for row in rows) / count,
                         "strict_gap_certificate_fraction": sum(row[f"{mode}_gap_stable_rows"] for row in rows) / count,
                         "directional_gap_certificate_fraction": sum(row[f"{mode}_directional_gap_stable_rows"] for row in rows) / count}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=Path(__file__).parent)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    previous, prev_hash = load(args.previous)
    if (tuple(previous["seeds"]) != SEEDS or not previous["stock_words_exact"]
            or previous["study"] != "kam-live-token-even-development-v1"):
        raise ValueError("prior intervention receipt is not the exact three-fit reference")
    tapes, hashes = zip(*(load(args.stage / f"even-route-{seed}.safe.json") for seed in SEEDS), strict=True)
    for index, (tape, seed) in enumerate(zip(tapes, SEEDS, strict=True)):
        audit(tape, seed, index, previous)
    if any(len({tape[field] for tape in tapes}) != 1 for field in ("source_archive_sha256", "input_manifest_sha256", "revision")):
        raise ValueError("native receipts used different checkpoints or test panels")
    results = {age: {cohort: {head: pooled([tape["ages"][age]["results"][cohort]["heads"][head] for tape in tapes])
                    for head in ("0", "1", "2", "3", "all")} for cohort in COHORTS} for age in AGES}
    with args.output.open("x") as out:
        json.dump({"study": STUDY + "-pooled", "seeds": SEEDS, "jobs": [tape["job"] for tape in tapes],
                   "prior_safe_sha256": prev_hash, "aggregate_tape_sha256_by_seed": dict(zip(map(str, SEEDS), hashes)),
                   "question_counts": COHORTS, "results": results,
                   "scope": "descriptive pooled final-query head counts across both orders and fixed fits"},
                  out, allow_nan=False, indent=2, sort_keys=True)
        out.write("\n")


if __name__ == "__main__":
    main()
