"""Owner-only descriptive E431 grading over exact E429 full and unseen cohorts."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import math
import re

import numpy as np

from e424_io import Stop, encode, lines, need, pin, read_bytes, write_new
from e424_owner_source import row_metrics, twin_metrics
from e431_io import (BASE_IDS, E428_SELECTION, LEXICAL, METHODS, PROTOCOL, RANK_KEYS, RANK_STUDY, SCOPE, SEEDS,
                     SOURCE, TOKEN, WIRE, axes, directory, read_json, score_arrays, verify_stage)
from metrics_e428 import PairedIntervals

GRADE_STUDY = "kam-finqa-official-test-sensitivity-owner-e431-v1"
DRAWS = 20000
BOOTSTRAPS = {"full": (431211, 431223), "unseen": (431227, 431239)}
CONTRASTS = (("e424_true", "frozen_cosine"), ("e424_true", "bm25"), ("e424_true", "supervised_blend"),
             ("e428_genuine", "e428_nll"), ("e428_genuine", "e428_background"), ("e428_background", "e428_nll"))
TEST_STUDY = "kam-finqa-official-test-e429-v1"
OWNER_FILES = {"artifact_address": "address-only-intervention.json", "artifact_group": "owner-group-index.jsonl",
               "artifact_exposure": "source-exposure-membership.private.json"}
MEMBERSHIP_KEYS = {"original_test_ordinals_for_primary", "original_test_ordinals_stricter",
                   "origin_component_by_test_ordinal", "unseen_structural_twins_original_ordinals",
                   "blind_wire_sha256"}
ADDRESS_KEYS = {"rows", "structural_twin_ordinal_pairs", "blind_wire_sha256"}
GROUP_KEYS = {"ordinal", "author_id", "company", "report", "page", "component", "candidate_ids",
              "candidate_pool_sha256", "normalized_candidate_pool_sha256", "normalized_question_sha256"}


def check_numeric_replay(scores, ranks):
    old = [i for i, (name, _) in enumerate(axes()) if name == "e424_true"]
    new = [i for i, (name, _) in enumerate(axes()) if name == "e428_nll"]
    need(np.array_equal(scores[old].view(np.uint64), scores[new].view(np.uint64))
         and np.array_equal(ranks[old], ranks[new]), "e431-owner-whole-score-ancestral-replay")


def load_rank(path, rank_pin, encoding, stage_pin):
    directory(path, {"rank.safe.json", "ranking.private.npz"})
    seal = read_json(path / "rank.safe.json", rank_pin)
    expected_axes = [{"arm": arm, "seed": seed, "native_score_dtype": "float64"
                      if arm in ("bm25", "supervised_blend") else "float32"} for arm, seed in axes()]
    need(set(seal) == RANK_KEYS and seal["study"] == RANK_STUDY and seal["role"] == SCOPE.role
         and seal["protocol_sha256"] == PROTOCOL and seal["stage_sha256"] == stage_pin and seal["parents"] == BASE_IDS
         and seal["source_safe_sha256"] == SOURCE and seal["blind_input_sha256"] == WIRE
         and seal["token_receipt_sha256"] == TOKEN and seal["encoding_receipt_sha256"] == encoding
         and seal["lexical_receipt_sha256"] == LEXICAL and seal["rows"] == SCOPE.questions
         and seal["candidates"] == SCOPE.candidates and all(pin(seal[k]) for k in (
             "tokens_sha256", "features_sha256", "encoding_receipt_sha256", "lexical_implementation_sha256",
             "lexical_rank_sha256"))
         and seal["arms"] == expected_axes and seal["native_gold_opened"] is False
         and seal["parameter_refit_performed"] is False and seal["ranked_ordinals_are_local"] is True
         and seal["baseline_same_backend_bits_exact"] is True and seal["native_score_dtypes_promoted_losslessly"] is True,
         "e431-owner-test-rank-identity")
    runtime = seal["runtime"]
    fields = {"device_type", "torch_version", "numpy_version", "cuda_version", "device_name", "cuda_capability",
              "score_mode", "batches", "cross_device_bit_equivalence_claimed", "scoring_wall_s"}
    modes = {"cpu": "portable_cpu_same_fixed_ranker", "cuda": "matched_cu128_cuda_runtime"}
    need(set(runtime) == fields and runtime["device_type"] in modes
         and runtime["score_mode"] == modes[runtime["device_type"]] and runtime["batches"] == 32
         and runtime["cross_device_bit_equivalence_claimed"] is False
         and type(runtime["scoring_wall_s"]) in (float, int) and math.isfinite(runtime["scoring_wall_s"])
         and runtime["scoring_wall_s"] >= 0, "e431-owner-score-runtime")
    raw = read_bytes(path / "ranking.private.npz", seal["ranking_sha256"], 24 * 1024**2)
    score, rank, offsets = score_arrays(raw, SCOPE.questions, SCOPE.candidates, len(axes()), np.float64)
    for row, label in zip(score, expected_axes, strict=True):
        if label["native_score_dtype"] == "float32":
            need(np.array_equal(row.view(np.uint64), row.astype(np.float32).astype(np.float64).view(np.uint64)),
                 "e431-owner-dense-score-promotion")
    check_numeric_replay(score, rank)
    return (score, rank, offsets), seal


def open_e429_safe(projection):
    result = read_json(projection / "source.safe.json", SOURCE, private=True)
    census, join = result["full_native_census"], result["exposure_audit"]
    unseen = join["qualified_unseen_twins"]
    need(result["study"] == TEST_STUDY and result["source_role"] == "official-test"
         and result["status"] == "official_test_source_qualified" and result["private_wires_written"] is True
         and result["source_ordinal_invalid_evidence_count"] == 0 and result["source_rows"] == SCOPE.questions
         and result["source_blind_wire_sha256"] == result["artifacts"]["blind-wire.jsonl"] == WIRE
         and census["questions"] == SCOPE.questions and census["ordered_candidate_instances"] == SCOPE.candidates
         and census["questions_gold_arity_exceeds_three"] == 41
         and census["groups"]["strict_report_components"] == 278
         and census["native_twins"]["greedy_disjoint_pairs"] == 167
         and census["native_twins"]["greedy_pair_components"] == 136
         and join["official_report_components"] == 273 and join["primary_unseen_questions"] == 109
         and join["primary_unseen_components"] == 36 and unseen["greedy_disjoint_pairs"] == 19
         and unseen["greedy_pair_components"] == 16 and join["strict_all_original_train_unseen_questions"] == 85
         and join["strict_all_original_train_unseen_components"] == 31
         and join["unseen_population_determined_without_test_labels"] is True
         and join["official_primary_source_floor_pass"] is False and unseen["structural_floor_pass"] is False,
         "e431-preserve-official-source-exposure-stop")
    return result


def ordinal_set(values, limit, name):
    need(type(values) is list and bool(values) and all(type(x) is int and 0 <= x < limit for x in values)
         and values == sorted(set(values)), name)
    return set(values)


def verify_pairs(rows, allowed, index, groups, gold, n, n_components, is_unseen):
    used, prior = set(), (-1, -1)
    need(type(rows) is list and len(rows) == n, "e431-original-twin-pair-count")
    for pair in rows:
        need(type(pair) is list and len(pair) == 2 and all(type(a) is int and a in allowed for a in pair),
             "e431-original-twin-pair-shape")
        a, b = pair
        u, v = index[a], index[b]
        ga, gb = gold[a], gold[b]
        support_type_a = sum(u["candidate_ids"][j].startswith("table_") for j in ga)
        support_type_b = sum(v["candidate_ids"][j].startswith("table_") for j in gb)
        need(a < b and prior < (a, b) and a not in used and b not in used
             and all(u[k] == v[k] for k in ("page", "component", "candidate_ids", "candidate_pool_sha256"))
             and u["normalized_question_sha256"] != v["normalized_question_sha256"]
             and groups[a] == groups[b] and 1 <= len(ga) == len(gb) <= 3 and ga - gb and gb - ga
             and support_type_a == support_type_b, "e431-original-twin-structural-binding")
        used.update(pair)
        prior = a, b
    if is_unseen:
        grouping = len({groups[a] for a, _ in rows})
    else:
        grouping = len({index[a]["component"] for a, _ in rows})
    need(grouping == n_components, "e431-original-twin-component-count")


def inspect_targets(address, index, members, offsets, *, native=True):
    count = len(offsets) - 1
    need(set(address) == ADDRESS_KEYS and set(members) == MEMBERSHIP_KEYS and len(index) == count
         and len(address["rows"]) == count and address["blind_wire_sha256"] == members["blind_wire_sha256"],
         "e431-owner-key-roster")
    if native:
        need(address["blind_wire_sha256"] == WIRE, "e431-owner-key-source")
    labels = []
    for i, (entry, idx, count_in_row) in enumerate(zip(address["rows"], index, np.diff(offsets), strict=True)):
        need(type(entry) is dict and set(entry) == {"ordinal", "support_ordinals"} and entry["ordinal"] == i
             and set(idx) == GROUP_KEYS and idx["ordinal"] == i and type(idx["component"]) is int
             and len(idx["candidate_ids"]) == count_in_row and len(set(idx["candidate_ids"])) == count_in_row
             and all(type(x) is str and re.fullmatch(r"(text|table)_[0-9]+", x) is not None for x in idx["candidate_ids"])
             and pin(idx["candidate_pool_sha256"]) and pin(idx["normalized_question_sha256"]),
             "e431-owner-candidate-line-coordinate")
        labels.append(ordinal_set(entry["support_ordinals"], count_in_row, "e431-owner-support-membership"))
    groups = members["origin_component_by_test_ordinal"]
    unseen_list, strict_list = (members[k] for k in (
        "original_test_ordinals_for_primary", "original_test_ordinals_stricter"))
    unseen = ordinal_set(unseen_list, count, "e431-unseen-original-order")
    stricter = ordinal_set(strict_list, count, "e431-stricter-original-order")
    need(type(groups) is list and len(groups) == count and all(type(a) is int and a >= 0 for a in groups),
         "e431-frozen-exposure-component-roster")
    unseen_groups = {groups[i] for i in unseen}
    need(stricter <= unseen and all((g in unseen_groups) == (row in unseen) for row, g in enumerate(groups)),
         "e431-frozen-closed-exposure-components")
    full_pairs = address["structural_twin_ordinal_pairs"]
    unseen_pairs = members["unseen_structural_twins_original_ordinals"]
    if native:
        need(len(unseen) == 109 and len(stricter) == 85 and len(set(groups)) == 273
             and len({groups[i] for i in unseen}) == 36 and len({idx["component"] for idx in index}) == 278
             and sum(len(g) > 3 for g in labels) == 41 and sum(len(labels[i]) > 3 for i in unseen) == 0,
             "e431-native-original-source-denominators")
        verify_pairs(full_pairs, set(range(count)), index, groups, labels, 167, 136, False)
        verify_pairs(unseen_pairs, unseen, index, groups, labels, 19, 16, True)
    else:
        verify_pairs(full_pairs, set(range(count)), index, groups, labels,
                     len(full_pairs), len({index[a]["component"] for a, _ in full_pairs}), False)
        verify_pairs(unseen_pairs, unseen, index, groups, labels,
                     len(unseen_pairs), len({groups[a] for a, _ in unseen_pairs}), True)
    return labels, groups, unseen_list, full_pairs, unseen_pairs


def load_targets(projection, safe, offsets):
    private, registered = projection / "owner-private", safe["artifacts"]
    address_name, index_name, member_name = OWNER_FILES.values()
    address = read_json(private / address_name, registered[address_name], private=True)
    index = lines(read_bytes(private / index_name, registered[index_name], 8 * 1024**2), SCOPE.questions)
    members = read_json(private / member_name, registered[member_name], private=True)
    return inspect_targets(address, index, members, offsets)


def arm_view(values):
    return {arm: values[[i for i, (name, _) in enumerate(axes()) if name == arm]]
            for arm in METHODS}


def summaries(matrix, groups, seed, draws):
    intervals = PairedIntervals(groups, seed, draws)
    scores, compared = {}, {}
    for metric, values in matrix.items():
        by_arm = arm_view(values)
        scores[metric] = {method: {"pooled_mean": float(v.mean()), "means_by_seed": v.mean(axis=1).tolist(),
                                  "sums_by_seed": v.sum(axis=1).tolist()} for method, v in by_arm.items()}
        compared[metric] = {
            f"{u}_minus_{v}": intervals.describe(by_arm[u] - by_arm[v]) for u, v in CONTRASTS
        }
    return {"scores": scores, "paired_descriptive": compared}


def exact_twin_ties(scores, offsets, gold, pairs):
    flags = np.zeros((len(scores), len(pairs)), dtype=np.uint8)
    for j, (a, b) in enumerate(pairs):
        sa, sb = (slice(*offsets[q:q+2]) for q in (a, b))
        own, rival = (sorted(gold[x] - gold[y]) for x, y in ((a, b), (b, a)))
        left, right = scores[:, sa], scores[:, sb]
        flags[:, j] = ((left[:, own].min(axis=1) == left[:, rival].max(axis=1)) |
                       (right[:, rival].min(axis=1) == right[:, own].max(axis=1)))
    return {arm: values.sum(axis=1).tolist() for arm, values in arm_view(flags).items()}


def exact_cutoff_ties(scores, ranks, offsets, rows):
    flags = np.zeros((len(scores), len(rows)), dtype=np.uint8)
    for j, q in enumerate(rows):
        lo, hi = offsets[q:q+2]
        if hi - lo > 3:
            order = ranks[:, lo:hi]
            sorted_three_four = np.take_along_axis(scores[:, lo:hi], order[:, 2:4], axis=1)
            flags[:, j] = sorted_three_four[:, 0] == sorted_three_four[:, 1]
    return {arm: values.sum(axis=1).tolist() for arm, values in arm_view(flags).items()}


def score_cohorts(scores, ranks, offsets, gold, groups, unseen, full_pairs, unseen_pairs, draws=DRAWS):
    ordinary = row_metrics(offsets, ranks, gold)
    output = {}
    for name, rows, pairs in (("full", list(range(len(gold))), full_pairs), ("unseen", unseen, unseen_pairs)):
        ordinary_seed, twin_seed = BOOTSTRAPS[name]
        report = [groups[q] for q in rows]
        twin_reports = [groups[a] for a, _ in pairs]
        row_values = {metric: array[:, rows] for metric, array in ordinary.items()}
        twin_values = twin_metrics(scores, offsets, gold, pairs, ordinary["complete@3"])
        output[name] = {"questions": len(rows), "exposure_report_components": len(set(report)),
                        "candidate_occurrences": sum(int(offsets[q+1] - offsets[q]) for q in rows),
                        "support_arity_histogram": {str(k): v for k, v in sorted(Counter(len(gold[q]) for q in rows).items())},
                        "three_slot_support_unreachable_questions": sum(len(gold[q]) > 3 for q in rows),
                        "structural_twins": len(pairs), "twin_exposure_report_components": len(set(twin_reports)),
                        "ordinary": summaries(row_values, report, ordinary_seed, draws),
                        "twins": summaries(twin_values, twin_reports, twin_seed, draws),
                        "exact_top3_boundary_ties_by_seed": exact_cutoff_ties(scores, ranks, offsets, rows),
                        "exact_twin_exclusive_endpoint_ties_by_seed": exact_twin_ties(scores, offsets, gold, pairs)}
    return output


def job(value):
    if value is not None:
        need(re.fullmatch(r"[1-9][0-9]{0,11}(?:_[0-9]{1,6})?", value) is not None, "e431-job-id")
    return value


def run(args):
    verify_stage(args.stage_sha256)
    need(args.output.is_absolute() and args.output.parent == args.output.parent.resolve()
         and not args.output.exists() and not args.output.is_symlink(), "e431-owner-fresh-output")
    (scores, ranks, offsets), seal = load_rank(args.rank_dir, args.rank_sha256, args.encoding_sha256, args.stage_sha256)
    safe = open_e429_safe(args.projection)
    gold, components, unseen, full_pairs, unseen_pairs = load_targets(args.projection, safe, offsets)
    cohorts = score_cohorts(scores, ranks, offsets, gold, components, unseen, full_pairs, unseen_pairs)
    cohorts["full"]["source_native_report_components"] = 278
    cohorts["full"]["source_native_twin_report_components"] = 136
    output = {"study": GRADE_STUDY, "stage_sha256": args.stage_sha256, "protocol_sha256": PROTOCOL,
              "e429_source_safe_sha256": SOURCE, "rank_receipt_sha256": args.rank_sha256,
              "encoding_receipt_sha256": args.encoding_sha256, "e428_selection_sha256": E428_SELECTION,
              "rank_job_id": job(args.rank_job_id), "grade_job_id": job(args.grade_job_id),
              "score_runtime": seal["runtime"], "baseline_same_backend_full_array_bits_exact": True,
              "parameter_refit_performed": False, "owner_program_or_answer_key_opened": False,
              "aggregate_output_only": True, "independent_transfer_admitted": False,
              "report_disjoint_source_gate": {"ordinary_floor_pass": False, "strict_twin_floor_pass": False,
                  "unseen_questions": 109, "unseen_components": 36, "unseen_twins": 19, "unseen_twin_components": 16,
                  "stricter_original_train_unseen_questions": 85, "stricter_original_train_unseen_components": 31},
              "inference": {"pair_all_fixed_training_seeds": list(SEEDS), "bootstrap_draws": DRAWS,
                  "ordinary_and_twin_seeds_by_role": BOOTSTRAPS, "unit": "E429 closed exposure component"},
              "role_scope": {"full": "shared-source descriptive official test sensitivity",
                             "unseen": "predefined small source-disjoint exploratory subset"},
              "cohorts": cohorts}
    return write_new(args.output, encode(output))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("rank-dir", "projection", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("rank-sha256", "stage-sha256", "encoding-sha256"):
        parser.add_argument("--" + name, required=True)
    for name in ("rank-job-id", "grade-job-id"):
        parser.add_argument("--" + name)
    try:
        print(run(parser.parse_args()))
    except Stop as error:
        raise SystemExit(str(error)) from None
    except (OSError, KeyError, TypeError, ValueError, RuntimeError):
        raise SystemExit("e431-owner-input-or-custody") from None


if __name__ == "__main__":
    main()
