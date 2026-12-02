"""Generated end-to-end grade, exact ties and pre-key custody fixtures."""
from argparse import Namespace
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

import grade_e430 as grade
import metrics_e430 as metrics


def pin(text):
    return sha256(text.encode()).hexdigest()


def fixture_ranks(values, widths):
    # Python stable sorted comparisons recreate finite descending order from the source ordinal.
    offsets = [0]
    for w in widths:
        offsets.append(offsets[-1] + w)
    rows = [[i for l, r in zip(offsets[:-1], offsets[1:])
             for i in sorted(range(r-l), key=lambda i: x[l+i], reverse=True)] for x in values]
    return np.asarray(offsets, dtype=np.int64), np.asarray(rows, dtype=np.int32)


def generated():
    supports = (((0, 2), (1, 3)), ((0,), (1,)), ((0, 1, 2, 3), (1, 2, 3, 4)))
    twins = [metrics.Twin(a, b, pin(f"family{i}")) for i, (a, b) in enumerate(supports)]
    vals = []
    for arm in metrics.ARMS:
        lane = []
        for i, row in enumerate(supports):
            for j, tr in enumerate(row):
                label = arm["arm"]
                if label in {"frozen_cosine", "hybrid"}:
                    use = tr if (i == 0 or (label == "frozen_cosine" and i == 2)) else row[1-j]
                    decision = [10. - k if k in use else -float(k) for k in range(6)]
                elif label in {"bm25", "template_position", "query_blind"}:
                    decision = [2., 2., 1., 1., 0., -1.]
                elif label == "true":
                    decision = ([10. - k if k in tr else -float(k) for k in range(6)] if i != 2
                                else [5., 9., 8., 7., 5., -1.])
                else:
                    use = row[1-j] if i < 2 else tr
                    decision = [10. - k if k in use else -float(k) for k in range(6)]
                lane.extend(decision)
        vals.append(lane)
    vals = np.asarray(vals, dtype=np.float64)
    offs, rank = fixture_ranks(vals, [6] * 6)
    return vals, offs, rank, twins


def fractional_ap(order, target):
    ranks = [i for i, ordinal in enumerate(order, start=1) if ordinal in target]
    return sum(Fraction(j, rank) for j, rank in enumerate(ranks, start=1)) / len(target)


def metrics_fixture():
    scores, offsets, ranks, twins = generated()
    assert np.array_equal(metrics.exact_ranks(scores, offsets), ranks)
    out = metrics.grade(scores, offsets, ranks, twins, "test", draws=256)
    t = out["twin"]
    strict = t["strict_exclusive_reversal"]
    assert strict["true"]["row_sums_by_seed"] == [2] * 5
    assert strict["hybrid"]["row_sums_by_seed"] == [1]
    assert strict["permuted"]["row_sums_by_seed"] == [1] * 5
    assert strict["query_blind"]["row_sums_by_seed"] == [0] * 5
    assert t["joint_strict_and_both_complete@3"]["true"]["row_sums_by_seed"] == [2] * 5
    assert t["joint_strict_and_both_complete@5"]["true"]["row_sums_by_seed"] == [2] * 5
    assert out["twin_exact_ties_by_seed"]["twin_with_any_exact_exclusive_tie"]["true"] == [1] * 5
    assert out["twin_exact_ties_by_seed"]["exclusive_tied_ordered_pair_count"]["true"] == [2] * 5
    assert out["ordinary_exact_ties_by_seed"]["whole_pool_exact_tie_group_count"]["query_blind"] == [12] * 5
    assert out["capacity"]["common_list_both_complete_possible_twins@3"] == 1
    assert out["capacity"]["query_aware_both_complete_possible_twins@3"] == 2
    assert out["capacity"]["common_list_both_complete_possible_twins@5"] == 3
    targets = [support for twin in twins for support in (twin.support_a, twin.support_b)]
    bm25 = metrics.roster_indices()["bm25"][0]
    expected = sum(fractional_ap(ranks[bm25, q * 6:(q + 1) * 6], target)
                   for q, target in enumerate(targets))
    actual = out["ordinary"]["macro_average_precision"]["bm25"]["row_sums_by_seed"][0]
    assert abs(actual - float(expected)) <= 1e-15
    ns = out["strict_matched_null_truth_pair_check"]
    assert ns["per_seed_true_wins"] == [2] * 5 and ns["per_seed_permuted_wins"] == [1] * 5
    assert ns["per_seed_net_strict_twins"] == [1] * 5 and ns["arithmetic_check_exact"]
    assert out["mechanism_comparison_with_hybrid"]["held_registered"]
    assert not out["mechanism_comparison_with_hybrid"]["mechanism_gate_passed"]  # zero lower bound from 3 clusters
    dev = metrics.grade(scores, offsets, ranks, twins, "dev", draws=256)
    assert dev["mechanism_comparison_with_hybrid"]["mechanism_gate_passed"] is None
    assert dev["bootstrap"]["per_split_seed"] == 430191

    # Exact constant-lane paired uncertainty remains constant under any seed/document resample.
    boot = metrics.Bootstrap([x.group for x in twins], metrics.BOOTSTRAP, draws=256)
    constant = boot.interval(np.full((5, 3), .25))
    assert constant["paired_document95_pp"] == constant["crossed_document_seed95_pp"] == [25., 25.]
    assert constant["paired_document_one_sided_lower95_pp"] == 25.
    assert constant["favorable_seeds"] == 5

    # A small exhaustive reference crossing checks raw strict and EPS-free tie semantics.
    grid = np.array(list(product((-1., 0., 1.), repeat=4)), dtype=np.float64)
    strict, tie = metrics.trait(grid, [0, 1], [2, 3])
    for row, got, exact_ties in zip(grid, strict, tie):
        assert bool(got) == all(row[i] > row[j] for i, j in product((0, 1), (2, 3)))
        assert exact_ties == sum(row[i] == row[j] for i, j in product((0, 1), (2, 3)))
    return out


def safe_file(path, data):
    return grade.write_output(path, data)


def binary(path, objects):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
        np.savez(f, **objects)
    return grade.digest(path.read_bytes())


def custody_fixture(root):
    scores, offsets, ranks, twins = generated()
    role = "dev"
    spec = {"prefix": "official-development", "twins": 3, "template_pairs": 3, "qualified": 4,
            "publisher": 6, "study": "generated-exact-source", "protocol": pin("source"),
            "aggregate": None, "verifier": None}
    paths = {s: root / s for s in ("source_aggregate", "source_verifier", "rank_receipt", "rank_data", "selection",
                                  "token_receipt", "tokens", "owner_offsets", "owner_key", "output")}
    ids = [pin(f"row{i}") for i in range(3)]
    carrier = pin("fictional nonopened carrier")
    key = {"study": spec["study"], "protocol_sha256": spec["protocol"], "role": role,
           "carrier_sha256": carrier, "rows": [
               {"row": ids[i], "author_document_id": i, "family": twin.group,
                "gold": [{"hypothesis_id": "nda-1", "choice": "Entailment", "spans": list(twin.support_a)},
                         {"hypothesis_id": f"nda-{i+2}", "choice": "Entailment", "spans": list(twin.support_b)}]}
               for i, twin in enumerate(twins)]}
    key_pin = safe_file(paths["owner_key"], key)
    source = {"study": spec["study"], "protocol_sha256": spec["protocol"], "role": role, "status": "admitted",
              "selected_rows": 3, "required_rows": 3, "qualifying_components": 4,
              "publisher_role_documents": 6, "selected_distinct_template_pairs": 3,
              "carrier_sha256": carrier, "owner_key_sha256": key_pin,
              "development_components_joined_by_held_graph": 0,
              "selected_candidate_count_histogram": {"6": 3},
              "selected_support_union_count_histogram": {"2": 1, "4": 1, "5": 1}}
    spec["aggregate"] = safe_file(paths["source_aggregate"], source)
    verification = {"study": spec["study"], "protocol_sha256": spec["protocol"], "role": role, "rows": 3,
                    "aggregate_sha256": spec["aggregate"], "carrier_sha256": carrier,
                    "owner_key_sha256": key_pin, "independent_source_projection_exact": True}
    spec["verifier"] = safe_file(paths["source_verifier"], verification)
    token_offsets = {"study": grade.TOKEN_STUDY, "context_policy": grade.CONTEXT, "role": spec["prefix"], "docs": [
        {"row": row, "first_query_ordinal": i * 2, "query_count": 2, "spans": [None] * 6}
        for i, row in enumerate(ids)]}
    offset_sha = safe_file(paths["owner_offsets"], token_offsets)
    def tokens(n):
        return np.array([[101, 10, 20 + i, 102] for i in range(n)], dtype=np.int32).ravel()
    token_arrays = {"candidate_indptr": offsets, "candidate_reference": np.tile(np.arange(6, dtype=np.int32), 6),
                    "candidate_kind": np.zeros(36, dtype=np.uint8),
                    "candidate_sequence_indptr": np.arange(7, dtype=np.int64) * 4, "candidate_tokens": tokens(6),
                    "query_reference": np.array([0, 1, 0, 2, 0, 3], dtype=np.int32),
                    "query_sequence_indptr": np.arange(5, dtype=np.int64) * 4, "query_tokens": tokens(4)}
    token_sha = binary(paths["tokens"], token_arrays)
    token_receipt = {"study": grade.TOKEN_STUDY, "context_policy": grade.CONTEXT, "role": spec["prefix"],
                     "protocol_sha256": grade.TOKEN_PROTOCOL, "encoder_revision": grade.E5_REVISION,
                     "tokenizer_sha256": grade.E5_TOKENIZER, "long_input_policy_sha256": grade.E5_POLICY,
                     "source_safe_sha256": spec["aggregate"], "source_verifier_sha256": spec["verifier"],
                     "blind_input_sha256": carrier, "tokens_sha256": token_sha, "unique_query_tokens": 4,
                     "unique_passage_tokens": 6, "source_documents": 3, "questions": 6, "candidate_instances": 36,
                     "table_rows": 0, "gold_or_model_scores_opened": False, "no_truncation": True,
                     "owner_offset_geometry_sha256": offset_sha}
    token_receipt_pin = safe_file(paths["token_receipt"], token_receipt)
    stage_sha256 = pin("ranker-stage")
    selection = {"study": grade.RANK_STUDY, "protocol_sha256": grade.RANK_PROTOCOL, "stage_sha256": stage_sha256,
                 "device_type": "cpu", "native_development_or_test_opened": False,
                 "tuning_grid": [None] * 135,
                 "choices": {a: {"rate": .003, "age": 128} for a in metrics.FITTED},
                 "checkpoints": [a | {"filename": f'{a["arm"]}-{a["seed"]}.npz',
                                       "sha256": pin(f'state{a["arm"]}{a["seed"]}')}
                                 for a in metrics.ARMS[len(metrics.PLAIN):]]}
    selection_pin = safe_file(paths["selection"], selection)
    rank_arrays = {"scores": scores, "candidate_indptr": offsets, "ranked_ordinals": ranks}
    rank_sha = binary(paths["rank_data"], rank_arrays)
    receipt = {"study": grade.RANK_STUDY, "protocol_sha256": grade.RANK_PROTOCOL, "stage_sha256": stage_sha256,
               "role": spec["prefix"], "rows": 6, "candidates": 36, "source_safe_sha256": spec["aggregate"],
               "selection_sha256": selection_pin, "arms": metrics.ARMS, "ranking_sha256": rank_sha,
               "native_gold_opened": False, "device_type": "cpu", "rank_application_s": .125,
               "blind_artifacts": dict.fromkeys(grade.BLIND_FIELDS, pin("other artifacts")) | {
                   "token_receipt_sha256": token_receipt_pin, "tokens_sha256": token_sha,
                   "source_safe_sha256": spec["aggregate"], "blind_input_sha256": carrier}}
    receipt_pin = safe_file(paths["rank_receipt"], receipt)
    args = Namespace(**paths, role=role, stage_sha256=stage_sha256, selection_sha256=selection_pin,
                     rank_sha256=receipt_pin)
    read_doc = grade.read_doc
    observed = []

    def trace_read(path, *extra, **options):
        observed.append(path.name)
        return read_doc(path, *extra, **options)

    def expected_stop(run, message):
        observed.clear()
        try:
            run()
        except ValueError as exc:
            assert str(exc) == message, str(exc)
            assert "owner_key" not in observed
        else:
            raise AssertionError(message)

    with patch.dict(grade.SOURCE, {role: spec}), patch.object(grade, "read_doc", side_effect=trace_read):
        args_wrong = Namespace(**(vars(args) | {"rank_sha256": pin("incorrect rank digest")}))
        expected_stop(lambda: grade.owner(args_wrong), "input-digest-or-width")
        wrong = ranks.copy()
        wrong[metrics.roster_indices()["query_blind"][0], 0:2] = [1, 0]
        new_rank = root / "rank_wrong_ordinal"
        wrong_pin = binary(new_rank, rank_arrays | {"ranked_ordinals": wrong})
        new_receipt = root / "rank_resealed"
        reforged_receipt = receipt | {"ranking_sha256": wrong_pin}
        new_pin = safe_file(new_receipt, reforged_receipt)
        args_wrong = Namespace(**(vars(args) | {"rank_data": new_rank, "rank_receipt": new_receipt,
                                                 "rank_sha256": new_pin}))
        expected_stop(lambda: grade.owner(args_wrong), "sealed-rank-stable-replay")
        new_rank2 = root / "rank_wrong_signed_zero"
        signed = scores.copy()
        signed[metrics.roster_indices()["query_blind"][0], 6 + 4] = -0.
        wrong_pin2 = binary(new_rank2, rank_arrays | {"scores": signed})
        new_receipt2 = root / "rank_resealed_signed_zero"
        new_pin2 = safe_file(new_receipt2, receipt | {"ranking_sha256": wrong_pin2})
        args_wrong = Namespace(**(vars(args) | {"rank_data": new_rank2, "rank_receipt": new_receipt2,
                                                 "rank_sha256": new_pin2}))
        expected_stop(lambda: grade.owner(args_wrong), "query-blind-logits-not-bit-identical")
        new_tokens = root / "wrong_token_order"
        k = token_arrays["candidate_reference"].copy()
        k[6:8] = [1, 0]
        new_token_pin = binary(new_tokens, token_arrays | {"candidate_reference": k})
        new_token_receipt = root / "wrong_token_order_resealed"
        new_token_receipt_pin = safe_file(new_token_receipt, token_receipt | {"tokens_sha256": new_token_pin})
        new_receipt3 = root / "rank_resealed_wrong_tokens"
        new_pin3 = safe_file(new_receipt3, receipt | {"blind_artifacts": receipt["blind_artifacts"] | {
            "tokens_sha256": new_token_pin, "token_receipt_sha256": new_token_receipt_pin}})
        args_wrong = Namespace(**(vars(args) | {"tokens": new_tokens, "token_receipt": new_token_receipt,
                                                 "rank_receipt": new_receipt3, "rank_sha256": new_pin3}))
        expected_stop(lambda: grade.owner(args_wrong), "twin-exact-full-candidate-reference-order")
        observed.clear()
        safe_pin = grade.owner(args)
        assert observed == ["source_aggregate", "source_verifier", "rank_receipt", "selection",
                            "token_receipt", "owner_offsets", "owner_key"]
        result = json.loads(paths["output"].read_bytes())
        assert safe_pin == grade.digest(paths["output"].read_bytes())
        assert result["safe_aggregate_only"] and result["metrics"]["cohort"]["twins"] == 3
        assert all(x not in paths["output"].read_text() for x in ids + [t.group for t in twins])
        assert result["metrics"]["bootstrap"]["draws"] == 20_000

    def rejection(bad, expected):
        try:
            grade.verify_key(bad, spec, source, ids, offsets)
        except ValueError as exc:
            assert str(exc) == expected, str(exc)
        else:
            raise AssertionError(expected)

    swapped = deepcopy(key)
    swapped["rows"][0], swapped["rows"][1] = swapped["rows"][1], swapped["rows"][0]
    rejection(swapped, "owner-key-family-or-inventory-join")
    repeated = deepcopy(key)
    repeated["rows"][1]["family"] = repeated["rows"][0]["family"]
    rejection(repeated, "owner-key-family-or-inventory-join")
    nonexclusive = deepcopy(key)
    nonexclusive["rows"][1]["gold"][1]["spans"] = nonexclusive["rows"][1]["gold"][0]["spans"]
    rejection(nonexclusive, "exact-native-twin-exclusivity")
    bad_label = deepcopy(key)
    bad_label["rows"][0]["gold"][0]["choice"] = "Contradiction"
    rejection(bad_label, "owner-publisher-gold-ordinal")


def main():
    out = metrics_fixture()
    with tempfile.TemporaryDirectory(prefix="generated-contractnli-e430-") as t:
        custody_fixture(Path(t).resolve())
    result = {"study": grade.STUDY, "generated_only": True, "full_synthetic_owner_join": True,
              "pre_gold_rank_source_inventory_and_bitwise_negative_checks": True,
              "strict_comparison_exhaustive_microcases": 81,
              "fractional_average_precision_reference": True, "separate_fixed_and_crossed_intervals": True,
              "wrong_repeated_group_wrong_role_and_row_order_rejected": True,
              "blind_ranked_arms": len(metrics.ARMS), "endpoints": 6, "twins": 3,
              "strict_twin_count_true_and_hybrid": [out["twin"]["strict_exclusive_reversal"][a]["row_sums_by_seed"]
                                                    for a in ("true", "hybrid")]}
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
