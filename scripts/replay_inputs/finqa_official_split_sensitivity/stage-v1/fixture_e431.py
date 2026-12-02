"""Generated-only E431 restricted ingress, immutable ranking and cohort fixtures."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from e424_io import Stop, digest, encode, write_new
from e424_model import REGISTERED
from e424_stage import PROTOCOL as E424_PROTOCOL, STUDY as E424_STUDY, zip_arrays
from e426_model import stable_ranking
from e428_driver import BACKGROUND, BASE, TWIN, runtime
from e431_io import (E424_STAGE, LEX_STUDY, TOK_STUDY, axes, read_json, test_bundle, test_lexical)
from fixture_e424 import role
import grade_e431 as owner
import rank_e431 as ranking


def rejects(call, reason):
    try:
        call()
    except Stop as error:
        assert str(error) == reason, str(error)
    else:
        raise AssertionError(f"expected stop {reason}")


def generated_blind(root):
    args, _ = role(root / "test", "official-development", 12)
    path, old_scope, token_pin, feature_pin, _ = args
    source = digest(b"synthetic-e431-source")
    blind = digest(b"synthetic-e431-blind-wire")
    token = read_json(path / "token-receipt.safe.json", token_pin)
    feature = read_json(path / "encoding.safe.json", feature_pin)
    token.update(study=TOK_STUDY, role="official-test", source_safe_sha256=source, blind_input_sha256=blind)
    raw = encode(token)
    token_pin = digest(raw)
    (path / "token-receipt.safe.json").write_bytes(raw)
    feature.update(role="official-test", source_receipt_sha256=token_pin)
    raw = encode(feature)
    feature_pin = digest(raw)
    (path / "encoding.safe.json").write_bytes(raw)
    scope = replace(old_scope, role="official-test", source=source, wire=blind, candidates=token["candidate_instances"])
    panel = test_bundle(path, feature_pin, scope, token_pin)
    lexical = root / "lexical"
    lexical.mkdir(mode=0o700)
    bm = np.linspace(0., 20., scope.candidates, dtype=np.float64)[None]
    path_npz = write_new(lexical / "lexical-rank.private.npz", zip_arrays(
        {"scores": bm, "ranked_ordinals": stable_ranking(bm, panel.offsets), "candidate_indptr": panel.offsets}))
    lexical_pin = write_new(lexical / "lexical.safe.json", encode({
        "study": LEX_STUDY, "role": scope.role, "source_safe_sha256": source, "blind_wire_sha256": blind,
        "rank_sha256": path_npz, "candidate_instances": scope.candidates, "questions": scope.questions,
        "gold_opened": False, "implementation_sha256": digest(b"bare BM25 math"), "ranking_wall_s": 0.}))
    lexical_values, bind = test_lexical(lexical, panel, lexical_pin)
    assert np.array_equal(bm[0], lexical_values)
    extra = path / "owner-grade-key.jsonl"
    write_new(extra, b"generated prohibited owner input")
    rejects(lambda: test_bundle(path, feature_pin, scope, token_pin), "e431-private-directory-roster")
    extra.unlink()
    return panel, lexical_values, bind


def generated_states(root, cfg):
    p = root / "selected-e424"
    p.mkdir(mode=0o700)
    d = p / "checkpoints"
    d.mkdir(mode=0o700)
    rng = np.random.default_rng(431411)
    checked, expected = [], {}
    for seed in cfg.seeds:
        u = rng.standard_normal((cfg.dimension, cfg.rank)).astype(np.float32) / 10.
        v = rng.standard_normal((cfg.dimension, cfg.rank)).astype(np.float32) / 10.
        expected[seed] = {"u": u, "v": v}
        name = f"true-{seed}.npz"
        value = write_new(d / name, zip_arrays(expected[seed]))
        checked.append({"arm": "true", "seed": seed, "filename": name, "state_sha256": value})
    seal_pin = write_new(p / "selection.safe.json", encode({
        "study": E424_STUDY, "protocol_sha256": E424_PROTOCOL, "stage_sha256": E424_STAGE,
        "native_dev_opened": False, "checkpoints": checked}))
    _, held = ranking.e424_true(p, cfg, selection_pin=seal_pin)
    assert len(list(d.iterdir())) == 5
    assert all(np.array_equal(held[s]["u"], expected[s]["u"]) for s in cfg.seeds)
    followup = {(arm, seed): {"u": expected[seed]["u"].copy(), "v": expected[seed]["v"].copy()}
                for arm in (BASE, TWIN, BACKGROUND) for seed in cfg.seeds}
    followup[TWIN, cfg.seeds[0]]["v"] *= np.float32(1.1)
    followup[BACKGROUND, cfg.seeds[0]]["v"] *= np.float32(.8)
    return held, followup


def exact_blind_fixture(root):
    panel, lexical, lex_pins = generated_blind(root)
    cfg = replace(REGISTERED, dimension=panel.scope.dimension, rank=4)
    old, new = generated_states(root, cfg)
    chosen = [.15, 8., .4]
    score, rank = ranking.form_scores(panel, lexical, chosen, old, new, cfg, "cpu")
    owner.check_numeric_replay(score, rank)
    stage = digest(b"generated-stage")
    current = {**runtime("cpu"), "score_mode": "portable_cpu_same_fixed_ranker", "batches": 32,
               "cross_device_bit_equivalence_claimed": False, "scoring_wall_s": 0.}
    location = root / "rank"
    seal = ranking.seal_rank(location, stage, panel, lex_pins, score, rank, current)
    other, other_rank = ranking.form_scores(panel, lexical, chosen, old, new, cfg, "cpu")
    assert seal == ranking.seal_rank(root / "again", stage, panel, lex_pins, other, other_rank, current)
    with patch.multiple(owner, SCOPE=panel.scope, SOURCE=panel.scope.source, WIRE=panel.scope.wire,
                        TOKEN=panel.pins["token_receipt_sha256"], LEXICAL=lex_pins["lexical_receipt_sha256"]):
        (verified, ordinals, offsets), receipt = owner.load_rank(location, seal, panel.pins["encoding_receipt_sha256"], stage)
    assert np.array_equal(verified, other) and np.array_equal(ordinals, other_rank)
    assert np.array_equal(offsets, panel.offsets)
    assert len(receipt["arms"]) == 23 and receipt["native_gold_opened"] is False
    assert np.array_equal(verified[1], lexical)
    altered = {k: {name: value.copy() for name, value in weights.items()} for k, weights in new.items()}
    first = altered[BASE, cfg.seeds[0]]["u"]
    first[0, 0] = np.nextafter(first[0, 0], np.float32(1.))
    rejects(lambda: ranking.form_scores(panel, lexical, chosen, old, altered, cfg, "cpu"),
            "e431-e428-nll-state-bitwise-parent-parity")
    mixed = replace(panel, supports=tuple((0,) for _ in range(panel.scope.questions)))
    rejects(lambda: ranking.form_scores(mixed, lexical, chosen, old, new, cfg, "cpu"), "e431-label-blind-test-only")
    tampered = verified.copy()
    tampered[8, 0] = np.nextafter(tampered[8, 0], 1.)
    rejects(lambda: owner.check_numeric_replay(tampered, ordinals), "e431-owner-whole-score-ancestral-replay")

    args = SimpleNamespace(stage_sha256=stage, e424_selection_dir=None, e428_selection_dir=None)
    with patch.object(ranking, "verify_stage"), patch.object(ranking, "verify_driver"), patch.object(
        ranking, "blend_lock"
    ), patch.object(ranking, "e424_true", return_value=(None, old)), patch.object(
        ranking, "read_fit", side_effect=Stop("e428-selection-not-admitted")
    ), patch.object(ranking, "test_bundle", side_effect=AssertionError("test was opened before E428 selected seal")):
        rejects(lambda: ranking.run(args), "e428-selection-not-admitted")
    return len(receipt["arms"])


def cohort_fixture():
    local_n = 12
    offsets = np.arange(0, 5 * (local_n + 1), 5, dtype=np.int64)
    pin = digest(b"generated test carrier")
    groups = list(np.repeat(np.arange(local_n // 2), 2).astype(int))
    groups = [int(x) for x in groups]
    full_pairs = [[i, i + 1] for i in range(0, local_n - 2, 2)]
    unseen_pairs = full_pairs[:2]
    unseen = [0, 1, 2, 3]
    memberships = {"blind_wire_sha256": pin,
                   "origin_component_by_test_ordinal": groups, "original_test_ordinals_stricter": [0, 1],
                   "original_test_ordinals_for_primary": unseen, "unseen_structural_twins_original_ordinals": unseen_pairs}
    index = []
    for i, g in enumerate(groups):
        parent = f"Generated/2100/page_{g}.pdf"
        index.append({"ordinal": i, "author_id": f"{parent}-{i}", "company": "Generated", "report": "Generated/2100",
                      "page": parent, "component": g, "candidate_ids": [f"text_{j}" for j in range(5)],
                      "candidate_pool_sha256": digest(parent.encode()), "normalized_candidate_pool_sha256": pin,
                      "normalized_question_sha256": digest(str(i).encode())})
    address = {"blind_wire_sha256": pin, "structural_twin_ordinal_pairs": full_pairs,
               "rows": [{"ordinal": i, "support_ordinals": [0, 1 + i % 2] if i != 11 else list(range(5))}
                        for i in range(local_n)]}
    checked = owner.inspect_targets(address, index, memberships, offsets, native=False)
    scores = []
    for arm, _ in axes():
        values = [[5., 4., 4., 3., 2.]] * local_n
        if arm == "e428_genuine":
            values = [[5., 4., -2., 3., 2.], [5., -2., 4., 3., 2.]] * 2 + values[4:]
        scores.append(np.asarray(values).ravel())
    scores = np.stack(scores)
    ranks = stable_ranking(scores, offsets)
    derived = owner.score_cohorts(scores, ranks, offsets, *checked, draws=100)
    assert derived["full"]["questions"] == 12 and derived["unseen"]["questions"] == 4
    assert derived["full"]["three_slot_support_unreachable_questions"] == 1
    assert derived["unseen"]["three_slot_support_unreachable_questions"] == 0
    assert derived["full"]["exact_twin_exclusive_endpoint_ties_by_seed"]["e428_nll"] == [5] * 5
    assert derived["unseen"]["exact_twin_exclusive_endpoint_ties_by_seed"]["e428_nll"] == [2] * 5
    metric, contrast = "twin_strict_exclusive", "e428_genuine_minus_e428_nll"
    assert derived["full"]["twins"]["paired_descriptive"][metric][contrast]["point_pp"] == 40.
    assert derived["unseen"]["twins"]["paired_descriptive"][metric][contrast]["point_pp"] == 100.
    invalid = dict(memberships, original_test_ordinals_for_primary=[0, 1, 3])
    rejects(lambda: owner.inspect_targets(address, index, invalid, offsets, native=False),
            "e431-frozen-closed-exposure-components")
    return derived


def main(root):
    arms = exact_blind_fixture(root)
    cohort_fixture()
    return {"study": "kam-e431-generated-qualification-v1", "scope": "generated-only",
            "selected_only_and_original_full_release_rank_arms": arms,
            "test_only_label_blind_abi_and_no_key_guard": True, "selected_seal_stop_precedes_test_ingress": True,
            "restricted_five_e424_checkpoint_ingress": True, "portable_cpu_same_run_baseline_bits": True,
            "tampered_state_and_whole_score_vector_rejected": True,
            "blind_owner_round_trip_and_same_device_byte_replay": True,
            "unchanged_whole_pools_and_independent_original_subsets": True,
            "source_exposure_overlap_failure_preserved_by_protocol": True,
            "generated_full_vs_unseen_strict_differences": True, "native_rows_or_states_opened": False}


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        print(encode(main(Path(temp).resolve())).decode("ascii"), end="")
