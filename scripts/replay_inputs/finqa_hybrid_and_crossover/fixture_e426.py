"""Generated-only end-to-end E426 replay and independent numerical checks."""

from dataclasses import replace
from io import BytesIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from audit_e426 import (DENSE_KEYS, E424_PROTOCOL, E424_STAGE, E424_STUDY, RANK_ROWS, compare_ordinary,
                        compare_twins, diagnostics, release_inputs)
from blend_e426 import read_selection, seal_fit, seal_rank
from e424_features import (E419_DEV_TOKEN_STUDY, E419_ENCODE_STUDY, E419_LONG_POLICY, E419_REVISION,
                           E419_TOKENIZER, E419_TRAIN_TOKEN_STUDY, Scope, bundle)
from e424_io import Stop, digest, encode, write_new
from e426_data import read_lexical, read_score_arrays
from e426_model import LAMBDAS, Objective, constrained_optimum, cosine_logits, design, stable_ranking
from export_finqa_role_labels import LABEL_STUDY

STAGE = digest(b"generated-stage-only")
DIMENSION = 4
FEATURE = np.eye(DIMENSION, dtype=np.float32)


def npz(path, **data):
    buffer = BytesIO()
    np.savez(buffer, **data)
    return write_new(path, buffer.getvalue())


def role(root, name, rows, *, labelled=True):
    numeric, lexical = root / f"{name}-numeric", root / f"{name}-lexical"
    numeric.mkdir(mode=0o700)
    lexical.mkdir(mode=0o700)
    source, wire = digest(b"dev-source" if not labelled else b"train-source"), digest(name.encode())
    support_pin = digest(b"upstream-generated-role")
    choices, kinds, offsets, bm, labels = [], [], [0], [], []
    for i in range(rows):
        refs = [0, 1, 2, 3] if i % 2 == 0 else [0, 1, 2, 3, 2]
        ordinal_gold = [2] if i % 2 == 0 else [3]
        if labelled and i % 3 == 0:
            ordinal_gold = [1, 2]
        choices.extend(refs)
        kinds.extend([int(ref >= 2) for ref in refs])
        offsets.append(len(choices))
        bm.extend([float(3 if j in ordinal_gold else 0) for j in range(len(refs))])
        labels.append({"ordinal": i, "component": digest(f"{name}:{i // 2}".encode()),
                       "support_ordinals": ordinal_gold})
    offsets = np.array(offsets, np.int64)
    kinds = np.array(kinds, np.uint8)
    bm = np.array(bm, np.float64)
    scope = Scope(name, source, wire, rows, rows // 2 if labelled else None, support_pin if labelled else None,
                  dimension=DIMENSION, candidates=len(choices))
    tokens = npz(numeric / "tokens.private.npz",
                 query_sequence_indptr=np.array([0, 5, 10], np.int64),
                 query_tokens=np.array([[101, 123, 1024, j, 102] for j in (1100, 1101)], np.int32).ravel(),
                 query_reference=np.arange(rows, dtype=np.int32) % 2,
                 candidate_sequence_indptr=np.arange(0, 25, 5, dtype=np.int64),
                 candidate_tokens=np.array([[101, 124, 1024, j, 102] for j in range(1100, 1104)], np.int32).ravel(),
                 candidate_reference=np.array(choices, np.int32), candidate_kind=kinds, candidate_indptr=offsets)
    feats = npz(numeric / "features.private.npz", query=FEATURE[:2], passage=FEATURE)
    token_pin = write_new(numeric / "token-receipt.safe.json", encode({
        "study": E419_TRAIN_TOKEN_STUDY if labelled else E419_DEV_TOKEN_STUDY,
        "role": scope.role, "source_safe_sha256": source, "blind_input_sha256": wire,
        "questions": rows, "candidate_instances": len(choices),
        "unique_query_tokens": 2, "unique_passage_tokens": 4, "query_unique_token_total": 10,
        "passage_unique_token_total": 20, "long_query_sequences": 0, "long_passage_sequences": 0,
        "table_rows": int(kinds.sum()), "encoder_revision": E419_REVISION, "tokenizer_sha256": E419_TOKENIZER,
        "long_input_policy_sha256": E419_LONG_POLICY, "no_truncation": True,
        "gold_or_model_scores_opened": False, "tokens_sha256": tokens,
    }))
    feature_pin = write_new(numeric / "encoding.safe.json", encode({
        "study": E419_ENCODE_STUDY, "role": scope.role, "source_receipt_sha256": token_pin,
        "encoder_revision": E419_REVISION, "input_token_sha256": tokens, "features_sha256": feats,
        "dtype": "FP32", "dimension": DIMENSION, "native_ranked_or_any_labels_opened": False,
        "query": {"logical_sequences": 2}, "passage": {"logical_sequences": 4}, "canary": {
            "same_shape_repeat_exact": True, "duplicate_exact": True,
            "padding_max_abs": 0., "different_input_delta": .2},
    }))
    label_pin = None
    if labelled:
        ids = write_new(numeric / "role-labels.private.jsonl", b"".join(map(encode, labels)))
        label_pin = write_new(numeric / "owner-labels.safe.json", encode({
            "study": LABEL_STUDY, "role": scope.role, "source_safe_sha256": scope.source,
            "blind_input_sha256": scope.wire, "upstream_support_sha256": scope.support,
            "labels_sha256": ids, "questions": rows, "components": rows // 2,
            "safe_support_ordinals_only": True, "author_id_or_execution_answer_exported": False,
        }))
    lexical_npz = npz(lexical / "lexical-rank.private.npz", scores=bm[None],
                      ranked_ordinals=stable_ranking(bm[None], offsets), candidate_indptr=offsets)
    draft = {"study": "e424-finqa-bm25-blind-v1", "source_safe_sha256": source, "blind_wire_sha256": wire,
             "rank_sha256": lexical_npz, "candidate_instances": len(bm), "questions": rows, "gold_opened": False,
             "implementation_sha256": digest(b"generated-exact-lexical-rule"), "ranking_wall_s": 0.}
    if labelled:
        draft["role"] = scope.role
    lexical_pin = write_new(lexical / "lexical.safe.json", encode(draft))
    panel = bundle(numeric, scope, token_pin, feature_pin, label_pin)
    lexical_values, lexical_binding = read_lexical(lexical, lexical_pin, panel)
    return (panel, lexical_values, lexical_binding), (numeric, lexical, lexical_pin)


def expected_stop(function, message):
    try:
        function()
    except Stop as error:
        assert str(error) == message, str(error)
    else:
        raise AssertionError(f"unexpected accept for {message}")


def independent_derivatives(panel, lexical):
    x = design(panel, lexical)
    theta = np.array([.21, .7, -.5])
    target = Objective(x, panel.offsets, panel.supports, .01)
    value, grad, hessian = target.evaluate(theta, derivatives=True)
    direction = np.array([.3, .6, -.8])
    du = 1e-5
    plus, g_plus, _ = target.evaluate(theta + du * direction, derivatives=True)
    minus, g_minus, _ = target.evaluate(theta - du * direction, derivatives=True)
    assert abs((plus - minus) / (2 * du) - grad @ direction) < 1e-7
    assert np.max(abs((g_plus - g_minus) / (2 * du) - hessian @ direction)) < 1e-7
    assert np.linalg.eigvalsh(hessian).min() >= .02 - 1e-13
    for penalty in LAMBDAS:
        optimum, stats = constrained_optimum(x, panel.offsets, panel.supports, penalty)
        obj = Objective(x, panel.offsets, panel.supports, penalty)
        optimum_value = obj.evaluate(optimum, derivatives=False)
        for eps in product((-.001, 0., .001), repeat=3):
            candidate = np.asarray(eps) + optimum
            if min(candidate[:2]) >= 0:
                assert obj.evaluate(candidate, derivatives=False) >= optimum_value - 1e-12
        assert stats["projected_gradient_inf"] < 2e-8
    return value


def generated_crossover():
    gold = [{0, 1}, {0, 2}, {0, 1}, {0, 2}]
    offsets = np.arange(0, 21, 5, dtype=np.int64)
    groups = (0, 0, 1, 1)
    pairs = ((0, 1), (2, 3))
    trained = np.array([[5., 4., -1., 3., 2.], [5., -1., 4., 3., 2.]] * 2).ravel()
    baseline = np.full(20, 2., dtype=np.float64)
    scores = np.stack([baseline] + [trained] * 5)
    prior = np.full((5, 20), 2., dtype=np.float32)
    epsilon = np.full((6, 4), .01, dtype=np.float64)
    ordinary = compare_ordinary(scores, offsets, epsilon, gold, groups, draws=100)
    twin = compare_twins(scores, offsets, epsilon, gold, groups, pairs, prior, draws=100)
    assert ordinary["true_minus_blend"]["complete_at_3"]["point_pp"] == 0.
    assert twin["true_minus_blend"]["crossover_complete_at_3"]["point_pp"] == 100.
    assert twin["true_minus_blend"]["strict_exclusive_order"]["point_pp"] == 100.
    _, lo, hi, _ = diagnostics(trained[:5], trained[5:10], *gold[:2], .01, .01, np.arange(5))
    assert (lo == hi).all()
    # Signed zero is a bitwise mismatch even when numeric equality holds.
    prior[0, :10] = 0.
    prior[0, 0] = -0.
    expected_stop(lambda: compare_twins(scores, offsets, epsilon, gold, groups, pairs, prior, draws=100),
                  "e426-query-blind-repeated-address-score")
    return twin["true_minus_blend"]["crossover_complete_at_3"]["point_pp"]


def archive_replay(root, blind, selection, blend_pin):
    saved, ranked = root / "e424-selection", root / "e424-rank"
    saved.mkdir(mode=0o700)
    ranked.mkdir(mode=0o700)
    (saved / "checkpoints").mkdir(mode=0o700)
    states = []
    for arm, seed in RANK_ROWS[1:]:
        name = f"{arm}-{seed}.npz"
        if arm == "true":
            state_pin = npz(saved / "checkpoints" / name, u=np.zeros((DIMENSION, 16), np.float32),
                            v=np.zeros((DIMENSION, 16), np.float32))
        else:
            state_pin = digest(b"irrelevant-generated-state")
        states.append({"arm": arm, "seed": seed, "filename": name, "state_sha256": state_pin})
    old = {"study": E424_STUDY, "protocol_sha256": E424_PROTOCOL, "stage_sha256": E424_STAGE}
    fit_pins = {role: {k: selection[role][k] for k in DENSE_KEYS | {"owner_label_receipt_sha256"}}
                for role in ("fit", "tuning")}
    selection_pin = write_new(saved / "selection.safe.json", encode(
        {**old, **fit_pins, "native_dev_opened": False, "checkpoints": states}))
    panel = blind[0]
    values = np.broadcast_to(cosine_logits(panel).astype(np.float32),
                             (len(RANK_ROWS), panel.offsets[-1])).copy()
    rank_pin = npz(ranked / "ranking.private.npz", scores=values,
                   ranked_ordinals=stable_ranking(values, panel.offsets), candidate_indptr=panel.offsets)
    dev_pins = {key: panel.pins[key] for key in DENSE_KEYS}
    e424_rank = write_new(ranked / "rank.safe.json", encode({
        **old, **dev_pins, "selection_sha256": selection_pin, "native_gold_opened": False,
        "rows": panel.scope.questions, "candidates": len(values[0]), "ranking_sha256": rank_pin,
        "arms": [{"arm": a, "seed": s} for a, s in RANK_ROWS],
    }))
    args = SimpleNamespace(blend_rank_dir=root / "rank", blend_rank_sha256=blend_pin,
                           e424_rank_dir=ranked, e424_rank_sha256=e424_rank,
                           e424_selection_dir=saved, e424_selection_sha256=selection_pin,
                           selection_sha256=digest((root / "selection" / "selection.safe.json").read_bytes()))
    _, legacy, models = release_inputs(args, panel, selection, blind[2], STAGE)
    assert np.array_equal(legacy, values) and len(models) == 5
    assert np.array_equal(cosine_logits(panel, models[0]), values[1])
    args.e424_selection_sha256 = "a" * 64
    expected_stop(lambda: release_inputs(args, panel, selection, blind[2], STAGE), "artifact-hash-or-size")


def check(root):
    fit, _ = role(root, "fit", 18)
    tune, _ = role(root, "tuning", 8)
    blind, inputs = role(root, "official-development", 6, labelled=False)
    trial = independent_derivatives(*fit[:2])
    assert np.isfinite(trial)
    assert np.array_equal(cosine_logits(blind[0])[:4], [20., 0., 0., 0.])
    sealed = seal_fit(root / "selection", STAGE, fit, tune)
    selection_path = root / "selection" / "selection.safe.json"
    selection = read_selection(selection_path, sealed, STAGE, fit[0].scope, tune[0].scope)
    assert selection["selected"]["complete_at_3"] == 1.
    assert sealed == seal_fit(root / "selection-replay", STAGE, fit, tune)
    score_pin = seal_rank(root / "rank", STAGE, sealed, selection, blind)
    assert score_pin == seal_rank(root / "rank-replay", STAGE, sealed, selection, blind)
    archive_replay(root, blind, selection, score_pin)
    rank = root / "rank" / "ranking.private.npz"
    scores, offsets, _ = read_score_arrays(rank, digest(rank.read_bytes()), 1, np.float64, 6, 27)
    assert scores.shape == (1, 27) and np.array_equal(offsets, blind[0].offsets)
    expected_stop(lambda: read_selection(selection_path, "a" * 64, STAGE, fit[0].scope, tune[0].scope),
                  "artifact-hash-or-size")
    expected_stop(lambda: read_lexical(inputs[1], inputs[2], fit[0]), "e426-lexical-role-or-receipt")
    altered = (replace(tune[0], groups=(fit[0].groups[0], *tune[0].groups[1:])), tune[1], tune[2])
    expected_stop(lambda: seal_fit(root / "overlap", STAGE, fit, altered), "e426-train-component-intersection")
    expected_stop(lambda: seal_rank(root / "labelled", STAGE, sealed, selection, fit), "e426-nonblind-scoring-role")
    return {"study": "kam-finqa-generated-e426-v1", "native_data_opened": False,
            "two_run_selection_and_rank_bytes_exact": True, "data_role_and_seal_negative_fixtures": True,
            "independent_nll_gradient_and_hessian_checks": True, "finite_local_optimality_checks": True,
            "typed_frozen_cosine_independently_checked": True, "ordinary_twin_crossover_separation": True,
            "query_blind_bitwise_negative": True, "e424_archived_parent_and_state_seal_replay": True,
            "generated_crossover_delta_pp": generated_crossover()}


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        print(encode(check(Path(temp).resolve())).decode("ascii"), end="")
