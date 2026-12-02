"""Generated-only matched template learner and custody checks."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from contract_ranker_e430 import keys_from_sequences
from contract_stage_e430 import read_safe, save_selection
from e424_io import Stop, digest, encode, write_new
from e424_model import Panel, Schedule, stable_ranks, torch
from e426_model import cosine_logits
from fixture_e430 import make_panel
from model_e433 import (Head, diagnostic_rows, fit_direct, independent_gradient, score,
                        temperature_audit, template_indices)
from stage_e433 import checked_fit, runtime, score_release, seal_fit

CFG = Schedule(dimension=8, rank=2, seeds=(430013, 430031, 430043, 430057, 430069),
               rates=(.003, .01), ages=(2, 5), batch=3)
SOURCE_STAGE = digest(b"generated-e433-stage")


def rejects(call, reason):
    try:
        call()
    except Stop as e:
        assert str(e) == reason, str(e)
    else:
        raise AssertionError(f"missing stop {reason}")


def token_keys():
    rows = np.array([[101, 122, 115, tag, 102] for tag in (1001, 1002, 1003, 1004)], np.int32)
    formed = keys_from_sequences(rows.ravel(), np.arange(0, 21, 5, dtype=np.int64))
    expected = tuple(digest(v.astype("<i4").tobytes()) for v in rows)
    assert formed == expected and len(set(formed)) == 4
    return formed


def independent_stationarity(corpus, refs, weights, ridge):
    selected = diagnostic_rows(corpus, refs)
    observed = independent_gradient(corpus, refs, weights, selected, ridge)
    beta = torch.tensor(weights, dtype=torch.float64, requires_grad=True)
    chunks = []
    for ordinal in selected:
        lo, hi = corpus.offsets[ordinal:ordinal+2]
        features = torch.tensor(corpus.key_vectors[corpus.kref[lo:hi]], dtype=torch.float64)
        query = torch.tensor(corpus.query_vectors[corpus.qref[ordinal]], dtype=torch.float64)
        logits = 20. * (features @ (query + beta[refs[ordinal]]))
        chunks.append(torch.logsumexp(logits, 0) - logits[list(corpus.supports[ordinal])].mean())
    objective = torch.stack(chunks).mean() + (.5 * ridge) * beta.square().sum(dim=1).mean()
    objective.backward()
    assert abs(objective.item() - observed["objective_nats_plus_ridge"]) < 1e-12
    actual_norm = beta.grad.square().sum().sqrt().item()
    assert abs(actual_norm - observed["coefficient_gradient_frobenius"]) < 1e-12
    max_row = beta.grad.square().sum(dim=1).sqrt().max().item()
    assert abs(max_row - observed["max_template_gradient_l2"]) < 1e-12


def verify_template_math(corpus, keys, templates):
    random = np.random.default_rng(433239)
    u, v = (random.normal(size=(CFG.dimension, CFG.rank)) * .05 for _ in range(2))
    original = corpus.query_vectors.astype(float)
    effective = np.stack([v @ u.T @ original[keys.index(t)] for t in templates])
    refs = template_indices(corpus, keys, templates)
    for q, lo, hi, template in zip(corpus.qref, corpus.offsets[:-1], corpus.offsets[1:], refs, strict=True):
        k = corpus.key_vectors[corpus.kref[lo:hi]].astype(float)
        factorized = 20. * (k @ original[q] + (k @ v) @ (original[q] @ u))
        direct = 20. * (k @ original[q] + k @ effective[template])
        assert np.allclose(factorized, direct, rtol=1e-14, atol=1e-14)


def test(root, device):
    known1, known2, known3, unknown = token_keys()
    known = (known1, known2, known3)
    fit = (make_panel("fit", 0)[0], known, make_panel("fit", 0)[2])
    tune = (make_panel("tuning", 1)[0], known, make_panel("tuning", 1)[2])
    held = (make_panel("official-test", 2, False)[0], (known1, unknown, known3), make_panel("official-test", 2, False)[2])
    old_dir = root / "parent"
    parent_pin = save_selection(old_dir, fit, tune, SOURCE_STAGE, device, CFG)
    parent = read_safe(old_dir / "selection.safe.json", parent_pin)
    source = fit_direct(fit, tune, parent, CFG, device, template_count=3)
    rpt, table, states = source
    again, order, reload = fit_direct(fit, tune, parent, CFG, device, template_count=3)
    assert table == order and again["selected_ridge"] == rpt["selected_ridge"]
    assert len(rpt["tuning_grid"]) == 15
    assert all(np.array_equal(states[s].view(np.uint32), reload[s].view(np.uint32)) for s in CFG.seeds)
    assert all(a["selected_updates"] == parent["choices"]["true"]["age"] for a in rpt["matched_exposure"])
    assert all(a["parent_full_tape_sha256"] == b["update_tape_sha256"]
               for a, b in zip(rpt["matched_exposure"], parent["matched_exposure"], strict=True))
    check = template_indices(fit[0], fit[1], table)
    independent_stationarity(fit[0], check, states[CFG.seeds[0]], rpt["selected_ridge"])
    verify_template_math(fit[0], fit[1], table)

    stage = root / "direct"
    runtime_now = runtime(device)
    selection = seal_fit(stage, rpt, table, states, SOURCE_STAGE, parent_pin,
                         parent, fit[0], tune[0], runtime_now, 0., CFG)
    report, table_read, seal_state = checked_fit(stage, selection, SOURCE_STAGE, parent, parent_pin, CFG, 3)
    assert table == table_read and all(np.array_equal(states[s], seal_state[s]) for s in CFG.seeds)
    corpus, hkeys, _ = held
    art = {"blind_artifacts": corpus.pins, "candidates": corpus.scope.candidates}
    dst = root / "held"
    digest_rank = score_release(dst, SOURCE_STAGE, digest(b"synthetic parent rank safe"), parent_pin, selection,
                                report, table, seal_state, held, art, runtime_now, device, CFG)
    rank = read_safe(dst / "rank.safe.json", digest_rank)
    assert rank["unknown_query_rows"] == 2 and rank["unknown_distinct_token_templates"] == 1
    assert rank["native_gold_opened"] is False and rank["original_parent_score_arrays_opened"] is False
    with np.load(dst / "ranking.private.npz", allow_pickle=False) as archive:
        scores, ranks, offsets = (archive[k] for k in ("scores", "ranked_ordinals", "candidate_indptr"))
    assert scores.dtype == np.float64 and scores.shape == ranks.shape == (5, 48)
    ids = template_indices(corpus, hkeys, table)
    reference = cosine_logits(corpus)
    for i in np.flatnonzero(ids < 0):
        lo, hi = offsets[i:i+2]
        assert np.array_equal(scores[:, lo:hi], np.broadcast_to(reference[lo:hi], (5, hi - lo)))
    for j, seed in enumerate(CFG.seeds):
        original = stable_ranks(scores[j], offsets)
        assert np.array_equal(ranks[j], original)
        for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
            assert ranks[j, lo:hi].tolist() == sorted(range(hi - lo), key=lambda i: (-float(scores[j, lo+i]), i))
        check_score = score(Head(CFG.dimension, len(table), device, states[seed]), Panel(corpus, device), ids, CFG.batch)
        assert np.array_equal(check_score.view(np.uint64), scores[j].view(np.uint64))
    permutation = np.array([2, 0, 1])
    rearranged = replace(corpus, qref=np.argsort(permutation)[corpus.qref].astype(np.int32),
                         query_vectors=corpus.query_vectors[permutation])
    reordered_keys = tuple(hkeys[i] for i in permutation)
    new_ids = template_indices(rearranged, reordered_keys, table)
    assert np.array_equal(ids, new_ids)
    assert temperature_audit(corpus, ids, scores[0], False)["exact_rank_and_roundtrip"]
    rejects(lambda: score_release(root / "drift", SOURCE_STAGE, parent_pin, parent_pin, selection,
                                  report, table, states, held, {**art, "blind_artifacts": {}}, runtime_now, device, CFG),
            "e433-exact-parent-held-inventory")
    victim = stage / "checkpoints" / f"template_direct-{CFG.seeds[0]}.npz"
    with victim.open("ab") as stream:
        stream.write(b"tampered")
    rejects(lambda: checked_fit(stage, selection, SOURCE_STAGE, parent, parent_pin, CFG, 3), "artifact-hash-or-size")
    return {"study": "kam-e433-generated-qualification-v1", "generated_only": True, "device": device,
            "original_direct_factorization_identity": True, "seed_count": len(CFG.seeds),
            "same_e430_exposure_and_bit_exact_checkpoint_replay": True, "stable_rank_policy_independent_sort": True,
            "known_token_key_permutation_invariance": True, "exact_unseen_frozen_fp64_fallback": True,
            "fp64_gradient_replayed_by_autograd": True, "template_temperature_preserves_original_rank": True,
            "parent_inventory_and_checkpoint_tamper_stops": True, "no_native_inputs_opened": True}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    with TemporaryDirectory() as path:
        print(encode(test(Path(path).resolve(), args.device)).decode("ascii"), end="")
