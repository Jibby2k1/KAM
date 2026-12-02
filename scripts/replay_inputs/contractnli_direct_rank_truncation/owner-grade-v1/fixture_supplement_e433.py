"""Generated owner join, clustered intervals and pre-key score contract attacks."""

from fractions import Fraction
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from e424_io import digest, encode, stable_json, write_new
import grade_e430 as orig
import metrics_e430 as parent
from metrics_supplement_e433 import PairClusters
import supplement_e433 as stage

BINDING = digest(b"all fields generated")
W = 6
N = 4


def write_npz(path, **arrays):
    r = BytesIO()
    np.savez(r, **arrays)
    return write_new(path, r.getvalue())


def q_array(seq):
    queries = np.array([[101, 111, 1999, 5000 + i, 102] for i in seq], np.int32)
    keys = np.array([[101, 111, 1998, 6000 + i, 102] for i in range(W)], np.int32)
    return {"query_tokens": queries.ravel(), "query_sequence_indptr": np.arange(0, 5*len(seq)+1, 5, dtype=np.int64),
            "query_reference": np.arange(len(seq), dtype=np.int32),
            "candidate_sequence_indptr": np.arange(0, 5*W+1, 5, dtype=np.int64), "candidate_tokens": keys.ravel(),
            "candidate_reference": np.tile(np.arange(W, dtype=np.int32), len(seq)),
            "candidate_kind": np.zeros(len(seq)*W, dtype=np.uint8),
            "candidate_indptr": np.arange(0, len(seq)*W+1, W, dtype=np.int64)}


def make_source(root):
    fixture = []
    pair_names = [["nda-1", "nda-2"], ["nda-1", "nda-2"], ["nda-1", "nda-3"], ["nda-2", "nda-3"]]
    for row, observed in enumerate(pair_names):
        fixture.append({"row": digest(encode(["source", row])), "author_document_id": row,
                        "family": digest(encode(["family", row])),
                        "gold": [{"hypothesis_id": h, "choice": "Entailment", "spans": [side, side+2]}
                                 for side, h in enumerate(observed)]})
    spec = {"prefix": "official-test", "twins": N, "template_pairs": 3, "qualified": 17,
            "publisher": 20, "study": "generated-custodied-test", "protocol": BINDING}
    key = {"study": spec["study"], "role": "test", "protocol_sha256": BINDING, "carrier_sha256": BINDING,
           "rows": fixture}
    key_sha = write_new(root / "owner-key.json", encode(key))
    source = {"study": spec["study"], "role": "test", "protocol_sha256": BINDING, "status": "admitted",
              "carrier_sha256": BINDING, "owner_key_sha256": key_sha, "selected_rows": N, "required_rows": N,
              "qualifying_components": spec["qualified"], "publisher_role_documents": spec["publisher"],
              "selected_distinct_template_pairs": 3, "development_components_joined_by_held_graph": 0,
              "selected_candidate_count_histogram": {"6": N}, "selected_support_union_count_histogram": {"4": N}}
    spec["aggregate"] = write_new(root / "source.json", encode(source))
    verifier = {"study": spec["study"], "protocol_sha256": BINDING, "role": "test", "rows": N,
                "aggregate_sha256": spec["aggregate"], "carrier_sha256": BINDING, "owner_key_sha256": key_sha,
                "independent_source_projection_exact": True}
    spec["verifier"] = write_new(root / "verifier.json", encode(verifier))
    meta = {"study": orig.TOKEN_STUDY, "context_policy": orig.CONTEXT, "role": "official-test",
            "docs": [{"row": data["row"], "first_query_ordinal": 2*j, "query_count": 2, "spans": [0]*W}
                     for j, data in enumerate(fixture)]}
    meta_pin = write_new(root / "offsets.json", encode(meta))
    return spec, source, key, meta_pin


def make_tokens(root, spec, meta_pin):
    fit = q_array(range(17))
    fit_pin = write_npz(root / "fit.npz", **fit)
    held = q_array((0, 1, 17))
    held["query_reference"] = np.array([0, 1, 0, 1, 0, 2, 1, 2], np.int32)
    held["candidate_reference"] = np.tile(np.arange(W, dtype=np.int32), 2*N)
    held["candidate_kind"] = np.zeros(2*N*W, dtype=np.uint8)
    held["candidate_indptr"] = np.arange(0, 2*N*W+1, W, dtype=np.int64)
    held_pin = write_npz(root / "held.npz", **held)
    common = {"study": orig.TOKEN_STUDY, "protocol_sha256": orig.TOKEN_PROTOCOL, "context_policy": orig.CONTEXT,
              "encoder_revision": orig.E5_REVISION, "tokenizer_sha256": orig.E5_TOKENIZER,
              "long_input_policy_sha256": orig.E5_POLICY, "no_truncation": True, "gold_or_model_scores_opened": False,
              "blind_input_sha256": BINDING,
              "table_rows": 0}
    train_receipt = {**common, "role": "fit", "questions": 17, "unique_query_tokens": 17,
                     "query_unique_token_total": 85, "tokens_sha256": fit_pin, "source_safe_sha256": BINDING}
    train_receipt_pin = write_new(root / "fit-token.json", encode(train_receipt))
    held_receipt = {**common, "role": spec["prefix"], "questions": 2*N, "candidate_instances": 2*N*W,
                    "source_documents": N, "unique_query_tokens": 3, "unique_passage_tokens": W,
                    "query_unique_token_total": 15, "tokens_sha256": held_pin,
                    "source_safe_sha256": spec["aggregate"], "source_verifier_sha256": spec["verifier"],
                    "owner_offset_geometry_sha256": meta_pin}
    token_receipt_pin = write_new(root / "held-token.json", encode(held_receipt))
    keys, _ = stage.template_keys((root / "fit.npz").read_bytes(), train_receipt)
    _, row = stage.template_keys((root / "held.npz").read_bytes(), held_receipt)
    return train_receipt_pin, fit_pin, token_receipt_pin, held_pin, tuple(sorted(keys)), row, held["candidate_indptr"]


def make_seals(root, parent_tokens, templates):
    fit_token_receipt, fit_npz, _, _, _, _, _ = parent_tokens
    fit = {"token_receipt_sha256": fit_token_receipt, "tokens_sha256": fit_npz, "source_safe_sha256": BINDING,
           "blind_input_sha256": BINDING}
    exposure = [{"seed": s, "update_tape_sha256": BINDING, "updates": 256, "queries_exposed": 222}
                for s in parent.SEEDS]
    earlier = {"study": orig.RANK_STUDY, "protocol_sha256": orig.RANK_PROTOCOL, "stage_sha256": stage.PARENT_STAGE,
               "native_development_or_test_opened": False, "device_type": "cpu", "fit": fit, "tuning": {},
               "choices": {m: {"rate": .003, "age": 128} for m in ("true", "permuted")}, "matched_exposure": exposure,
               "tuning_grid": [None]*135,
               "checkpoints": [{**m, "filename": f'{m["arm"]}-{m["seed"]}.npz', "sha256": BINDING}
                               for m in parent.ARMS[len(parent.PLAIN):]]}
    earlier_pin = write_new(root / "e430-selection.json", encode(earlier))
    direct = root / "direct-fit"
    direct.mkdir(mode=0o700)
    states = []
    d = direct / "checkpoints"
    d.mkdir(mode=0o700)
    for seed in parent.SEEDS:
        name = f"template_direct-{seed}.npz"
        h = write_npz(d / name, beta=np.zeros((17,384), np.float32))
        states.append({"arm": "template_direct", "seed": seed, "filename": name, "sha256": h})
    table = np.stack([np.frombuffer(bytes.fromhex(k), np.uint8) for k in templates])
    template_sha = write_npz(direct / "template-keys.private.npz", template_sha256_bytes=table)
    values = {"map": .5, "complete3": .3, "complete5": .5, "recall3": .4, "recall5": .6,
              "positive_nll": 1.2, "selected_fit_wall_s": 0., "full_fit_wall_s": 1.}
    tuning = [dict(values, ridge=r, seed=s) for r in stage.RIDGES for s in parent.SEEDS]
    runtime = {"device_type": "cpu", "numpy_version": np.__version__, "torch_version": "fixture",
               "cuda_version": None, "device_name": None}
    selection = {"study": stage.DIRECT_STUDY, "protocol_sha256": stage.DIRECT_PROTOCOL,
                 "stage_sha256": stage.DIRECT_STAGE, "parent_e430_stage_sha256": stage.PARENT_STAGE,
                 "parent_e430_selection_sha256": earlier_pin, "fit": fit, "tuning": {}, "runtime": runtime,
                 "template_private_sha256": template_sha, "checkpoints": states, "application_s": 2.,
                 "e430_parent_total_suite_fitting_s": 1., "held_inputs_or_grades_opened": False,
                 "selected_ridge": .1, "rate": .003, "age": 128, "templates": 17, "dimension": 384,
                 "trained_scalars": 6528, "template_set_sha256": digest(encode(templates)),
                 "matched_exposure": [{"seed": s, "parent_full_tape_sha256": BINDING, "updates_executed_per_trial":256,
                                       "query_exposures_executed_per_trial": 222, "selected_updates": 128,
                                       "selected_tape_sha256": BINDING} for s in parent.SEEDS],
                 "tuning_grid": tuning, "fit_tune_feature_displacement": {},
                 "selected_bounded_independent_gradient": [{"seed":s} for s in parent.SEEDS],
                 "tuning_template_temperature_diagnostic": [{"seed":s} for s in parent.SEEDS]}
    return earlier_pin, write_new(direct / "selection.safe.json", encode(selection)), runtime


def make_scores(root, spec, bindings, pins):
    _, _, held_token, held_arrays, templates, row_keys, offsets = bindings
    parent_selection, direct_selection, runtime = pins
    part = np.array([[9., 3., 7., 2., 1., 0.], [3., 9., 2., 7., 1., 0.]], np.float64)
    good = np.tile(part, (N, 1))
    historic = np.stack([good.copy() for _ in parent.ARMS])
    ro = parent.roster_indices()
    historic[ro["query_blind"]] = np.flip(np.arange(W))[None, None, :]
    historic[ro["hybrid"]] = np.flip(np.arange(W))[None, None, :]
    historical = historic.reshape(len(parent.ARMS), -1)
    old_rank = parent.exact_ranks(historical, offsets)
    original_npz = write_npz(root / "e430-rank.npz", scores=historical, candidate_indptr=offsets,
                             ranked_ordinals=old_rank)
    blind = {k: BINDING for k in orig.BLIND_FIELDS}
    blind.update(token_receipt_sha256=held_token, tokens_sha256=held_arrays, source_safe_sha256=spec["aggregate"])
    original_receipt = {"study": orig.RANK_STUDY, "protocol_sha256": orig.RANK_PROTOCOL,
                        "stage_sha256": stage.PARENT_STAGE, "role": spec["prefix"], "rows": 2*N,
                        "candidates": 2*N*W, "source_safe_sha256": spec["aggregate"],
                        "selection_sha256": parent_selection, "blind_artifacts": blind, "arms": parent.ARMS,
                        "ranking_sha256": original_npz, "native_gold_opened": False, "device_type": "cpu",
                        "rank_application_s": 1.}
    old_pin = write_new(root / "e430-rank.json", encode(original_receipt))
    direct = np.tile(good.ravel()[None, :], (5, 1))
    direct[0, 0] = 3.  # Exact strict tie from one known template seed.
    unknown = [i for i, x in enumerate(row_keys) if x not in templates]
    direct_ranks = parent.exact_ranks(direct, offsets)
    data = write_npz(root / "e433-rank.npz", scores=direct, candidate_indptr=offsets, ranked_ordinals=direct_ranks)
    checks = [{"seed": s, "templates_present": 3, "checked_rows": 2*N,
               "numeric_powers_tested": list(stage.POWERS), "exact_rank_and_roundtrip": True,
               "fallback_query_rows": len(unknown), "calibration_changed_stored_scores": False} for s in parent.SEEDS]
    direct_receipt = {"study": stage.DIRECT_STUDY, "protocol_sha256": stage.DIRECT_PROTOCOL, "stage_sha256": stage.DIRECT_STAGE,
                      "role": spec["prefix"], "rows": 2*N, "candidates": 2*N*W,
                      "source_safe_sha256": spec["aggregate"], "blind_artifacts": blind,
                      "selection_sha256": direct_selection, "parent_e430_selection_sha256": parent_selection,
                      "parent_e430_rank_receipt_sha256": old_pin, "ranking_sha256": data, "arms": stage.DIRECT_ARM,
                      "runtime": runtime, "fitted_runtime": runtime, "known_query_rows": 2*N-len(unknown),
                      "unknown_query_rows": len(unknown), "unknown_distinct_token_templates": 1,
                      "native_gold_opened": False, "temperature_order_checks": checks,
                      "original_parent_score_arrays_opened": False, "rank_application_s": 1.}
    return old_pin, original_npz, write_new(root / "e433-rank.json", encode(direct_receipt)), direct, direct_ranks, historical, old_rank


def fixture(root):
    spec, _, key, meta_pin = make_source(root)
    bindings = make_tokens(root, spec, meta_pin)
    *_, templates, row, offsets = bindings
    fits = make_seals(root, bindings, templates)
    old_pin, old_npz_pin, new_pin, direct, dx, original, ox = make_scores(root, spec, bindings, fits)
    twins = [parent.Twin(*[tuple(x["spans"]) for x in d["gold"]], d["family"]) for d in key["rows"]]
    old_grade = parent.grade(original, offsets, ox, twins, "test", draws=250)
    agg = {"study": orig.STUDY, "selection_sha256": fits[0], "rank_sha256": old_pin,
           "ranker_stage_sha256": stage.PARENT_STAGE, "source_aggregate_sha256": spec["aggregate"],
           "source_verifier_sha256": spec["verifier"], "role": "test", "safe_aggregate_only": True,
           "metrics": old_grade}
    old_grade_pin = write_new(root / "historic-safe.json", encode(agg))
    args = SimpleNamespace(role="test", stage_sha256=BINDING, e430_selection=root/"e430-selection.json",
                           e430_rank_receipt=root/"e430-rank.json", e430_rank_data=root/"e430-rank.npz",
                           e433_selection_dir=root/"direct-fit", e433_selection_sha256=fits[1],
                           e433_rank_receipt=root/"e433-rank.json", e433_rank_data=root/"e433-rank.npz",
                           e433_rank_sha256=new_pin, fit_token_receipt=root/"fit-token.json", fit_tokens=root/"fit.npz",
                           held_token_receipt=root/"held-token.json", held_tokens=root/"held.npz",
                           owner_offsets=root/"offsets.json", source_aggregate=root/"source.json",
                           source_verifier=root/"verifier.json", owner_key=root/"owner-key.json", output=root/"result.json",
                           e430_owner_aggregate=root/"historic-safe.json", e430_owner_aggregate_sha256=old_grade_pin)
    opened = []
    original_read_doc = orig.read_doc
    def track(path, *a, **k):
        opened.append(path.name)
        return original_read_doc(path, *a, **k)
    with patch.object(stage, "verify_stage"), patch.object(stage, "PARENT_SELECTION", fits[0]), patch.dict(
        stage.PARENT_SCORE, {"test": (old_pin, old_npz_pin)}
    ), patch.dict(orig.SOURCE, {"test": spec}), patch.object(orig, "read_doc", side_effect=track):
        args.e433_rank_sha256 = BINDING
        try:
            stage.owner(args)
        except ValueError as exc:
            assert str(exc) == "input-digest-or-width"
        else:
            raise AssertionError("bad rank receipt reached target")
        assert args.owner_key.name not in opened
        args.e433_rank_sha256 = new_pin
        pin = stage.owner(args)
    assert opened[-1] == args.owner_key.name and digest(args.output.read_bytes()) == pin
    out = stable_json(args.output.read_bytes())
    assert out["seen_template_and_score_contract"]["unknown_endpoints_using_parent_frozen_cosine"] == 2
    assert out["original_e430_report_replayed"] is True and out["original_e430_decision_changed"] is False
    assert out["supplement"]["bootstrap"]["observed_template_pair_clusters"] == 3
    assert out["supplement"]["outcomes"]["strict_exclusive_reversal"]["methods"]["template_direct"]["row_sums_by_seed"] == [
        3.,4.,4.,4.,4.]
    assert out["supplement"]["outcomes"]["complete@5"]["methods"]["template_direct"]["row_sums_by_seed"] == [8.]*5
    expected = Fraction(0)
    for q in range(2*N):
        target = {q % 2, 2 + q % 2}
        ranks = dx[0, offsets[q]:offsets[q+1]].tolist()
        locations = [i for i, val in enumerate(ranks, start=1) if val in target]
        expected += sum(Fraction(ix, r) for ix, r in enumerate(locations, start=1)) / len(target)
    assert abs(out["supplement"]["outcomes"]["macro_average_precision"]["methods"]["template_direct"]
               ["row_sums_by_seed"][0] - float(expected)) < 1e-12
    payload = args.output.read_text()
    assert all(x not in payload for x in (*templates, *row, *(t.group for t in twins)))
    alters = stable_json((root/"e433-rank.json").read_bytes())
    wrong = direct.copy()
    unknown = next(i for i, value in enumerate(row) if value not in templates)
    wrong[0, offsets[unknown]] += .5
    try:
        stage.score_audit(wrong, parent.exact_ranks(wrong, offsets), offsets, original, row, templates, alters)
    except ValueError as exc:
        assert str(exc) == "e433-supplement-unseen-parent-frozen-cosine-parity"
    else:
        raise AssertionError("unknown non-frozen logits accepted")
    proto = list(row)
    proto[0] = digest(b"generated alternate author token")
    try:
        stage.authorized_template_pairs(key, proto, 3)
    except ValueError as exc:
        assert str(exc) == "e433-supplement-bijection-of-token-and-author-template"
    else:
        raise AssertionError("unbound author hypothesis accepted")
    wrong = direct.copy()
    wrong[0, 0] = np.nextafter(wrong[0, 0], np.float64(1.))
    try:
        stage.score_audit(wrong, parent.exact_ranks(wrong, offsets), offsets, original, row, templates, alters)
    except ValueError as exc:
        assert str(exc) == "e433-supplement-known-dense-lossless-promotion"
    else:
        raise AssertionError("lossy FP32 archive accepted")
    return out


def bootstrap_fixture():
    keys = ("a", "a", "a", "b")
    bootstrap = PairClusters(keys, 433091, 600)
    values = np.array([[1., 1., 1., 0.], [.5, .5, .5, 0.], [1., 1., 1., 0.], [.5, .5, .5, 0.], [0., 0., 0., 0.]])
    by_draw, crossed = [], []
    for c, seeds in zip(bootstrap.sample, bootstrap.reseed, strict=True):
        expanded = [i for i in range(len(keys)) for n in range(c[int(i == 3)])]
        repeated = [s for s in range(5) for n in range(seeds[s])]
        grouped = values[:, expanded]
        by_draw.append(100. * grouped.mean())
        crossed.append(100. * grouped[repeated].mean())
    observed = bootstrap.interval(values)
    assert observed["point_pp"] == 45.
    assert np.allclose(observed["paired_template_pair95_pp"], np.quantile(by_draw, [.025, .975]), atol=1e-14)
    assert np.allclose(observed["crossed_template_pair_seed95_pp"], np.quantile(crossed, [.025, .975]), atol=1e-14)


if __name__ == "__main__":
    bootstrap_fixture()
    with TemporaryDirectory() as path:
        result = fixture(Path(path).resolve())
    print(encode({"study": "kam-e433-generated-owner-supplement-v1", "generated_only": True,
                  "full_owner_supplement_fixture": True, "cluster_bootstrap_independent_expanded_resampling": True,
                  "authenticated_prekey_scope": True, "rank_truth_and_original_grade_replayed": True,
                  "native_ties_and_fraction_ap_verified": True, "exact_unseen_fallback_negative": True,
                  "seed_count": 5, "author_alias_and_native_dtype_rejected": True,
                  "raw_keys_never_released": True, "native_data_opened": False}).decode(), end="")
