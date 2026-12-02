"""Generated-only qualification of the E428 trainer, fit seal, and blind scorer."""

from argparse import ArgumentParser
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import fit_e428
import rank_e428
from e424_features import BASE_FILES, bundle
from e424_io import Stop, digest, encode, stable_json
from e424_model import REGISTERED, TRUE, Schedule, stable_ranks
from e424_stage import PIN_FIELDS, cli_device, save_selection, verify_selection
from e428_objective import target_map
from fit_e428 import read_fit, run_training, save_fit
from fixture_e424 import role as blind_fixture
from fixture_e428 import SYN_MINIMA, generated_source
from match_e428_pairs import pairs_for
from rank_e428 import save_rank


CFG = Schedule(dimension=8, rank=4, seeds=REGISTERED.seeds,
               rates=(.025,), ages=(8, 12), batch=2)
DRIVER = digest(b"generated-e428-fixture-driver")
PARENT = digest(b"generated-e428-fixture-parent")
ARMS = ("nll_only", "genuine_twin", "matched_background")


def rejects(call, expected):
    try:
        call()
    except Stop as error:
        assert str(error) == expected, (str(error), expected)
    else:
        raise AssertionError(f"expected failure {expected}")


def expand(panel):
    """Add an unpaired query and a short batch without changing the twinned pool."""
    name = panel.scope.role
    scope = replace(panel.scope, questions=3, candidates=18, components=2)
    pins = {key: digest(encode([name, key])) for key in PIN_FIELDS}
    pins.update(source_safe_sha256=scope.source, blind_input_sha256=scope.wire)
    return replace(panel, scope=scope, pins=pins,
                   qref=np.array([0, 1, 0], dtype=np.int32),
                   kref=np.tile(panel.kref[:6], 3),
                   kinds=np.tile(panel.kinds[:6], 3),
                   offsets=np.arange(0, 19, 6, dtype=np.int64),
                   groups=panel.groups + (digest(encode([name, "unpaired"])),),
                   supports=panel.supports + (panel.supports[0],))


def state_bits(lhs, rhs):
    return lhs.keys() == rhs.keys() and all(
        lhs[key].dtype == rhs[key].dtype == np.float32
        and np.array_equal(lhs[key].view(np.uint32), rhs[key].view(np.uint32))
        for key in lhs
    )


def perturb_parent(inputs, fit, tune, targets, tune_pairs, device):
    parent, states = inputs
    first_seed = CFG.seeds[0]
    failed_state = deepcopy(states)
    failed_state[TRUE, first_seed]["u"].view(np.uint32).flat[0] ^= np.uint32(1)
    rejects(lambda: run_training(fit, tune, targets, tune_pairs, parent, failed_state, CFG, device),
            "e428-parent-selected-weight-parity")

    failed_score = deepcopy(parent)
    choice = parent["choices"][TRUE]
    for row in failed_score["tuning_grid"]:
        if (row["arm"], row["seed"], row["rate"], row["age"]) == (
                TRUE, first_seed, choice["rate"], choice["age"]):
            row["positive_nll"] = float(np.nextafter(row["positive_nll"], np.inf))
            break
    else:
        raise AssertionError("fixture parent selected tuning row missing")
    rejects(lambda: run_training(fit, tune, targets, tune_pairs, failed_score, states, CFG, device),
            "e428-parent-selected-tuning-parity")

    failed_tape = deepcopy(parent)
    failed_tape["matched_exposure"][0]["update_tape_sha256"] = digest(b"bad full generated E424 tape")
    rejects(lambda: run_training(fit, tune, targets, tune_pairs, failed_tape, states, CFG, device),
            "e428-parent-full-tape-parity")


def check(root, device):
    cli_device(device)
    panels, _ = generated_source()
    fit, tune = (expand(panels[name]) for name in ("fit", "tuning"))
    assert set(fit.groups).isdisjoint(tune.groups)
    fit_pairs, fit_safe = pairs_for(fit, [(0, 1)], SYN_MINIMA)
    tune_pairs, tune_safe = pairs_for(tune, [(0, 1)], SYN_MINIMA)
    assert fit_safe["eligible_for_fit"] and tune_safe["eligible_for_fit"]
    assert fit_safe["active_query_ordinals"] == 2
    targets, _, _ = target_map(fit, fit_pairs)
    assert set(targets) == {0, 1}

    # Train and authenticate the generated ancestor with the independent frozen E424 code.
    parent_dir = root / "parent"
    parent_pin = save_selection(parent_dir, fit, tune, CFG, device, PARENT)
    parent, parent_states = verify_selection(parent_dir, parent_pin, CFG, PARENT, fit.scope, tune.scope)
    arguments = (fit, tune, targets, tune_pairs, parent, parent_states, CFG, device)
    with patch.object(fit_e428, "auxiliary_loss", side_effect=AssertionError("auxiliary ran before replay closed")):
        perturb_parent((parent, parent_states), fit, tune, targets, tune_pairs, device)
    report, states = run_training(*arguments)
    assert report["status"] == "selected" and report["chosen_lambda"] == .125
    assert report["schedule"] == {"rate": .025, "age": 12, "batch": 2}
    assert [row["seed"] for row in report["matched_exposure"]] == list(CFG.seeds)
    for row in report["matched_exposure"]:
        assert row["updates"] == 12 and row["query_exposures"] == 18
        assert row["active_query_exposures"] == 12 and row["directed_comparisons"] == 48
        assert 6 <= row["batches_with_twin"] <= 12
    expected_axes = {(arm, seed) for arm in ARMS for seed in CFG.seeds}
    assert set(states) == expected_axes
    assert all(state_bits(states["nll_only", seed], parent_states[TRUE, seed]) for seed in CFG.seeds)
    assert any(not state_bits(states["genuine_twin", seed], states["matched_background", seed])
               for seed in CFG.seeds)

    repeated, replay_states = run_training(*arguments)
    assert encode(repeated) == encode(report)
    assert all(state_bits(states[k], replay_states[k]) for k in states)
    provenance = {"driver_sha256": DRIVER, "parent_selection_sha256": parent_pin}
    for panel in (fit, tune):
        name = panel.scope.role
        provenance[name] = {"numeric": panel.pins,
                            "twin_role_receipt_sha256": digest(encode([name, "generated twins"]))}

    selection_path = root / "selection"
    selection_pin = save_fit(selection_path, report, states, provenance)
    assert save_fit(root / "selection-replay", repeated, replay_states, provenance) == selection_pin
    seal, archived = read_fit(selection_path, selection_pin, DRIVER, CFG, fit.scope, tune.scope)
    assert seal["status"] == "selected"
    assert all(state_bits(states[k], archived[k]) for k in states)

    # Only four numeric files exist in the generated development ingress used by the scorer.
    blind_input, _ = blind_fixture(root / "blind", "official-development", 4)
    blind_path = blind_input[0]
    assert {p.name for p in blind_path.iterdir()} == BASE_FILES
    blind = bundle(*blind_input)
    assert blind.supports is None and blind.groups is None and blind.pins["owner_label_receipt_sha256"] is None
    rank_path = root / "rank"
    rank_pin = save_rank(rank_path, selection_pin, seal, blind, archived, CFG, device, DRIVER)
    assert save_rank(root / "rank-replay", selection_pin, seal, blind, archived, CFG, device, DRIVER) == rank_pin
    receipt = stable_json((rank_path / "rank.safe.json").read_bytes())
    assert receipt["arms"] == [{"arm": arm, "seed": seed} for arm in ARMS for seed in CFG.seeds]
    assert receipt["rows"] == blind.scope.questions and receipt["candidates"] == int(blind.offsets[-1])
    assert receipt["role"] == "official-development" and receipt["native_gold_opened"] is False
    rank_array = rank_path / "ranking.private.npz"
    assert rank_array.stat().st_mode & 0o777 == 0o600
    assert digest(rank_array.read_bytes()) == receipt["ranking_sha256"]
    with np.load(rank_array, allow_pickle=False) as arrays:
        assert set(arrays.files) == {"candidate_indptr", "scores", "ranked_ordinals"}
        offsets, scores, ranks = (arrays[k] for k in ("candidate_indptr", "scores", "ranked_ordinals"))
    assert np.array_equal(offsets, blind.offsets)
    assert offsets.dtype == np.int64 and scores.dtype == np.float32 and ranks.dtype == np.int32
    assert scores.shape == ranks.shape == (len(expected_axes), int(offsets[-1]))
    assert np.isfinite(scores).all()
    assert np.array_equal(np.stack([stable_ranks(row, offsets) for row in scores]), ranks)
    for scores_row, ranks_row in zip(scores, ranks, strict=True):
        for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
            expected = sorted(range(int(hi-lo)), key=lambda ix: (-float(scores_row[lo + ix]), ix))
            assert ranks_row[lo:hi].tolist() == expected

    labelled_blind = replace(blind, supports=((0,),) * blind.scope.questions)
    refused = root / "nonblind-rank"
    rejects(lambda: save_rank(refused, selection_pin, seal, labelled_blind, archived, CFG, device, DRIVER),
            "e428-nonblind-dev-carrier")
    assert not refused.exists()

    checkpoint = next((selection_path / "checkpoints").iterdir())
    with checkpoint.open("ab") as handle:
        handle.write(b"generated seal alteration")
    rejects(lambda: read_fit(selection_path, selection_pin, DRIVER, CFG, fit.scope, tune.scope),
            "artifact-hash-or-size")

    stopped_path = root / "stopped"
    with patch.object(fit_e428, "common_choice", return_value=None):
        stop, stop_states = run_training(*arguments)
        stopped_pin = save_fit(stopped_path, stop, stop_states, provenance)
        # Exercise the stopped seal reader under the same deliberately forced tuning gate.
        rejects(lambda: read_fit(stopped_path, stopped_pin, DRIVER, CFG, fit.scope, tune.scope),
                "e428-selection-not-admitted")
        stopped_rank = root / "stopped-rank"
        args = SimpleNamespace(driver_sha256=DRIVER, selection_dir=stopped_path, selection_sha256=stopped_pin,
                               dev_bundle=blind_path, dev_token_receipt_sha256=blind_input[2],
                               dev_encoding_sha256=blind_input[3], output=stopped_rank, device=device)
        with patch.object(rank_e428, "verify_driver"), patch.object(
                rank_e428, "bundle", side_effect=AssertionError("held carrier reached before fit gate")):
            rejects(lambda: rank_e428.main(args), "e428-selection-not-admitted")
        assert not stopped_rank.exists()
    assert stop["status"] == "stopped-no-eligible-auxiliary-weight"
    assert stop["chosen_lambda"] is None and not stop_states
    assert not (stopped_path / "checkpoints").exists()

    return {"study": "kam-e428-generated-driver-qualification-v1", "device": device,
            "native_data_opened": False, "parent_full_tape_bit_exact": True,
            "parent_selected_weights_bit_exact": True, "parent_selected_tuning_bit_exact": True,
            "parent_tape_weight_and_tuning_tamper_rejected_before_aux": True,
            "matched_exposure_exact": True,
            "selected_states_and_blind_scores_byte_replay": True, "genuine_and_background_states_differ": True,
            "zero_key_blind_score_completed": True, "nonblind_dev_rejected": True, "stable_rank_independent_sort": True,
            "changed_selected_checkpoint_rejected": True,
            "forced_tuning_stop_precedes_held_ingress": True, "generated_seeds": len(CFG.seeds),
            "generated_blind_arms": len(expected_axes), "fixture_scope": "synthetic only"}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        print(encode(check(Path(temp).resolve(), args.device)).decode("ascii"), end="")
