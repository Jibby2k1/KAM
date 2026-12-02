"""Score unchanged E424/E426/E428 weights on the exact blind official test carrier."""

from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
from time import perf_counter
import stat

import numpy as np

from e424_features import NATIVE
from e424_io import Stop, encode, fresh_owner, need, read_bytes, write_new
from e424_model import (FROZEN, REGISTERED, TRUE, Panel, Ranker, arm_roster, score_panel, torch_policy)
from e424_stage import PROTOCOL as PARENT_PROTOCOL, STUDY as PARENT_STUDY, zip_arrays
from e426_model import design, linear_score, stable_ranking
from e428_driver import (BASE, BACKGROUND, TWIN, fp32_bits, runtime, state_arrays, verify_driver)
from fit_e428 import read_fit
from blend_e426 import read_selection as blend_selection, verify_stage as blend_lock
from e431_io import (BASE_IDS, E424_SELECTION, E424_STAGE, E426_SELECTION, E426_STAGE, E428_DRIVER, E428_SELECTION,
                     LEXICAL, PROTOCOL, RANK_STUDY, SOURCE_PINS, TOKEN, axes, read_json,
                     test_bundle, test_lexical, verify_stage)


def e424_true(path, cfg=REGISTERED, selection_pin=E424_SELECTION, stage_pin=E424_STAGE):
    need(path.is_dir() and not path.is_symlink() and stat.S_IMODE(path.stat().st_mode) == 0o700
         and {p.name for p in path.iterdir()} == {"selection.safe.json", "checkpoints"},
         "e431-e424-selection-directory")
    seal = read_json(path / "selection.safe.json", selection_pin, private=True)
    need(seal["study"] == PARENT_STUDY and seal["protocol_sha256"] == PARENT_PROTOCOL
         and seal["stage_sha256"] == stage_pin and seal["native_dev_opened"] is False,
         "e431-e424-frozen-selection-pin")
    head = path / "checkpoints"
    names = {f"true-{s}.npz" for s in cfg.seeds}
    all_names = {f"{arm}-{seed}.npz" for arm, seed in arm_roster(cfg)[1:]}
    need(head.is_dir() and not head.is_symlink() and stat.S_IMODE(head.stat().st_mode) == 0o700
         and {p.name for p in head.iterdir()} in (names, all_names), "e431-e424-checkpoint-roster")
    rows = [r for r in seal["checkpoints"] if r["arm"] == TRUE]
    need([row["seed"] for row in rows] == list(cfg.seeds), "e431-e424-selected-true-roster")
    opened = {}
    for r in rows:
        seed, name = r["seed"], r["filename"]
        need(name == f"true-{seed}.npz", "e431-e424-exact-state-filename")
        raw = read_bytes(head / name, r["state_sha256"], 2 * 1024**2)
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            need(set(z.files) == {"u", "v"} and len(z.files) == 2, "e431-e424-npz-state-roster")
            values = {k: z[k] for k in z.files}
        state_arrays(values, cfg)
        opened[seed] = values
    return seal, opened


def check_state_parity(old, new, cfg):
    need(set(old) == set(cfg.seeds) and len(new) == len(cfg.seeds) * 3, "e431-finite-selected-model-roster")
    for seed in cfg.seeds:
        need(all(fp32_bits(old[seed][name], new[BASE, seed][name]) for name in ("u", "v")),
             "e431-e428-nll-state-bitwise-parent-parity")


def same_inputs_to_parents(e424, e426, e428):
    for role, scope in NATIVE.items():
        if role not in ("fit", "tuning"):
            continue
        base = e424[role]
        need(set(base) == SOURCE_PINS | {"owner_label_receipt_sha256"}
             and all(e426[role][key] == val for key, val in base.items())
             and e428[role]["numeric"] == base and base["source_safe_sha256"] == scope.source
             and base["blind_input_sha256"] == scope.wire, "e431-parent-training-role-equality")


def form_scores(panel, bm, blend_weights, old, new, cfg, device):
    need(panel.scope.role == "official-test" and panel.groups is None and panel.supports is None
         and set(panel.pins) == SOURCE_PINS, "e431-label-blind-test-only")
    check_state_parity(old, new, cfg)
    torch_policy()
    device_panel = Panel(panel, device)
    frozen = score_panel(Ranker(FROZEN, 0, cfg, device), device_panel, cfg.batch)
    hybrid = linear_score(design(panel, bm), np.asarray(blend_weights, dtype=np.float64))
    collected = [frozen, bm, hybrid]
    baseline_reread = {}
    for seed in cfg.seeds:
        model = Ranker(TRUE, seed, cfg, device, arrays=old[seed])
        fresh_scores = score_panel(model, device_panel, cfg.batch)
        collected.append(fresh_scores)
        baseline_reread[seed] = fresh_scores
    for source_arm in (BASE, TWIN, BACKGROUND):
        for seed in cfg.seeds:
            model = Ranker(TRUE, seed, cfg, device, arrays=new[source_arm, seed])
            fresh_scores = score_panel(model, device_panel, cfg.batch)
            if source_arm == BASE:
                need(fp32_bits(fresh_scores, baseline_reread[seed]), "e431-native-full-score-ancestral-replay")
            collected.append(fresh_scores)
    scores = np.stack(collected).astype(np.float64, copy=False)
    need(np.isfinite(scores).all() and scores.shape == (len(axes(cfg.seeds)), panel.scope.candidates),
         "e431-finite-original-score-denominator")
    for column, raw in enumerate(collected):
        if raw.dtype == np.float32:
            need(fp32_bits(raw, scores[column].astype(np.float32)), "e431-score-lossless-promotion")
    return scores, stable_ranking(scores, panel.offsets)


def seal_rank(output, stage, panel, lexical_pins, scores, ranks, environment, cfg=REGISTERED):
    fresh_owner(output)
    pin = write_new(output / "ranking.private.npz",
                    zip_arrays({"scores": scores, "ranked_ordinals": ranks, "candidate_indptr": panel.offsets}))
    receipt = {"study": RANK_STUDY, "role": panel.scope.role, "protocol_sha256": PROTOCOL, "stage_sha256": stage,
               **panel.pins, **lexical_pins, "parents": BASE_IDS, "runtime": environment,
               "rows": panel.scope.questions, "candidates": panel.scope.candidates, "ranked_ordinals_are_local": True,
               "arms": [{"arm": arm, "seed": seed, "native_score_dtype": "float64" if arm in ("bm25", "supervised_blend")
                         else "float32"} for arm, seed in axes(cfg.seeds)], "ranking_sha256": pin,
               "baseline_same_backend_bits_exact": True, "native_gold_opened": False,
               "parameter_refit_performed": False, "native_score_dtypes_promoted_losslessly": True}
    return write_new(output / "rank.safe.json", encode(receipt))


def run(args):
    verify_stage(args.stage_sha256)
    verify_driver(E428_DRIVER)
    blend_lock(E426_STAGE)
    ancestor, original = e424_true(args.e424_selection_dir)
    twin, new = read_fit(args.e428_selection_dir, E428_SELECTION, E428_DRIVER,
                         REGISTERED, NATIVE["fit"], NATIVE["tuning"])
    blend = blend_selection(args.e426_selection, E426_SELECTION, E426_STAGE, NATIVE["fit"], NATIVE["tuning"])
    same_inputs_to_parents(ancestor, blend, twin)
    check_state_parity(original, new, REGISTERED)
    device = runtime(args.device)
    if args.device == "cuda":
        need(device == twin["runtime"], "e431-original-cuda-runtime")
    mode = "portable_cpu_same_fixed_ranker" if args.device == "cpu" else "matched_cu128_cuda_runtime"
    panel = test_bundle(args.test_bundle, args.encoding_sha256, token_pin=TOKEN)
    bm, lexical_pins = test_lexical(args.lexical_dir, panel, receipt_pin=LEXICAL)
    start = perf_counter()
    scores, ranks = form_scores(panel, bm, blend["selected"]["coefficients"],
                               original, new, REGISTERED, args.device)
    environment = {**device, "score_mode": mode, "batches": 32,
                   "cross_device_bit_equivalence_claimed": False, "scoring_wall_s": perf_counter() - start}
    return seal_rank(args.output, args.stage_sha256, panel, lexical_pins, scores, ranks, environment)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("e424-selection-dir", "e428-selection-dir", "e426-selection", "test-bundle", "lexical-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("stage-sha256", "encoding-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    try:
        print(run(parser.parse_args()))
    except Stop as error:
        raise SystemExit(str(error)) from None
    except (OSError, KeyError, TypeError, ValueError, RuntimeError):
        raise SystemExit("e431-rank-input-or-runtime") from None


if __name__ == "__main__":
    main()
