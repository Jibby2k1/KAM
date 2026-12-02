"""Sealed fit-internal training and blind E433 supplemental rank release."""

import argparse
from io import BytesIO
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from e424_io import Stop, digest, encode, fresh_owner, need, pin, read_bytes, stage_lock, stable_json, write_new
from model_e433 import (LAMBDAS, MAX_TEMPLATES, Head, compare_selection, fit_direct, score,
                        template_indices, temperature_audit)
from contract_stage_e430 import (PROTOCOL as PARENT_PROTOCOL, SOURCES, STUDY as PARENT_STUDY, ensure_dir, flags,
                                  numeric, pack_flags, pack_npz, read_safe, verify_stage as verify_parent_source)
from contract_ranker_e430 import SCHEDULE
from e424_model import Panel, stable_ranks, torch, torch_policy

STUDY = "kam-contractnli-direct-template-head-e433-v1"
METHOD = "template_direct"
PROTOCOL = "4008375ba7f14821e4bb9b051e12723303244267f8ab2a95f7cbd77da0d6c0f8"
PARENT_STAGE = "5f9222b6fc1d9b78e104a9a6bef89e82ba24663247e6d4f945b84822f72284f7"
PARENT_SELECTION = "c555ba9cc00fd6cd1c7ae06ef5f38cc98e63aa1ab12049dad4612cf8442b8247"
PARENT_RUNTIME = {"device_type": "cuda", "torch_version": "2.8.0+cu128",
                  "device_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition"}
HERE = Path(__file__).resolve().parent
MANIFEST = "E433_STAGE.sha256"
FILES = {"PROSPECTIVE_E433.md", "E430_RANKER.sha256", "stage_e433.py", "model_e433.py",
         "fixture_e433.py", "GENERATED_E433.safe.json", "HANDOFF_E433.md"}
RESULT_FIELDS = {"selected_ridge", "rate", "age", "templates", "dimension", "trained_scalars",
                 "template_set_sha256", "matched_exposure", "tuning_grid", "fit_tune_feature_displacement",
                 "selected_bounded_independent_gradient", "tuning_template_temperature_diagnostic"}
SELECTION_FIELDS = RESULT_FIELDS | {"study", "protocol_sha256", "stage_sha256", "parent_e430_stage_sha256",
                                    "parent_e430_selection_sha256", "fit", "tuning", "runtime", "template_private_sha256",
                                    "checkpoints", "application_s", "e430_parent_total_suite_fitting_s",
                                    "held_inputs_or_grades_opened"}
METRIC_FIELDS = {"complete3", "complete5", "recall3", "recall5", "map", "positive_nll"}


def verify_stage(value):
    sources = stage_lock(HERE, MANIFEST, value, FILES)
    need(sources["PROSPECTIVE_E433.md"] == PROTOCOL and sources["E430_RANKER.sha256"] == PARENT_STAGE,
         "e433-stage-ancestry")
    verify_parent_source(PARENT_STAGE)


def runtime(device):
    info = {"device_type": device, "device_name": None, "torch_version": str(torch.__version__),
            "numpy_version": np.__version__, "cuda_version": torch.version.cuda}
    if device == "cuda":
        need(torch.cuda.is_available() and torch.cuda.device_count() == 1, "e433-one-visible-cuda")
        info["device_name"] = str(torch.cuda.get_device_properties(0).name)
        need(all(info[k] == v for k, v in PARENT_RUNTIME.items()), "e433-comparable-original-cuda-runtime")
    return info


def original_fit(path, wanted=PARENT_SELECTION, stage=PARENT_STAGE):
    need(wanted == PARENT_SELECTION, "e433-exact-e430-selection")
    receipt = read_safe(path, wanted)
    need(receipt["study"] == PARENT_STUDY and receipt["stage_sha256"] == stage
         and receipt["protocol_sha256"] == PARENT_PROTOCOL and receipt["native_development_or_test_opened"] is False
         and receipt["device_type"] == "cuda" and receipt["choices"]["true"] == receipt["choices"]["permuted"]
         and type(receipt["fitting_application_s"]) in (int, float)
         and math.isfinite(receipt["fitting_application_s"]) and receipt["fitting_application_s"] >= 0,
         "e433-original-e430-choice-source")
    return receipt


def pin_numeric(parent, fit, tune):
    need(fit.scope.source == tune.scope.source and fit.scope.questions + tune.scope.questions == 3530
         and parent["fit"] == fit.pins and parent["tuning"] == tune.pins,
         "e433-same-role-candidate-data-and-labels")


def seal_fit(output, result, keys, models, stage, parent_pin, parent, fit, tune, environment, seconds, cfg=SCHEDULE):
    fresh_owner(output)
    table_path = output / "template-keys.private.npz"
    raw = np.asarray([list(bytes.fromhex(key)) for key in keys], dtype=np.uint8)
    dict_pin = write_new(table_path, pack_npz({"template_sha256_bytes": raw}))
    states = output / "checkpoints"
    fresh_owner(states)
    outputs = []
    for seed in cfg.seeds:
        name = f"{METHOD}-{seed}.npz"
        value = write_new(states / name, pack_npz({"beta": models[seed]}))
        outputs.append({"arm": METHOD, "seed": seed, "filename": name, "sha256": value})
    receipt = {"study": STUDY, "protocol_sha256": PROTOCOL, "stage_sha256": stage,
               "parent_e430_stage_sha256": PARENT_STAGE, "parent_e430_selection_sha256": parent_pin,
               "fit": fit.pins, "tuning": tune.pins, "runtime": environment, "template_private_sha256": dict_pin,
               "checkpoints": outputs, "application_s": seconds,
               "e430_parent_total_suite_fitting_s": parent["fitting_application_s"],
               "held_inputs_or_grades_opened": False, **result}
    return write_new(output / "selection.safe.json", encode(receipt))


def check_grid(receipt, cfg):
    coordinates = [(r, s) for r in LAMBDAS for s in cfg.seeds]
    rows = receipt["tuning_grid"]
    expected_fields = {"ridge", "seed", "selected_fit_wall_s", "full_fit_wall_s"} | METRIC_FIELDS
    need(type(rows) is list and len(rows) == len(coordinates), "e433-tuning-grid-denominator")
    target = {}
    for row, (ridge, seed) in zip(rows, coordinates, strict=True):
        need(type(row) is dict and set(row) == expected_fields and (row["ridge"], row["seed"]) == (ridge, seed)
             and all(type(v) in (float, int) and math.isfinite(v) for v in row.values())
             and all(0 <= row[m] <= 1 for m in METRIC_FIELDS - {"positive_nll"})
             and row["positive_nll"] >= -1e-12
             and 0 <= row["selected_fit_wall_s"] <= row["full_fit_wall_s"], "e433-tuning-grid-row")
        target[ridge, seed] = row
    need(compare_selection(target, cfg.seeds) == receipt["selected_ridge"], "e433-original-tuning-grid-picker")


def checked_fit(directory, pin_expected, stage, parent, parent_pin, cfg=SCHEDULE, expected_templates=MAX_TEMPLATES):
    ensure_dir(directory, {"selection.safe.json", "template-keys.private.npz", "checkpoints"})
    fit = read_safe(directory / "selection.safe.json", pin_expected)
    need(set(fit) == SELECTION_FIELDS and fit["study"] == STUDY and fit["stage_sha256"] == stage
         and fit["protocol_sha256"] == PROTOCOL and fit["parent_e430_stage_sha256"] == PARENT_STAGE
         and fit["parent_e430_selection_sha256"] == parent_pin and fit["held_inputs_or_grades_opened"] is False
         and fit["fit"] == parent["fit"] and fit["tuning"] == parent["tuning"]
         and all(fit[k] == parent["choices"]["true"][k] for k in ("rate", "age"))
         and fit["dimension"] == cfg.dimension and fit["templates"] == expected_templates
         and fit["trained_scalars"] == cfg.dimension * expected_templates,
         "e433-exact-fit-selection-scope")
    check_grid(fit, cfg)
    for name in ("selected_bounded_independent_gradient", "tuning_template_temperature_diagnostic", "matched_exposure"):
        rows = fit[name]
        need(type(rows) is list and [r["seed"] for r in rows] == list(cfg.seeds),
             "e433-sealed-fit-audit-seed-roster")
    for old, new in zip(parent["matched_exposure"], fit["matched_exposure"], strict=True):
        need(new["parent_full_tape_sha256"] == old["update_tape_sha256"]
             and new["updates_executed_per_trial"] == old["updates"]
             and new["query_exposures_executed_per_trial"] == old["queries_exposed"]
             and new["selected_updates"] == fit["age"] and pin(new["selected_tape_sha256"]),
             "e433-sealed-fit-exposure-replay")
    for row in fit["tuning_template_temperature_diagnostic"]:
        need(row["exact_rank_and_roundtrip"] is True and row["calibration_changed_stored_scores"] is False
             and row["mean_in_tuning_template_calibrated_nll"] <= row["mean_unit_nll"] + 1e-12,
             "e433-sealed-temperature-diagnostic")
    for row in fit["selected_bounded_independent_gradient"]:
        need(0 < row["queries"] <= expected_templates * 8 and row["candidate_occurrences"] >= row["queries"]
             and all(type(row[key]) in (int, float) and math.isfinite(row[key]) and row[key] >= 0
                     for key in ("coefficient_gradient_frobenius", "max_template_gradient_l2"))
             and pin(row["subset_ordinals_sha256"]), "e433-sealed-gradient-diagnostic")
    raw = read_bytes(directory / "template-keys.private.npz", fit["template_private_sha256"], 16 * 1024)
    with np.load(BytesIO(raw), allow_pickle=False) as box:
        need(len(box.files) == 1 and box.files[0] == "template_sha256_bytes", "e433-template-file-fields")
        table = box["template_sha256_bytes"]
    need(table.dtype == np.uint8 and table.shape == (expected_templates, 32), "e433-template-file-geometry")
    keys = tuple(seq.tobytes().hex() for seq in table)
    need(tuple(sorted(set(keys))) == keys and digest(encode(keys)) == fit["template_set_sha256"],
         "e433-sealed-template-token-key-replay")
    expected_names = {f"{METHOD}-{seed}.npz" for seed in cfg.seeds}
    ensure_dir(directory / "checkpoints", expected_names)
    roster = fit["checkpoints"]
    need(type(roster) is list and len(roster) == len(cfg.seeds), "e433-immutable-state-roster")
    state = {}
    for row, seed in zip(roster, cfg.seeds, strict=True):
        name = f"{METHOD}-{seed}.npz"
        need(set(row) == {"arm", "seed", "filename", "sha256"}
             and row["arm"] == METHOD and row["seed"] == seed and row["filename"] == name,
             "e433-sealed-checkpoint-coordinate")
        raw = read_bytes(directory / "checkpoints" / name, row["sha256"], 4 * 1024**2)
        with np.load(BytesIO(raw), allow_pickle=False) as archive:
            need(len(archive.files) == 1 and archive.files[0] == "beta", "e433-exact-coefficient-file-roster")
            beta = archive["beta"]
        need(beta.shape == (expected_templates, cfg.dimension) and beta.dtype == np.float32
             and np.isfinite(beta).all(), "e433-exact-coefficient-file-geometry")
        state[seed] = beta
    return fit, keys, state


def verify_parent_rank(path, wanted, role, selection):
    doc = read_safe(path, wanted)
    need(doc["study"] == PARENT_STUDY and doc["protocol_sha256"] == PARENT_PROTOCOL
         and doc["stage_sha256"] == PARENT_STAGE and doc["selection_sha256"] == selection and doc["role"] == role
         and doc["native_gold_opened"] is False and doc["source_safe_sha256"] == SOURCES[role][1]
         and doc["rows"] == SOURCES[role][0] and pin(doc["ranking_sha256"]), "e433-original-sealed-rank-role")
    return doc


def score_release(output, stage, parent_rank_pin, parent_selection_pin, selection_pin, fit, keys, models,
                  held, parent_rank, environment, device, cfg=SCHEDULE):
    from e426_model import cosine_logits

    corpus, tkeys, _ = held
    need(corpus.scope.role in SOURCES and corpus.groups is None and corpus.supports is None
         and "owner_labels_sha256" not in corpus.pins, "e433-label-blind-held-only")
    need(parent_rank["blind_artifacts"] == corpus.pins and parent_rank["candidates"] == corpus.scope.candidates,
         "e433-exact-parent-held-inventory")
    ids = template_indices(corpus, tkeys, keys)
    torch_policy()
    panel = Panel(corpus, device)
    archive, rankings, temperature = [], [], []
    started = perf_counter()
    fallback = cosine_logits(corpus) if (ids < 0).any() else None
    for seed in cfg.seeds:
        head = Head(cfg.dimension, len(keys), device, models[seed])
        scores = score(head, panel, ids, cfg.batch)
        if fallback is not None:
            for ordinal in np.flatnonzero(ids < 0):
                start, stop = corpus.offsets[ordinal:ordinal + 2]
                need(np.array_equal(scores[start:stop].view(np.uint64), fallback[start:stop].view(np.uint64)),
                     "e433-unseen-exact-frozen-cosine")
        archive.append(scores)
        rankings.append(stable_ranks(scores, corpus.offsets))
        temperature.append({"seed": seed, **temperature_audit(corpus, ids, scores, False)})
    values = np.stack(archive)
    ranks = np.stack(rankings)
    fresh_owner(output)
    score_pin = write_new(output / "ranking.private.npz", pack_npz({
        "scores": values, "candidate_indptr": corpus.offsets, "ranked_ordinals": ranks}))
    receipt = {"study": STUDY, "protocol_sha256": PROTOCOL, "stage_sha256": stage, "role": corpus.scope.role,
               "rows": corpus.scope.questions, "candidates": corpus.scope.candidates,
               "source_safe_sha256": corpus.scope.source, "blind_artifacts": corpus.pins,
               "selection_sha256": selection_pin, "parent_e430_selection_sha256": parent_selection_pin,
               "parent_e430_rank_receipt_sha256": parent_rank_pin, "ranking_sha256": score_pin,
               "arms": [{"arm": METHOD, "seed": seed} for seed in cfg.seeds],
               "runtime": environment, "fitted_runtime": fit["runtime"],
               "known_query_rows": int((ids >= 0).sum()), "unknown_query_rows": int((ids < 0).sum()),
               "unknown_distinct_token_templates": len(set(tkeys) - set(keys)), "native_gold_opened": False,
               "temperature_order_checks": temperature, "original_parent_score_arrays_opened": False,
               "rank_application_s": perf_counter() - started}
    return write_new(output / "rank.safe.json", encode(receipt))


def fit_main(args, parent, environment):
    started = perf_counter()
    train = numeric("fit", pack_flags(args, "fit", True))
    tune = numeric("tuning", pack_flags(args, "tuning", True))
    pin_numeric(parent, train[0], tune[0])
    result, keys, weights = fit_direct(train, tune, parent, SCHEDULE, args.device)
    return seal_fit(args.output, result, keys, weights, args.stage_sha256, args.parent_e430_selection_sha256,
                    parent, train[0], tune[0], environment, perf_counter() - started)


def rank_main(args, parent, environment):
    fit, keys, weights = checked_fit(args.selection_dir, args.selection_sha256, args.stage_sha256, parent,
                                     args.parent_e430_selection_sha256)
    parent_rank = verify_parent_rank(args.parent_e430_rank_receipt, args.parent_e430_rank_sha256, args.role,
                                     args.parent_e430_selection_sha256)
    target = numeric(args.role, pack_flags(args, "held"))
    return score_release(args.output, args.stage_sha256, args.parent_e430_rank_sha256,
                         args.parent_e430_selection_sha256, args.selection_sha256, fit, keys, weights, target,
                         parent_rank, environment, args.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    fit, rank = (commands.add_parser(name) for name in ("fit", "rank"))
    for cmd in (fit, rank):
        for flag in ("output", "parent-e430-selection"):
            cmd.add_argument("--" + flag, type=Path, required=True)
        for flag in ("stage-sha256", "parent-e430-selection-sha256"):
            cmd.add_argument("--" + flag, required=True)
        cmd.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    for role in ("fit", "tuning"):
        flags(fit, role, True)
    flags(rank, "held", False)
    rank.add_argument("--role", choices=sorted(SOURCES), required=True)
    for flag in ("selection-dir", "parent-e430-rank-receipt"):
        rank.add_argument("--" + flag, type=Path, required=True)
    for flag in ("selection-sha256", "parent-e430-rank-sha256"):
        rank.add_argument("--" + flag, required=True)
    fit.set_defaults(run=fit_main)
    rank.set_defaults(run=rank_main)
    args = parser.parse_args()
    try:
        verify_stage(args.stage_sha256)
        parent = original_fit(args.parent_e430_selection, args.parent_e430_selection_sha256)
        print(args.run(args, parent, runtime(args.device)))
    except Stop as error:
        raise SystemExit(str(error)) from None
    except (OSError, KeyError, TypeError, ValueError, RuntimeError):
        raise SystemExit("e433-data-runtime-or-custody") from None


if __name__ == "__main__":
    main()
