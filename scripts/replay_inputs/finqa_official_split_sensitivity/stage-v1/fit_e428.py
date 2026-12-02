"""Replay E424 exactly, then fit matched E428 auxiliary branches on train-only data."""

import argparse
from pathlib import Path
import math
import stat

import numpy as np

from e424_features import NATIVE
from e424_io import Stop, digest, encode, fresh_owner, need, pin, read_bytes, stable_json, write_new
from e424_model import (REGISTERED, TRUE, Panel, Ranker, metrics, positive_nll, score_panel, torch_policy,
                        update_tape)
from e424_stage import METRIC_FIELDS, verify_metrics, verify_selection as parent_selection, zip_arrays
from e428_driver import (AUX, BASE, CONSTANT_FIELDS, NATIVE_PARENT_SELECTION, NATIVE_RUNTIME, NATIVE_SCHEDULE,
                         NATIVE_TWINS, PARENT_STAGE, PROSPECT_SHA,
                         PROVENANCE_FIELDS, REPORT_FIELDS, SOURCE_STAGE, STUDY, _SELECTED, _STOPPED,
                         arm_roster, fp32_bits, read_states, role_pins, runtime, runtime_receipt, state_commit,
                         state_name, torch, verify_driver)
from e428_objective import LAMBDAS, common_choice, loss as auxiliary_loss, packed_updates, read_targets, twin_tuning
from match_e428_pairs import ROLES, add_options, read_panel

TWIN_METRICS = {"strict_exclusive_both", "strict_and_complete_at_3"}
FIT_METRICS = METRIC_FIELDS | TWIN_METRICS


def fit_once(train_device, tuning_device, tuning_pairs, schedule, seed, rate, tape, device,
             arm=BASE, strength=None):
    model = Ranker(TRUE, seed, schedule, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, betas=(.9, .98),
                                  eps=1e-8, weight_decay=.01, foreach=False, fused=False)
    for rows, packet in tape:
        q, k, kinds, live, positive = train_device.training_batch(rows, train_device.corpus.supports)
        optimizer.zero_grad(set_to_none=True)
        scores = model(q, k, kinds)
        loss = positive_nll(scores, live, positive)
        if arm in AUX and packet[2]:
            loss = loss + strength * auxiliary_loss(torch, scores, packet, arm)
        loss.backward()
        optimizer.step()
    state = model.checkpoint()
    logits = score_panel(model, tuning_device, schedule.batch)
    out = metrics(tuning_device.corpus, logits)
    out.update(twin_tuning(logits, tuning_device.corpus.offsets, tuning_device.corpus.supports, tuning_pairs))
    return state, logits, out


def exact_tape(fit, targets, cfg, seed, age, exposure):
    rows = update_tape(fit.scope.questions, cfg, seed)
    parent_pin = digest(encode([batch.tolist() for batch in rows]))
    need(exposure == {"seed": seed, "updates": len(rows), "queries_exposed": sum(map(len, rows)),
                      "update_tape_sha256": parent_pin}, "e428-parent-full-tape-parity")
    prefix = rows[:age]
    tape = [(batch, packed_updates(batch, targets)) for batch in prefix]
    mask_commit = digest(encode([
        [[array.tolist() for array in packet[0]], packet[1].tolist(), packet[2]] for _, packet in tape
    ]))
    count = {"seed": seed, "updates": len(tape), "query_exposures": sum(map(len, prefix)),
             "active_query_exposures": sum(packet[2] for _, packet in tape),
             "batches_with_twin": sum(bool(packet[2]) for _, packet in tape),
             "directed_comparisons": sum(len(packet[1]) for _, packet in tape),
             "update_tape_sha256": digest(encode([batch.tolist() for batch in prefix])),
             "parent_full_tape_sha256": parent_pin, "auxiliary_roster_sha256": mask_commit}
    need(count["active_query_exposures"] > 0 and count["directed_comparisons"] > 0, "e428-empty-auxiliary-exposure")
    return tape, count


def run_training(fit, tuning, fit_targets, tuning_pairs, parent, parent_states, cfg, device):
    current = runtime(device)
    need(fit.scope.role == "fit" and tuning.scope.role == "tuning"
         and set(fit.groups).isdisjoint(tuning.groups) and parent["fit"] == fit.pins and parent["tuning"] == tuning.pins,
         "e428-parent-training-role-identity")
    need(parent["device_type"] == device, "e428-parent-device-type")
    need(fit_targets and tuning_pairs, "e428-empty-auxiliary-role")
    learn = parent["choices"][TRUE]
    rate, age = learn["rate"], learn["age"]
    need(rate in cfg.rates and age in cfg.ages, "e428-parent-rate-age")
    torch_policy()
    train_device, tuning_device = Panel(fit, device), Panel(tuning, device)
    base, checked, tapes, base_states, exposure = {}, [], {}, {}, []
    ancestor_grid = {(r["arm"], r["seed"], r["rate"], r["age"]): {k: r[k] for k in METRIC_FIELDS}
                     for r in parent["tuning_grid"]}
    ancestor_states = {(r["arm"], r["seed"]): r["state_sha256"] for r in parent["checkpoints"]}

    # Every E424 baseline must pass before the first extra-loss optimizer step.
    for seed, original in zip(cfg.seeds, parent["matched_exposure"], strict=True):
        tape, tape_record = exact_tape(fit, fit_targets, cfg, seed, age, original)
        tapes[seed] = tape
        exposure.append(tape_record)
        state, logits, tune = fit_once(train_device, tuning_device, tuning_pairs, cfg,
                                      seed, rate, tape, device)
        old = parent_states[TRUE, seed]
        need(all(fp32_bits(state[param], old[param]) for param in ("u", "v")),
             "e428-parent-selected-weight-parity")
        archived_model = Ranker(TRUE, seed, cfg, device, arrays=old)
        archived_logits = score_panel(archived_model, tuning_device, cfg.batch)
        need(fp32_bits(logits, archived_logits), "e428-parent-selected-logit-parity")
        expected = ancestor_grid[TRUE, seed, rate, age]
        need(all(expected[name] == tune[name] for name in METRIC_FIELDS), "e428-parent-selected-tuning-parity")
        base[seed] = tune
        base_states[BASE, seed] = state
        checked.append({"seed": seed, "weights_bit_exact": True, "tuning_logits_bit_exact": True,
                        "selected_tuning_metrics_exact": True,
                        "archived_state_sha256": ancestor_states[TRUE, seed], "state_arrays_sha256": state_commit(state),
                        "tuning_logits_sha256": digest(logits.astype("<f4", copy=False).tobytes())})

    grid, grid_states = {}, {}
    for arm in AUX:
        for strength in LAMBDAS:
            for seed in cfg.seeds:
                state, _, tune = fit_once(train_device, tuning_device, tuning_pairs, cfg, seed,
                                           rate, tapes[seed], device, arm, strength)
                grid[arm, strength, seed] = tune
                grid_states[arm, strength, seed] = state
    chosen = common_choice(base, grid, cfg.seeds)
    status = _SELECTED if chosen is not None else _STOPPED
    states = {}
    if chosen is not None:
        states = {**base_states, **{(arm, seed): grid_states[arm, chosen, seed] for arm in AUX for seed in cfg.seeds}}
    return {"status": status, "chosen_lambda": chosen, "schedule": {"rate": rate, "age": age, "batch": cfg.batch},
            "runtime": current, "base_replay": checked, "matched_exposure": exposure,
            "tuning_nll_only": [{"seed": seed, **base[seed]} for seed in cfg.seeds],
            "tuning_grid": [{"arm": a, "lambda": strength, "seed": s, **tune}
                            for (a, strength, s), tune in grid.items()]}, states


def save_fit(output, report, chosen_state_map, provenance):
    need(set(report) == REPORT_FIELDS and set(provenance) == PROVENANCE_FIELDS
         and report["status"] in (_SELECTED, _STOPPED)
         and bool(chosen_state_map) == (report["status"] == _SELECTED), "e428-fit-result-closure")
    fresh_owner(output)
    states = []
    if chosen_state_map:
        folder = output / "checkpoints"
        fresh_owner(folder)
        for (arm, seed), state in chosen_state_map.items():
            filename = state_name(arm, seed)
            sha = write_new(folder / filename, zip_arrays(state))
            states.append({"arm": arm, "seed": seed, "filename": filename, "state_sha256": sha,
                           "array_sha256": state_commit(state)})
    safe = {"study": STUDY, "protocol_sha256": PROSPECT_SHA, "pre_fit_stage_sha256": SOURCE_STAGE,
            "parent_stage_sha256": PARENT_STAGE, "native_dev_opened": False, "states": states, **report, **provenance}
    return write_new(output / "selection.safe.json", encode(safe))


def tuning_row(row, identity):
    need(type(row) is dict and set(row) == set(identity) | FIT_METRICS
         and all(row[key] == val for key, val in identity.items()), "e428-selection-tuning-coordinate")
    ordinary = verify_metrics({name: row[name] for name in METRIC_FIELDS})
    strict, joint = [row[name] for name in ("strict_exclusive_both", "strict_and_complete_at_3")]
    need(all(type(v) in (float, int) and math.isfinite(v) for v in (strict, joint))
         and 0 <= joint <= strict <= 1, "e428-selection-twin-metric")
    return {**ordinary, "strict_exclusive_both": strict, "strict_and_complete_at_3": joint}


def verify_replay(seal, cfg, fits):
    replay, exposure = seal["base_replay"], seal["matched_exposure"]
    need(type(replay) is list and type(exposure) is list and len(replay) == len(exposure) == len(cfg.seeds),
         "e428-selection-replay-denominator")
    expected_fields = {"seed", "weights_bit_exact", "tuning_logits_bit_exact", "selected_tuning_metrics_exact",
                       "archived_state_sha256", "state_arrays_sha256", "tuning_logits_sha256"}
    numeric = {"updates", "query_exposures", "active_query_exposures", "batches_with_twin", "directed_comparisons"}
    hashes = {"update_tape_sha256", "parent_full_tape_sha256", "auxiliary_roster_sha256"}
    age = seal["schedule"]["age"]
    per_epoch = (fits.questions + cfg.batch - 1) // cfg.batch
    epochs, tail = divmod(age, per_epoch)
    for seed, row, tape in zip(cfg.seeds, replay, exposure, strict=True):
        need(type(row) is dict and set(row) == expected_fields and row["seed"] == seed
             and all(row[k] is True for k in ("weights_bit_exact", "tuning_logits_bit_exact",
                                             "selected_tuning_metrics_exact"))
             and all(pin(row[k]) for k in ("archived_state_sha256", "state_arrays_sha256", "tuning_logits_sha256")),
             "e428-selection-replay-parity")
        need(type(tape) is dict and set(tape) == {"seed"} | numeric | hashes and tape["seed"] == seed
             and all(type(tape[k]) is int and tape[k] > 0 for k in numeric)
             and tape["updates"] == age and tape["query_exposures"] == epochs * fits.questions + tail * cfg.batch
             and tape["active_query_exposures"] <= tape["query_exposures"]
             and tape["batches_with_twin"] <= min(age, tape["active_query_exposures"])
             and tape["active_query_exposures"] <= tape["directed_comparisons"] <= 9 * tape["active_query_exposures"]
             and all(pin(tape[k]) for k in hashes), "e428-selection-matched-exposure")


def read_fit(path, want, driver_pin, cfg, fit_scope, tuning_scope):
    need(path.is_dir() and not path.is_symlink() and stat.S_IMODE(path.stat().st_mode) == 0o700,
         "e428-private-fit-directory")
    value = stable_json(read_bytes(path / "selection.safe.json", want, 1024 * 1024))
    need(type(value) is dict and set(value) == REPORT_FIELDS | PROVENANCE_FIELDS | CONSTANT_FIELDS
         and value["study"] == STUDY and value["protocol_sha256"] == PROSPECT_SHA
         and value["pre_fit_stage_sha256"] == SOURCE_STAGE and value["parent_stage_sha256"] == PARENT_STAGE
         and value["driver_sha256"] == driver_pin and pin(value["parent_selection_sha256"])
         and value["native_dev_opened"] is False, "e428-selection-source-binding")
    need(value["status"] == _SELECTED and {item.name for item in path.iterdir()} ==
         {"selection.safe.json", "checkpoints"}, "e428-selection-not-admitted")
    for scope in (fit_scope, tuning_scope):
        role_pins(value[scope.role], scope)
    runtime_receipt(value["runtime"])
    if fit_scope == NATIVE["fit"] and tuning_scope == NATIVE["tuning"]:
        need(all(value[role]["twin_role_receipt_sha256"] == NATIVE_TWINS[role][0] for role in ROLES),
             "e428-official-qualified-twins-pin")
        need(value["parent_selection_sha256"] == NATIVE_PARENT_SELECTION
             and value["schedule"] == NATIVE_SCHEDULE, "e428-official-inherited-selection")
        need(all(value["runtime"][k] == v for k, v in NATIVE_RUNTIME.items()),
             "e428-official-inherited-runtime")
    schedule = value["schedule"]
    need(set(schedule) == {"rate", "age", "batch"} and schedule["rate"] in cfg.rates
         and schedule["age"] in cfg.ages and schedule["batch"] == cfg.batch, "e428-selection-schedule")
    verify_replay(value, cfg, fit_scope)
    base, grid = value["tuning_nll_only"], value["tuning_grid"]
    coordinates = [(a, lam, s) for a in AUX for lam in LAMBDAS for s in cfg.seeds]
    need(type(base) is list and type(grid) is list and len(base) == len(cfg.seeds)
         and len(grid) == len(coordinates), "e428-selection-grid-denominator")
    tab_base = {seed: tuning_row(row, {"seed": seed}) for seed, row in zip(cfg.seeds, base, strict=True)}
    tab_grid = {(a, lam, s): tuning_row(row, {"arm": a, "lambda": lam, "seed": s})
                for (a, lam, s), row in zip(coordinates, grid, strict=True)}
    chosen = common_choice(tab_base, tab_grid, cfg.seeds)
    need(chosen is not None and chosen == value["chosen_lambda"], "e428-selection-grid-choice")
    states = read_states(path / "checkpoints", value["states"], cfg)
    for row in value["base_replay"]:
        need(state_commit(states[BASE, row["seed"]]) == row["state_arrays_sha256"], "e428-archive-base-commit")
    return value, states


def main(args):
    verify_driver(args.driver_sha256)
    environment = runtime(args.device)
    need(all(environment[k] == v for k, v in NATIVE_RUNTIME.items()), "e428-official-inherited-runtime")
    need(args.parent_selection_sha256 == NATIVE_PARENT_SELECTION, "e428-official-inherited-selection")
    if args.expected_cuda_device:
        need(environment["device_name"] == args.expected_cuda_device, "e428-physical-device-name")
    for role in ROLES:
        need(getattr(args, f"{role}_twins_sha256") == NATIVE_TWINS[role][0],
             "e428-official-qualified-twins-pin")
    fit, tuning = (read_panel(args, role) for role in ROLES)
    fit_targets, fit_pairs = read_targets(args.fit_twins_dir, args.fit_twins_sha256, fit)
    tune_targets, tuning_pairs = read_targets(args.tuning_twins_dir, args.tuning_twins_sha256, tuning)
    for panel, targets, pairs in ((fit, fit_targets, fit_pairs), (tuning, tune_targets, tuning_pairs)):
        count = (len(pairs), len({panel.groups[pair["left"]] for pair in pairs}),
                 sum(len(t.own) * len(t.rival) for t in targets.values()))
        need(count == NATIVE_TWINS[panel.scope.role][1:], "e428-exact-qualified-twins-census")
    parent, states = parent_selection(args.parent_selection_dir, args.parent_selection_sha256,
                                      REGISTERED, PARENT_STAGE, NATIVE["fit"], NATIVE["tuning"])
    need(parent["choices"][TRUE] == {"rate": NATIVE_SCHEDULE["rate"], "age": NATIVE_SCHEDULE["age"]},
         "e428-official-inherited-selection")
    report, selected = run_training(fit, tuning, fit_targets, tuning_pairs, parent, states, REGISTERED, args.device)
    provenance = {"driver_sha256": args.driver_sha256, "parent_selection_sha256": args.parent_selection_sha256,
                  "fit": {"numeric": fit.pins, "twin_role_receipt_sha256": args.fit_twins_sha256},
                  "tuning": {"numeric": tuning.pins, "twin_role_receipt_sha256": args.tuning_twins_sha256}}
    print(save_fit(args.output, report, selected, provenance))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ROLES:
        add_options(parser, name, "twins")
    for name in ("parent-selection-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("driver-sha256", "parent-selection-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--expected-cuda-device")
    try:
        main(parser.parse_args())
    except Stop as error:
        raise SystemExit(str(error)) from None
    except (OSError, KeyError, TypeError, ValueError, RuntimeError):
        raise SystemExit("e428-fit-input-runtime-or-custody") from None
