"""Fit-lock and grade the registered generated distinct-source top-four protocol."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
import math
import os
from pathlib import Path

import torch

import topk_core as core
import topk_metrics as metrics


PROTOCOL = "4c1cb6006cbd15f41f0ebe18ad401b4092efd508d568fda11001e9a5dc908584"
STUDY = "kam-distinct-source-topk-v1"
BATCH = 128
DEV_SEED = 819099
AGE_SET = (0, 16, 64, 256)


def canon(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(raw):
    return sha256(raw).hexdigest()


def read_pinned(path, pin):
    core.require(type(pin) is str and len(pin) == 64 and all(ch in "0123456789abcdef" for ch in pin), "an independent SHA-256 is needed")
    raw = path.read_bytes()
    core.require(digest(raw) == pin, "a phase input failed exact SHA-256 authentication")
    return raw


def write_once(path, raw):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return digest(raw)


def source_pins():
    root = Path(__file__).resolve().parent
    return {name: digest((root / name).read_bytes()) for name in ("topk_core.py", "topk_metrics.py", "run_trial.py", "fixture_topk.py")}


def train_seed(seed, ages, batch_size, on_saved):
    require_steps = bool(ages) and ages[0] == 0 and tuple(ages) == tuple(sorted(set(ages))) and ages[-1] >= 1
    core.require(require_steps and batch_size > 0, "invalid development or registered training schedule")
    bank = core.draw_bank(seed, "training", ages[-1] * batch_size)
    core.exact_oracle(bank)
    layout = core.make_layout(bank, "id")
    initial = core.init_matrix(seed)
    initial_pin = digest(initial.numpy().astype("<f8", copy=False).tobytes())
    training_pin, trajectory = bank.sha(), {}
    with torch.enable_grad():
        for arm in core.ARMS:
            matrix = initial.clone().requires_grad_(True)
            adam = core.optimizer(matrix)
            on_saved(seed, arm, 0, matrix, None)
            losses = []
            for count in range(1, ages[-1] + 1):
                batch = slice((count - 1) * batch_size, count * batch_size)
                loss = core.step(matrix, adam, bank[batch], layout[batch], arm)
                losses.append(loss)
                core.require(math.isfinite(loss), "training produced nonfinite target NLL")
                if count in ages:
                    core.require(bool(torch.isfinite(matrix).all()), "training produced nonfinite score coefficients")
                    on_saved(seed, arm, count, matrix, adam if count == metrics.STEP_AGE else None)
            trajectory[arm] = {"first_batch_target_nll": losses[0], "last_batch_target_nll": losses[-1]}
    return {"seed": seed, "fit_bank_sha256": training_pin, "initial_matrix_sha256": initial_pin, "fit_families": len(bank),
            "diagnostics": trajectory}


def singleton_parity(matrix, sample):
    scores = core.key_scores(matrix, sample.bank)
    values = sample.bank.values
    for layout in sample.layouts["singleton"]:
        outputs = [core.sparse_read(scores, values, layout, arm) for arm in core.ARMS]
        core.require(all(torch.equal(outputs[0].logits, item.logits) and torch.equal(outputs[0].groups, item.groups)
                         for item in outputs[1:]), "all policies must agree bitwise on a common-weight singleton bank")


def development(output):
    from fixture_topk import guards

    checks = guards()
    # The development runner never calls make_held/grade_seed and uses a disjoint seed.
    trajectory = train_seed(DEV_SEED, (0, 2, 4), 16, lambda *_: None)
    independent = metrics.panel(DEV_SEED, "development-singleton", ("singleton",), 32)
    singleton_parity(core.init_matrix(DEV_SEED), independent)
    core.require(all(checks.values()), "generated development guards did not pass")
    record = {"study": STUDY, "phase": "development_exact_guards_v1", "protocol_sha256": PROTOCOL,
              "implementation_sha256": source_pins(), "fixture_checks": checks, "separate_development_seed": DEV_SEED,
              "only_development_fit": trajectory, "registered_fits_opened": False, "main_held_opened": False,
              "ready_for_main_fit": True}
    print(write_once(output, canon(record)), output.name)


def verify_dev(path, pin):
    record = json.loads(read_pinned(path, pin))
    core.require(record["study"] == STUDY and record["phase"] == "development_exact_guards_v1"
                 and record["protocol_sha256"] == PROTOCOL and record["implementation_sha256"] == source_pins()
                 and record["separate_development_seed"] == DEV_SEED and record["ready_for_main_fit"] is True
                 and record["main_held_opened"] is record["registered_fits_opened"] is False
                 and bool(record["fixture_checks"]) and all(value is True for value in record["fixture_checks"].values()),
                 "development did not authorize these exact code and protocol bytes")


def checkpoint_name(seed, arm, age):
    return f"score-{seed}-{arm}-{age:03d}.pt"


def fit(directory, dev_path, dev_pin):
    verify_dev(dev_path, dev_pin)
    directory.mkdir(mode=0o700, exist_ok=False)
    seals = {}

    def save(seed, arm, age, matrix, adam):
        state = {"study": STUDY, "seed": seed, "arm": arm, "age": age,
                 "matrix": matrix.detach().clone(), "optimizer": adam.state_dict() if adam is not None else None}
        stream = BytesIO()
        torch.save(state, stream)
        name = checkpoint_name(seed, arm, age)
        seals[name] = write_once(directory / name, stream.getvalue())

    training = [train_seed(seed, AGE_SET, BATCH, save) for seed in metrics.SEEDS]
    core.require(len(set(record["fit_bank_sha256"] for record in training)) == len(metrics.SEEDS), "paired fit seed roles are duplicated")
    lock = {"study": STUDY, "phase": "fit_lock_v1", "protocol_sha256": PROTOCOL, "implementation_sha256": source_pins(),
            "development_receipt_sha256": dev_pin, "fits": training, "arms": core.ARMS, "checkpoint_ages": AGE_SET,
            "batch_families": BATCH, "optimizer_tape_age": metrics.STEP_AGE, "checkpoints_sha256": seals,
            "main_held_opened": False, "seed_order": metrics.SEEDS}
    print(write_once(directory / "fit-lock.json", canon(lock)), "fit-lock.json")


def verify_adam(tape):
    core.require(type(tape) is dict and set(tape) == {"state", "param_groups"} and set(tape["state"]) == {0}
                 and len(tape["param_groups"]) == 1, "age 64 AdamW state is incomplete")
    state = tape["state"][0]
    group = tape["param_groups"][0]
    core.require(set(state) == {"step", "exp_avg", "exp_avg_sq"} and float(state["step"]) == metrics.STEP_AGE
                 and all(x.shape == (core.D, core.D) and x.dtype == torch.float64 and bool(torch.isfinite(x).all())
                         for x in (state["exp_avg"], state["exp_avg_sq"])) and bool((state["exp_avg_sq"] >= 0.).all())
                 and group["lr"] == .03 and tuple(group["betas"]) == (.9, .999) and group["weight_decay"] == .001
                 and group["params"] == [0] and group["foreach"] is False and group["fused"] is False,
                 "age 64 state differs from the registered AdamW continuation")


def open_fits(directory, lock_pin):
    lock = json.loads(read_pinned(directory / "fit-lock.json", lock_pin))
    meta = {"study": STUDY, "phase": "fit_lock_v1", "protocol_sha256": PROTOCOL, "implementation_sha256": source_pins(),
            "arms": list(core.ARMS), "checkpoint_ages": list(AGE_SET), "batch_families": BATCH,
            "optimizer_tape_age": metrics.STEP_AGE, "main_held_opened": False, "seed_order": list(metrics.SEEDS)}
    core.require(all(lock.get(key) == value for key, value in meta.items())
                 and [record["seed"] for record in lock["fits"]] == list(metrics.SEEDS)
                 and all(record["fit_families"] == BATCH * AGE_SET[-1] for record in lock["fits"]), "fit lock differs from registered protocol")
    roster = tuple(product(metrics.SEEDS, core.ARMS, AGE_SET))
    seals = lock["checkpoints_sha256"]
    core.require(set(seals) == {checkpoint_name(*member) for member in roster}, "fit lock does not bind every checkpoint")
    decoded = {seed: {} for seed in metrics.SEEDS}
    for seed, arm, age in roster:
        name = checkpoint_name(seed, arm, age)
        state = torch.load(BytesIO(read_pinned(directory / name, seals[name])), map_location="cpu", weights_only=True)
        core.require((state["study"], state["seed"], state["arm"], state["age"]) == (STUDY, seed, arm, age)
                     and set(state) == {"study", "seed", "arm", "age", "matrix", "optimizer"}
                     and state["matrix"].shape == (core.D, core.D) and state["matrix"].dtype == torch.float64
                     and bool(torch.isfinite(state["matrix"]).all()), "invalid admitted model checkpoint")
        if age == metrics.STEP_AGE:
            verify_adam(state["optimizer"])
        else:
            core.require(state["optimizer"] is None, "optimizer contents outside the registered age")
        decoded[seed][arm, age] = state
    for record in lock["fits"]:
        seed = record["seed"]
        for arm in core.ARMS:
            initial = decoded[seed][arm, 0]["matrix"]
            core.require(torch.equal(initial, core.init_matrix(seed))
                         and digest(initial.numpy().astype("<f8", copy=False).tobytes()) == record["initial_matrix_sha256"],
                         "initial fitted arm scores do not share the pinned paired matrix")
    return decoded, lock


def grade(directory, lock_pin, output):
    core.require(not os.path.lexists(output), "choose a fresh aggregate output before opening held roles")
    fits, lock = open_fits(directory, lock_pin)
    seeds, effects = [], []
    for seed in metrics.SEEDS:
        receipt, pairs = metrics.grade_seed(seed, fits[seed])
        seeds.append(receipt)
        effects.append(pairs)
    fit_inputs = {record["fit_bank_sha256"] for record in lock["fits"]}
    held_inputs = [pin for record in seeds for pin in record["held_panel_sha256"].values()]
    core.require(not fit_inputs.intersection(held_inputs) and len(held_inputs) == len(set(held_inputs)),
                 "registered fit and held generator-role digests must be disjoint")
    result = {"study": STUDY, "phase": "held_aggregate_v1", "protocol_sha256": PROTOCOL, "implementation_sha256": source_pins(),
              "fit_lock_sha256": lock_pin, "development_receipt_sha256": lock["development_receipt_sha256"],
              "generated_only": True, "parameters_per_arm": core.D ** 2, "primary": metrics.primary_intervals(effects),
              "count_only_oracle_strict_twins": 0., "fixed_fits": seeds}
    print(write_once(output, canon(result)), output.name)


def deterministic():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def main():
    os.umask(0o077)
    deterministic()
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    phases = parser.add_subparsers(dest="phase", required=True)
    develop = phases.add_parser("development")
    develop.add_argument("--out", type=Path, required=True)
    train = phases.add_parser("fit")
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--development-receipt", type=Path, required=True)
    train.add_argument("--development-sha256", required=True)
    eval_ = phases.add_parser("grade")
    eval_.add_argument("--fit-dir", type=Path, required=True)
    eval_.add_argument("--fit-lock-sha256", required=True)
    eval_.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    read_pinned(args.protocol, PROTOCOL)
    if args.phase == "development":
        development(args.out)
    elif args.phase == "fit":
        fit(args.out, args.development_receipt, args.development_sha256)
    else:
        grade(args.fit_dir, args.fit_lock_sha256, args.out)


if __name__ == "__main__":
    main()
