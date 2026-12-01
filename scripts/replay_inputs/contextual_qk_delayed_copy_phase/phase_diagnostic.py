"""Locked, fixed-weight delayed-copy phase and nested-context diagnostic."""
from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import file_digest, sha256
import importlib.util
import json
import os
from pathlib import Path
import sys
from time import perf_counter, process_time, time

import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "phase-protocol.json"
EXECUTION = HERE / "phase-execution-lock.json"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def write(path, data):
    with path.open("x") as handle:
        json.dump(data, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def require(predicate, reason):
    if not predicate:
        raise ValueError(reason)


def check_source(parent):
    config = read(PROTOCOL)
    expected = read(EXECUTION)
    require(expected == {"code_sha256": digest(Path(__file__)), "protocol_sha256": digest(PROTOCOL)},
            "Diagnostic source differs from the prospective lock")
    require(all(digest(parent / name) == pin for name, pin in config["parent_files_sha256"].items()),
            "Parent source and results do not match the frozen experiment")
    return config


def seeded_data(config):
    plan = config["new_data"]
    width = plan["width_wide"]
    rng = np.random.default_rng(np.random.SeedSequence([628011, plan["seed"], plan["split"], width, 1]))
    # Reproduce task 1's draw order, including the overwritten initial filler draw.
    rows = rng.integers(56, 64, (plan["episodes"], width), dtype=np.uint8)
    rows[:, 0] = 65
    rows[:, 1:-1] = rng.integers(8, size=(plan["episodes"], width-2))
    delays = rng.integers(4, 20, size=plan["episodes"])
    rows[:, -1] = 40 + delays - 4
    y = rows[np.arange(len(rows)), width-1-delays]
    short = rows[:, -plan["width_short"]:].copy()
    short[:, 0] = 65
    return rows, short, y, delays


def verify_copy_invariants(wide, short, y, delays, config):
    n = config["new_data"]["episodes"]
    require((wide.shape, short.shape, y.shape, delays.shape) == ((n, 80), (n, 48), (n,), (n,)),
            "Unexpected delayed-copy input geometry")
    require(np.all(wide[:, 0] == 65) and np.all(short[:, 0] == 65)
            and np.array_equal(wide[:, -47:], short[:, 1:]), "Marker or exact shared suffix differs")
    position_wide, position_short = 79-delays, 47-delays
    pairs = np.arange(n)
    require(np.array_equal(wide[:, -1], short[:, -1]) and np.array_equal(short[:, -1], 40+delays-4)
            and np.array_equal(wide[pairs, position_wide], y) and np.array_equal(short[pairs, position_short], y)
            and set(delays.tolist()) == set(range(4, 20)), "Delay, event, or target differs")
    return {"copies": n, "exact_suffix_tokens_per_episode": 47,
            "wide_author_marker_index": 0, "short_inserted_marker_index": 0,
            "replaced_original_token_index_in_short": 32,
            "delays": {str(delay): int(np.count_nonzero(delays == delay)) for delay in range(4, 20)},
            "copy_event_indices_wide": [int(position_wide.min()), int(position_wide.max())],
            "copy_event_indices_short": [int(position_short.min()), int(position_short.max())]}


def fresh_checks(parent, wide, short):
    root = parent / "locked-v1"
    manifest = read(root / "manifest.json")
    new = {len(b[0]): {a.tobytes() for a in b} for b in (wide, short)}
    require(all(len(rows) == len(wide) for rows in new.values()), "Fresh generated episodes duplicate exactly")
    audit = {}
    for name, pin in manifest["arrays"].items():
        old = root / name
        require(digest(old) == pin["sha256"], "Parent generated array archive changed")
        with np.load(old, allow_pickle=False) as prior:
            compare = {a.tobytes() for k in prior.files if k.endswith("_inputs") for a in prior[k]}
        width, = {len(row) for row in compare}
        overlap = len(new[width] & compare)
        require(overlap == 0, "Fresh panel exactly reused a prior seen input")
        audit[name] = overlap
    return audit


def checkpoint_pins(parent, config):
    root = parent / "locked-v1"
    admissible_path = root / "final-test" / "fit-admission.json"
    admissible = read(admissible_path)
    pins = {}
    for seed in config["seeds"]:
        for arm in config["arms"]:
            key = f"{arm}-{seed}"
            receipt = root / "fits" / key / "fit-receipt.json"
            f = read(receipt)
            require(digest(receipt) == admissible[key] and f["seed"] == seed and f["arm"] == arm
                    and f["manifest_sha256"] == digest(root / "manifest.json") and not f["test_opened"],
                    "Checkpoint origin differs")
            pins[key] = {"fit_receipt_sha256": admissible[key],
                         "checkpoint_sha256": f["trace"][str(config["checkpoint_step"])]["checkpoint_sha256"]}
    return pins


def freeze(parent, output, config):
    require("torch" not in sys.modules, "Freeze must not import model runtime")
    wide, short, labels, delays = seeded_data(config)
    invariants = verify_copy_invariants(wide, short, labels, delays, config)
    overlap = fresh_checks(parent, wide, short)
    fit_pins = checkpoint_pins(parent, config)
    output.mkdir(mode=0o700)
    archive = output / "fresh-delayed-copy.npz"
    with archive.open("xb") as stream:
        np.savez(stream, wide=wide, short=short, labels=labels, delays=delays)
    write(output / "input-seal.json", {
        "execution_lock_sha256": digest(EXECUTION), "archive_sha256": digest(archive),
        "tensor_sha256": {name: sha256(a.tobytes()).hexdigest()
                          for name, a in (("wide", wide), ("short", short), ("labels", labels), ("delays", delays))},
        "generated_copy_invariants": invariants, "parent_exact_input_overlaps": overlap,
        "fits": fit_pins, "numpy": np.__version__, "models_forwarded": 0})
    print("Sealed 1024 fresh delayed-copy episodes and 15 model checkpoints without any model forward.")


def load_parent(parent):
    loader = importlib.util.spec_from_file_location("frozen_parent_contextual_qk", parent / "runner.py")
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


@contextmanager
def replace_position(net, translated, offset):
    original = net.position
    translated.offset = offset
    net.position = translated
    try:
        yield
    finally:
        net.position = original


def make_phase_path(net, torch):
    from kam.transformer.positional_controls import TranslatedSinusoid
    original = net.position.table
    require(original.shape == (80, net.config.d_model), "Parent position table differs")
    translated = TranslatedSinusoid(net.config.d_model, minimum=-32, maximum=80)
    with torch.no_grad():
        translated.table[32:].copy_(original)
        left = original[torch.arange(32, 0, -1)].clone()
        left[:, 0::2].neg_()
        translated.table[:32].copy_(left)
    return translated


def outcomes(model, inputs, labels, torch, batch):
    before, cpu_before = perf_counter(), process_time()
    with torch.inference_mode():
        raw = torch.cat([model(x)[:, -1, :8].log_softmax(-1) for x in inputs.split(batch)])
    score = raw.cpu().numpy()
    return {"right": (score.argmax(-1) == labels),
            "loss": -score[np.arange(len(labels)), labels],
            "seconds": {"wall": perf_counter()-before, "process_cpu": process_time()-cpu_before}}


def bootstrap(values, config):
    rng = np.random.default_rng(2839477)
    n, s = config["new_data"]["episodes"], len(config["seeds"])
    si = rng.integers(0, s, size=(8192, s))
    ei = rng.integers(0, n, size=(8192, n))

    def compare(terms):
        contrasts = sum(sign * np.asarray([values[arm, seed, row]["right"] for seed in config["seeds"]],
                                           dtype=np.int16) for sign, arm, row in terms)
        boot = contrasts[si[:, :, None], ei[:, None, :]].mean((1, 2))
        seed_delta = contrasts.mean(1)
        return {"delta": float(contrasts.mean()), "paired_95pct": np.quantile(boot, [.025, .975]).tolist(),
                "seed_deltas": seed_delta.tolist(), "positive_seeds": int(np.count_nonzero(seed_delta > 0))}

    def row(arm, control):
        def gain(condition):
            return [(1, arm, condition), (-1, control, condition)]
        def contrast(final, prior):
            return compare(gain(final) + [(-w, a, c) for w, a, c in gain(prior)])
        return {"gains": {condition: compare(gain(condition)) for condition in config["conditions"]},
                "short_native_minus_wide_native": contrast("short_native", "wide_native"),
                "wide_aligned_minus_wide_native": contrast("wide_aligned", "wide_native"),
                "short_native_minus_wide_aligned": contrast("short_native", "wide_aligned"),
                "short_native_minus_short_shifted": contrast("short_native", "short_shifted"),
                "short_shifted_minus_wide_native": contrast("short_shifted", "wide_native")}

    primary = row("T4", "T0")
    short, wide = (primary["gains"][name]["delta"] for name in ("short_native", "wide_native"))
    observed, shifted = (primary[name] for name in ("short_native_minus_wide_native",
                                                    "wide_aligned_minus_wide_native"))
    acc_t4_shift = compare([(1, "T4", "wide_aligned"), (-1, "T4", "wide_native")])
    acc_t0_shift = compare([(1, "T0", "wide_aligned"), (-1, "T0", "wide_native")])
    eligible = short >= .03 and wide <= 0 and observed["delta"] >= .03 and observed["paired_95pct"][0] > 0
    pass_shift = shifted["delta"] >= .03 and shifted["paired_95pct"][0] > 0 and shifted["positive_seeds"] >= 2
    return {"primary_T4_minus_T0": primary, "reproduced_pattern": eligible,
        "support_for_phase_contribution": eligible and pass_shift and acc_t4_shift["delta"] > 0,
        "wide_phase_recovery_fraction_if_patterned_denominator_positive":
            shifted["delta"]/observed["delta"] if observed["delta"] > 0 else None,
        "T4_absolute_wide_phase_shift": acc_t4_shift, "T0_absolute_wide_phase_shift": acc_t0_shift,
        "secondary_T3_minus_T0": row("T3", "T0"), "secondary_K2_minus_K1": row("K2", "K1")}


def score(parent, work, config):
    require(not (work / "result.json").exists(), "Result already exists")
    seal_path = work / "input-seal.json"
    seal = read(seal_path)
    n = config["new_data"]["episodes"]
    require(seal["models_forwarded"] == 0 and seal["execution_lock_sha256"] == digest(EXECUTION)
            and seal["numpy"] == np.__version__, "Prepared data seal differs")
    require(seal["fits"] == checkpoint_pins(parent, config), "Checkpoint attestations differ")
    base = parent / "locked-v1"
    snapshots = {key: base / "fits" / key / f"{config['checkpoint_step']}.pt" for key in seal["fits"]}
    require(all(digest(path) == seal["fits"][key]["checkpoint_sha256"] for key, path in snapshots.items()),
            "Final checkpoint hash differs before any forward")
    archive = work / "fresh-delayed-copy.npz"
    require(digest(archive) == seal["archive_sha256"], "Prepared episode archive differs")
    with np.load(archive, allow_pickle=False) as arrays:
        wide, short, labels, delays = [arrays[name] for name in ("wide", "short", "labels", "delays")]
    require(verify_copy_invariants(wide, short, labels, delays, config) == seal["generated_copy_invariants"],
            "Delayed-copy alignment differs")
    r = load_parent(parent)
    torch = r.torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    original = r.verify_execution()
    r.fit_manifest(base)
    new = config["new_data"]
    rng = np.random.default_rng(np.random.SeedSequence([628011, new["seed"], new["split"], 80, 1]))
    seen, check_labels = r.base.sample(1, n, 80, rng)
    require(np.array_equal(seen, wide) and np.array_equal(check_labels, labels),
            "Independent data-only construction differs from parent generator")
    condition_input = {80: torch.from_numpy(wide).long(), 48: torch.from_numpy(short).long()}
    values, parity = {}, {}
    run_load, started, started_cpu = os.getloadavg(), perf_counter(), process_time()
    start_epoch = time()
    for seed in config["seeds"]:
        for arm in config["arms"]:
            key = f"{arm}-{seed}"
            net = r.create(original, seed, arm).eval()
            state = torch.load(snapshots[key], map_location="cpu", weights_only=True)
            require(state["step"] == config["checkpoint_step"] and
                    state["manifest_sha256"] == digest(base / "manifest.json"), "Checkpoint integration differs")
            net.load_state_dict(state["model"])
            state_pin = r.init_hash(net)
            translated = make_phase_path(net, torch)
            fixture = condition_input[80][:2]
            with torch.inference_mode():
                native = net(fixture)
                with replace_position(net, translated, 0):
                    aligned_zero = net(fixture)
            require(torch.equal(native, aligned_zero), "Phase-zero wrapper changes model output")
            parity[key] = True
            for condition, data in config["conditions"].items():
                width, offset = data["width"], data["offset"]
                require(offset == data["marker_phase"] and width - 1 + offset == data["query_phase"],
                        "Token-to-phase convention differs")
                with replace_position(net, translated, offset):
                    values[arm, seed, condition] = outcomes(
                        net, condition_input[width], labels, torch, config["cost"]["batch"])
            require(state_pin == r.init_hash(net), "A fixed-weight run changed the model state")
        print("Scored fixed-weight delayed-copy conditions for one seed.", flush=True)
    wall, cpu = perf_counter()-started, process_time()-started_cpu
    analysis = bootstrap(values, config)
    by_arm = {arm: {condition: {
        "accuracy_by_seed": [float(values[arm, seed, condition]["right"].mean()) for seed in config["seeds"]],
        "nll_by_seed": [float(values[arm, seed, condition]["loss"].mean()) for seed in config["seeds"]],
        "seconds_by_seed": [values[arm, seed, condition]["seconds"] for seed in config["seeds"]]}
        for condition in config["conditions"]} for arm in config["arms"]}
    write(work / "result.json", {"input_seal_sha256": digest(seal_path), "decisions": analysis,
          "by_arm": by_arm, "phase_zero_bitwise_parity": parity, "runtime": r.runtime(),
          "timing": {"start_epoch_seconds": start_epoch, "host_load_start": run_load,
                     "host_load_end": os.getloadavg(), "scoring_and_fidelity_wall_seconds": wall,
                     "scoring_and_fidelity_process_cpu_seconds": cpu}})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "score"))
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    config = check_source(args.parent)
    if args.phase == "freeze":
        freeze(args.parent, args.work, config)
    else:
        score(args.parent, args.work, config)


if __name__ == "__main__":
    main()
