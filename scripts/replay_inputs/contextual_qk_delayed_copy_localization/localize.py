"""Prospective input-position localization of the fixed-weight delayed-copy phase effect."""
from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import file_digest, sha256
import importlib.util
import json
import os
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "localization-protocol.json"
EXECUTION = HERE / "execution-lock.json"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def require(condition, issue):
    if not condition:
        raise ValueError(issue)


def bindings(parent, phase_root):
    plan = read(PROTOCOL)
    require(read(EXECUTION) == {"code_sha256": digest(Path(__file__)), "protocol_sha256": digest(PROTOCOL)},
            "Localization execution lock differs")
    require(all(digest(phase_root / n) == expected for n, expected in plan["parent_phase_files_sha256"].items()),
            "Parent phase study differs")
    loader = importlib.util.spec_from_file_location("frozen_phase_diagnostic", phase_root / "phase_diagnostic.py")
    phase = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(phase)
    phase.check_source(parent)
    return plan, phase


def decode_positions(wide, delays, bits):
    require(np.array_equal(delays, wide[:, -1].astype(np.int64) - 36), "Delay code does not name the event")
    rows = np.arange(len(wide))
    assigned = np.full(wide.shape, bits["other"], dtype=np.uint8)
    assigned[:, 0], assigned[:, -1] = bits["marker"], bits["query"]
    assigned[rows, 79 - delays] = bits["event"]
    require(np.all(np.count_nonzero(assigned == bits["other"], axis=1) == 77)
            and all(np.all(np.count_nonzero(assigned == bits[k], axis=1) == 1) for k in ("marker", "query", "event")),
            "Position sets are not the declared partition")
    return assigned


def shifted_positions(labels, subset):
    positions = np.arange(80, dtype=np.int64)[None, :] - 32 * ((labels & subset) != 0)
    require(positions.min() >= -32 and positions.max() <= 79, "Phase outside inherited position table")
    return positions


def condition_name(subset, plan):
    choices = [k for k, bit in plan["strata_bits"].items() if subset & bit]
    return "+".join(choices) if choices else "none"


def geometry_receipts(assigned, plan):
    out = {}
    for subset in range(16):
        positions = shifted_positions(assigned, subset)
        ordered = np.sort(positions, axis=1)
        out[condition_name(subset, plan)] = {
            "mask": subset,
            "rows_with_duplicate_phase": int(np.count_nonzero((np.diff(ordered, axis=1) == 0).any(1))),
            "rows_with_nonmonotone_phase": int(np.count_nonzero((np.diff(positions, axis=1) < 0).any(1))),
            "minimum_phase": int(positions.min()), "maximum_phase": int(positions.max())}
    return out


def freeze(parent, phase_root, work, plan, phase):
    require("torch" not in sys.modules, "Data preparation must not construct a model")
    w, s, y, d = phase.seeded_data(plan)
    geometry = phase.verify_copy_invariants(w, s, y, d, plan)
    prior = phase.fresh_checks(parent, w, s)
    old = phase_root / "frozen-v1" / "fresh-delayed-copy.npz"
    old_lock = read(phase_root / "frozen-v1" / "input-seal.json")
    require(digest(old) == old_lock["archive_sha256"], "Prior generated data differ")
    with np.load(old, allow_pickle=False) as archive:
        prior_wide = {x.tobytes() for x in archive["wide"]}
    reuse = len(prior_wide & {x.tobytes() for x in w})
    require(reuse == 0, "Fresh width-80 stream overlaps the phase/crop study")
    strata = decode_positions(w, d, plan["strata_bits"])
    work.mkdir(mode=0o700)
    archive = work / "wide-inputs.npz"
    with archive.open("xb") as stream:
        np.savez(stream, inputs=w, labels=y, delays=d, strata=strata)
    pins = {"execution_sha256": digest(EXECUTION), "archive_sha256": digest(archive),
            "parent_checkpoint_origins": phase.checkpoint_pins(parent, plan),
            "phase_crop_wide_overlap": reuse, "parent_exact_overlaps": prior, "copy_events": geometry,
            "position_receipts": geometry_receipts(strata, plan), "models_forwarded": 0}
    write(work / "input-seal.json", pins)
    print("Sealed fresh width-80 rows, 16 phase masks, and six checkpoint pins before any model forward.")


@contextmanager
def installed(net, position):
    original = net.position
    net.position = position
    try:
        yield
    finally:
        net.position = original


def indexed_position(torch, table):
    class IndexedSinusoid(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("table", table, persistent=False)
            self.indices = None

        def forward(self, x):
            require(self.indices.shape == x.shape[:2], "Batch positions do not align to input")
            return x + self.table[self.indices].to(dtype=x.dtype)

    return IndexedSinusoid()


def preflight(net, wrapper, translated, inputs, phase_maps, phase, torch):
    expected = torch.ones((80, 80), dtype=torch.bool).triu(1)
    calls = []

    def mask_guard(module, args):
        require(torch.equal(args[1], expected), "Inherited causal mask changed")
        calls.append(True)

    hooks = [block.register_forward_pre_hook(mask_guard) for block in net.blocks]
    try:
        with torch.inference_mode():
            none = net(inputs)
            with phase.replace_position(net, translated, -32):
                full = net(inputs)
            for subset, rows in enumerate(phase_maps):
                wrapper.indices = rows
                with installed(net, wrapper):
                    new = net(inputs)
                require(torch.isfinite(new).all(), "Finite fixture scores required")
                if subset in (0, 15):
                    anchor = none if subset == 0 else full
                    require(torch.equal(anchor.contiguous().view(torch.int32), new.contiguous().view(torch.int32)),
                            "Native or global-shift anchors differ in bits")
    finally:
        for handle in hooks:
            handle.remove()
    require(len(calls) == 18 * len(net.blocks), "Missing causal mask hook calls")
    return {"actual_inherited_mask_checks": len(calls),
            "native_and_full_exact_logit_elements": none.numel()+full.numel()}


def score_condition(net, wrapper, rows, x, labels, torch, batch):
    started, cpu_start = perf_counter(), process_time()
    values = []
    with torch.inference_mode(), installed(net, wrapper):
        for pos in range(0, len(x), batch):
            wrapper.indices = rows[pos:pos+batch]
            values.append(net(x[pos:pos+batch])[:, -1, :8].log_softmax(-1))
    scores = torch.cat(values).cpu().numpy()
    return {"right": scores.argmax(-1) == labels,
            "nll": float(-scores[np.arange(len(labels)), labels].mean()),
            "model_calls": len(values), "token_visits": int(x.numel()),
            "wall_seconds": perf_counter()-started, "cpu_seconds": process_time()-cpu_start}


def decisions(values, plan):
    seeds = plan["seeds"]
    cand = np.asarray([[values["T4", seed, mask]["right"] for seed in seeds] for mask in range(16)], dtype=np.int8)
    ref = np.asarray([[values["T0", seed, mask]["right"] for seed in seeds] for mask in range(16)], dtype=np.int8)
    diff = cand - ref
    fixed = diff.mean(1)
    point = fixed.mean(1)
    rng = np.random.default_rng(3830797)
    ids = rng.integers(0, fixed.shape[1], size=(8192, fixed.shape[1]))
    boot = np.concatenate([fixed[:, idx].mean(-1) for idx in np.array_split(ids, 32)], axis=1)
    family = [(mask, 0) for mask in range(1, 15)] + [(mask, 15) for mask in range(1, 15)]
    family += [(15, 15-t) for t in plan["strata_bits"].values()]
    error = np.max(np.stack([boot[a]-boot[b]-(point[a]-point[b]) for a,b in family]), axis=0)
    correction = float(np.quantile(error, .95))

    def gap(a, b, simultaneous):
        draw = boot[a] - boot[b]
        seed_deltas = diff[a].mean(1)-diff[b].mean(1)
        d = float(point[a] - point[b])
        return {"point": d, "pointwise_95pct": np.quantile(draw, [.025, .975]).tolist(),
                "simultaneous_lower_95pct": d-correction if simultaneous else None,
                "seed_deltas": seed_deltas.tolist(), "positive_seeds": int(np.count_nonzero(seed_deltas > 0))}

    full = gap(15, 0, False)
    t4_native, t4_full = float(cand[0].mean()), float(cand[15].mean())
    reference = (full["point"] >= .03 and full["pointwise_95pct"][0] > 0 and full["positive_seeds"] >= 2
                 and t4_full > t4_native)
    subsets, passing, removals = {}, [], {}
    for mask in range(16):
        name = condition_name(mask, plan)
        vs_native = gap(mask, 0, 0 < mask < 15)
        vs_full = gap(mask, 15, 0 < mask < 15)
        own_gain = float(cand[mask].mean()) - t4_native
        sufficient = (0 < mask < 15 and reference and vs_native["point"] >= .03
                      and vs_native["simultaneous_lower_95pct"] > 0
                      and vs_full["simultaneous_lower_95pct"] >= -.03 and vs_native["positive_seeds"] >= 2
                      and own_gain > 0)
        if sufficient:
            passing.append((mask.bit_count(), name))
        subsets[name] = {"bits": mask, "gain_T4_minus_T0": float(point[mask]), "relative_to_native": vs_native,
                         "relative_to_uniform_shift": vs_full, "absolute_T4_change": own_gain,
                         "registered_sufficient": sufficient}
    for name, shift in plan["strata_bits"].items():
        loss = gap(15, 15-shift, True)
        loss["registered_local_omission"] = reference and loss["point"] >= .03 and loss["simultaneous_lower_95pct"] > 0
        removals[name] = loss
    minimum = min((k for k,_ in passing), default=None)
    return {"full_reference_reappears": reference, "full_vs_native": full, "all_subsets": subsets,
            "per_stratum_local_omission": removals, "simultaneous_family_size": len(family),
            "simultaneous_lower_bound_correction": correction,
            "passing_proper_subsets": [name for _,name in passing],
            "smallest_passing_subsets": [name for k,name in passing if k == minimum]}


def score(parent, work, plan, phase):
    seal_path = work / "input-seal.json"
    seal = read(seal_path)
    require(seal["models_forwarded"] == 0 and seal["execution_sha256"] == digest(EXECUTION)
            and not (work / "result.json").exists(), "Output or input freeze differs")
    archive = work / "wide-inputs.npz"
    require(digest(archive) == seal["archive_sha256"], "Locked model inputs differ")
    with np.load(archive, allow_pickle=False) as data:
        w, y, d, strata = [data[name] for name in ("inputs", "labels", "delays", "strata")]
    require(np.array_equal(decode_positions(w, d, plan["strata_bits"]), strata) and
            geometry_receipts(strata, plan) == seal["position_receipts"], "Position assignment differs")
    pins = phase.checkpoint_pins(parent, plan)
    jobs = parent / "locked-v1"
    snapshots = {key:jobs / "fits" / key / "1024.pt" for key in pins}
    require(pins == seal["parent_checkpoint_origins"] and
            all(digest(path) == pins[key]["checkpoint_sha256"] for key,path in snapshots.items()),
            "A final snapshot differs before any forward")

    r = phase.load_parent(parent)
    torch = r.torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    root = r.verify_execution()
    r.fit_manifest(jobs)
    cfg = plan["new_data"]
    rng = np.random.default_rng(np.random.SeedSequence([628011,cfg["seed"],cfg["split"],80,1]))
    inputs, labels = r.base.sample(1, cfg["episodes"], 80, rng)
    require(np.array_equal(w, inputs) and np.array_equal(y, labels), "Input bytes differ from frozen generator")

    fixture_config = {"new_data": cfg | {"episodes":4, "seed":1846469, "split":191771}}
    fx, _, _, fd = phase.seeded_data(fixture_config)
    fstrata = decode_positions(fx, fd, plan["strata_bits"])
    frows = [torch.from_numpy(shifted_positions(fstrata,n)+32).long() for n in range(16)]
    fixed_inputs = torch.from_numpy(w).long()
    rows = [torch.from_numpy(shifted_positions(strata,n)+32).long() for n in range(16)]
    values, fidelity, prepared = {}, {}, []
    wall, cpu, load = perf_counter(), process_time(), os.getloadavg()
    for arm in plan["arms"]:
        for seed in plan["seeds"]:
            key = f"{arm}-{seed}"
            net = r.create(root, seed, arm).eval()
            data = torch.load(snapshots[key], map_location="cpu", weights_only=True)
            require(data["manifest_sha256"] == digest(jobs/"manifest.json") and data["step"] == plan["checkpoint_step"],
                    "Checkpoint link differs")
            net.load_state_dict(data["model"])
            original_state = r.init_hash(net)
            translated = phase.make_phase_path(net, torch)
            wrapper = indexed_position(torch, translated.table)
            fidelity[key] = preflight(net, wrapper, translated, torch.from_numpy(fx).long(), frows, phase, torch)
            prepared.append((arm, seed, net, wrapper, original_state))
    for arm, seed, net, wrapper, original_state in prepared:
        for mask in range(16):
            values[arm, seed, mask] = score_condition(
                net, wrapper, rows[mask], fixed_inputs, y, torch, plan["cost"]["batch"])
        require(original_state == r.init_hash(net), "Fixed-weight score changed parameters")
        print("Closed a fixed checkpoint's 16 paired conditions.", flush=True)
    wall, cpu = perf_counter()-wall, process_time()-cpu
    actual_calls = sum(row["model_calls"] for row in values.values())
    actual_tokens = sum(row["token_visits"] for row in values.values())
    require(actual_calls == plan["cost"]["theoretical_scoring_calls_excluding_fidelity"] and
            actual_tokens == plan["cost"]["theoretical_token_visits_excluding_fidelity"], "Scored dimensions differ")
    per_arm = {arm: {str(seed): {} for seed in plan["seeds"]} for arm in plan["arms"]}
    for (arm, seed, mask), v in values.items():
        per_arm[arm][str(seed)][condition_name(mask, plan)] = {
            "accuracy":float(v["right"].mean()), "nll":v["nll"],
            "wall_seconds":v["wall_seconds"], "cpu_seconds":v["cpu_seconds"]}
    write(work / "result.json", {"input_seal_sha256": digest(seal_path), "preflight_fidelity":fidelity,
        "registered_decisions":decisions(values,plan), "per_arm":per_arm, "runtime":r.runtime(),
        "timing": {"wall_seconds":wall, "process_cpu_seconds":cpu, "host_load_start":load,
                   "host_load_end":os.getloadavg(), "scoring_calls":actual_calls, "scoring_token_visits":actual_tokens}})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze","score"))
    for n in ("parent", "phase-root", "work"):
        parser.add_argument("--"+n, type=Path, required=True)
    args = parser.parse_args()
    plan, phase = bindings(args.parent,args.phase_root)
    if args.phase == "freeze":
        freeze(args.parent,args.phase_root,args.work,plan,phase)
    else:
        score(args.parent,args.work,plan,phase)


if __name__ == "__main__":
    main()
