#!/usr/bin/env python3
"""Isolate curriculum order and realized forgetting at identical batch exposure."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from kam.data.markov_induction import posterior_predictive
from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import ALPHA, OPTIONS, PANEL, STEP_BATCH, TASKS, WIDTH, bundle_hash, file_hash, generate, measure, model
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld11-mixed-ordering-v1"
ARMS = ("T1", "K1")
SEEDS = (743173, 743201, 743247, 743261)
MODES = ("shuffled", "round-robin", "blocked", "reverse", "replay")
STEPS = 4096
PER_SKILL = STEPS // len(TASKS)
AGES = tuple(range(0, STEPS + 1, PER_SKILL // 4))
ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("scripts/kam_mixed_ordering.py", "scripts/kam_mixed_capability_acquisition.py",
           "kam/data/markov_induction.py", "kam/memory/sparse_kam.py",
           "kam/memory/routers.py", "kam/transformer/decoder.py")
WIDTHS = (WIDTH, 80)
TRAIN_SPLIT = 1207
PANELS = {"development": (743341, 1753), "test": (743363, 1967)}


def hash_order(order):
    return sha256(order.astype("<i8", copy=False).tobytes()).hexdigest()


def ordering(seed, mode, count=PER_SKILL):
    chunks = [np.arange(k * count, (k + 1) * count, dtype=np.int64)
              for k in range(len(TASKS))]
    shift = SEEDS.index(seed)
    task_order = tuple((k + shift) % len(TASKS) for k in range(len(TASKS)))
    major_phase = {}
    if mode == "shuffled":
        schedule = np.random.default_rng(seed + 17471).permutation(count * len(TASKS))
    elif mode == "round-robin":
        schedule = np.stack([chunks[k] for k in task_order]).T.reshape(-1)
    elif mode in ("blocked", "reverse"):
        if mode == "reverse":
            task_order = task_order[::-1]
        schedule = np.concatenate([chunks[k] for k in task_order])
        major_phase = {TASKS[k]: (j + 1) * count for j, k in enumerate(task_order)}
    else:
        assert mode == "replay" and count % 4 == 0
        pieces = []
        reserve = count // 4
        held = None
        for k in task_order:
            current = chunks[k][:-reserve]
            segment = current if held is None else np.column_stack((current.reshape(-1, 3), held)).reshape(-1)
            pieces.append(segment)
            major_phase[TASKS[k]] = sum(len(x) for x in pieces)
            held = chunks[k][-reserve:]
        pieces.append(held)
        schedule = np.concatenate(pieces)
    assert np.array_equal(np.sort(schedule), np.arange(count * len(TASKS)))
    return schedule, task_order, major_phase


def heldout(stage, width, devices=None):
    seed, split = PANELS[stage]
    data = generate(seed, split, PANEL, width)
    pins = {task: bundle_hash(*a) for task, a in zip(TASKS, data, strict=True)}
    if devices is None:
        return pins, None
    transition = data[0][0][:, 1:].astype(np.int64)
    oracle = posterior_predictive(transition, np.full((OPTIONS, OPTIONS), ALPHA))[:, -1]
    pairs = [(torch.as_tensor(x, device=devices, dtype=torch.long), y) for x, y in data]
    return pins, (pairs, oracle)


def freeze(work):
    design = {}
    for seed in SEEDS:
        design[str(seed)] = {}
        observed_first = set()
        for tag in MODES:
            schedule, order, phase = ordering(seed, tag)
            signature = hash_order(schedule)
            assert signature not in observed_first
            observed_first.add(signature)
            design[str(seed)][tag] = {"order_sha256": signature, "major_phase_end": phase,
                                      "declared_order": [TASKS[i] for i in order]}
    for mode in ("blocked", "reverse", "replay"):
        for index in range(len(TASKS)):
            assert {d[mode]["declared_order"][index] for d in design.values()} == set(TASKS)
    panels = {key: {str(w): heldout(key, w)[0] for w in WIDTHS} for key in PANELS}
    work.mkdir(parents=True, exist_ok=True)
    write_json(work/"manifest.json", {
        "protocol": PROTOCOL, "sources": {f: file_hash(ROOT/f) for f in SOURCES},
        "arms": ARMS, "seeds": SEEDS, "modes": MODES, "steps": STEPS, "batch_size": STEP_BATCH,
        "tasks": TASKS, "ages": AGES, "panel_labels": panels, "schedules": design,
        "same_batch_set_for_every_mode": True, "matched_homogeneous_batches": True,
        "practical_nll_change": .02, "primary_curriculum": "48-token final NLL, replay minus blocked",
        "primary_interference": "blocked old-skill end-to-final development NLL change, K1 minus T1",
    })


def record_checkpoint(net, opt, directory, step, manifest):
    target = directory/f"{step}.pt"
    pending = target.with_suffix(".pending")
    torch.save({"model": net.state_dict(), "optimizer": opt.state_dict(), "step": step,
                "manifest_sha256": file_hash(manifest)}, pending)
    pending.replace(target)
    return file_hash(target)


def run(work, arm, seed, smoke=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    manifest = work/"manifest.json"
    lock = read(manifest)
    assert lock["protocol"] == PROTOCOL and all(file_hash(ROOT/p) == h for p, h in lock["sources"].items())
    device = torch.device("cpu" if smoke else "cuda")
    count = 4 if smoke else PER_SKILL
    examples = generate(seed, TRAIN_SPLIT, count * STEP_BATCH, WIDTH)
    pins = {task: bundle_hash(*part) for task, part in zip(TASKS, examples, strict=True)}
    x = torch.as_tensor(np.concatenate([s[0] for s in examples]), device=device, dtype=torch.long)
    y = torch.as_tensor(np.concatenate([s[1] for s in examples]), device=device, dtype=torch.long)
    x, y = x.reshape(-1, STEP_BATCH, WIDTH), y.reshape(-1, STEP_BATCH)
    dev_pins, dev = heldout("development", WIDTH, device)
    assert dev_pins == lock["panel_labels"]["development"][str(WIDTH)]
    test = {}
    for w in WIDTHS:
        p, test[w] = heldout("test", w, device)
        assert p == lock["panel_labels"]["test"][str(w)]
    directory = work/(("smoke-" if smoke else "") + f"{arm}-{seed}")
    directory.mkdir(parents=True, exist_ok=True)
    collective = {}
    for mode in MODES:
        schedule, order, boundaries = ordering(seed, mode, count)
        if not smoke:
            assert hash_order(schedule) == lock["schedules"][str(seed)][mode]["order_sha256"]
            assert boundaries == lock["schedules"][str(seed)][mode]["major_phase_end"]
        net = model(seed, arm, device)
        if not smoke:
            torch.cuda.reset_peak_memory_stats()
        optim = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),
                                  lr=.001, weight_decay=.01, fused=device.type == "cuda")
        ages = (0, count, 2 * count, 3 * count, len(schedule)) if smoke else AGES
        old = [TASKS[k] for k in order[:-1]]
        detail = set(boundaries.values()) | {len(schedule)}
        observe = set(ages) | detail
        trace, saved = {}, {}
        elapsed = 0.0
        last = perf_counter()
        for step in range(len(schedule) + 1):
            if step in observe:
                if not smoke:
                    torch.cuda.synchronize()
                elapsed += perf_counter() - last
                trace[str(step)] = measure(net, {WIDTH: dev}, step in detail)[str(WIDTH)]
                if not smoke and step in detail:
                    payload_dir = directory/mode
                    payload_dir.mkdir(exist_ok=True)
                    saved[str(step)] = record_checkpoint(net, optim, payload_dir, step, manifest)
                last = perf_counter()
            if step < len(schedule):
                idx = int(schedule[step])
                optim.zero_grad(set_to_none=True)
                logits = net(x[idx])[:, -1, :OPTIONS]
                loss = cross_entropy(logits, y[idx])
                loss.backward()
                optim.step()
        final = measure(net, test, True)
        collective[mode] = {
            "steps": len(schedule), "examples": len(schedule) * STEP_BATCH,
            "training_seconds": elapsed, "peak_gpu_bytes": torch.cuda.max_memory_allocated() if not smoke else 0,
            "ordered_tasks": [TASKS[k] for k in order], "old_tasks": old,
            "major_phase_end": boundaries, "order_sha256": hash_order(schedule),
            "checkpoints": saved, "development": trace, "test": final,
        }
    write_json(directory/"outcome.json", {
        "protocol": PROTOCOL, "manifest_sha256": file_hash(manifest), "arm": arm, "seed": seed,
        "train_data_sha256": pins, "params": sum(p.numel() for p in net.parameters()),
        "modes": collective, "gpu": torch.cuda.get_device_name() if not smoke else None,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "run", "smoke"))
    parser.add_argument("work", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze(args.work)
    else:
        run(args.work, args.arm, args.seed, args.phase == "smoke")
