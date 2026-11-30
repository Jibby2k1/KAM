#!/usr/bin/env python3
"""Time separate and folded scoring and check parity on frozen calibration states."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json


DIMENSIONS = 32
HIDDEN = 4096
PROJECTION_SEED = 731309
INPUT_SEED = 731419


def projection(device):
    signs = np.random.default_rng(PROJECTION_SEED).integers(0, 2, (HIDDEN, DIMENSIONS), dtype=np.int8)
    return torch.from_numpy((2 * signs.astype(np.float32) - 1) / np.float32(HIDDEN**.5)).to(device)


def median_time(op, data, repeats):
    if data.is_cuda:
        torch.cuda.synchronize()
    times = []
    for _ in range(5):
        first = perf_counter()
        for _ in range(repeats):
            op(data)
        if data.is_cuda:
            torch.cuda.synchronize()
        times.append((perf_counter()-first)/repeats)
    return median(times)


@torch.inference_mode()
def compare(choice, transform, data, repeats):
    device = data.device
    weights = torch.tensor(choice["weights"], dtype=torch.float32, device=device)
    bias = torch.tensor(choice["bias"], dtype=torch.float32, device=device)
    fused = (transform.double() @ weights.double()).float()
    methods = {
        "separate": lambda x: (x @ transform) @ weights + bias,
        "folded": lambda x: x @ fused + bias,
    }
    ref = (data.double() @ transform.double()) @ weights.double() + bias.double()
    a, b = (method(data) for method in methods.values())
    diff = (a-b).abs()
    threshold = choice["cutoffs"]["tail-32-sufficiency"]["threshold"]
    disagreement = None if threshold is None else int(((a >= threshold) != (b >= threshold)).sum())
    near = None if threshold is None else int(((a - threshold).abs() <= diff.max()).sum())
    results = {}
    for batch in (1, 4, 16):
        x = data[:batch]
        for method in methods.values():
            method(x)
        results[str(batch)] = {name: median_time(method, x, repeats) for name, method in methods.items()}
    return {"device": torch.cuda.get_device_name(device) if data.is_cuda else "cpu",
            "torch": torch.__version__, "dtype": "BF16 source, FP32 readout, FP64 reference",
            "hidden": HIDDEN, "projection_dimensions": DIMENSIONS, "hidden_samples": len(data),
            "timing_repeats": repeats, "timing_seconds_per_call": results,
            "mae_between_readouts": float(diff.mean()), "p99_abs_difference": float(torch.quantile(diff, .99)),
            "max_abs_difference": float(diff.max()), "separate_max_abs_error_vs_f64": float((a-ref).abs().max()),
            "folded_max_abs_error_vs_f64": float((b-ref).abs().max()), "locked_threshold": threshold,
            "sample_disagreements": disagreement, "samples_within_measured_max_difference_of_boundary": near,
            "folded_weight_bytes": fused.numel()*fused.element_size(),
            "separate_weight_bytes": transform.numel()*transform.element_size()+weights.numel()*weights.element_size()}


@torch.inference_mode()
def calibration_hidden(choice, work, root, source, checkpoints):
    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens
    from eval_kam_qasper_sufficiency import projection as locked_projection, state
    from kam_answer_abstention_fit import RUNS, load_trained
    from prepare_kam_qasper_sufficiency import BATCH, SEEDS, read

    manifest = work / "manifest.json"
    assert choice["manifest_sha256"] == digest(manifest)
    calibration = work / "calibration.json"
    assert read(manifest)["files_sha256"]["calibration"] == digest(calibration)
    rows = read(calibration)
    groups = np.linspace(0, len(rows)//BATCH - 1, 6).round().astype(int).tolist()
    transform = locked_projection(HIDDEN)
    assert torch.equal(projection("cuda"), transform)
    collected = []
    for seed in SEEDS:
        _, model, stack, base_attention, receipt = load_trained(
            root, source, checkpoints, RUNS.index((seed, "answer_and_abstention")))
        assert receipt["adapter_sha256"] == choice["adapter_sha256"][str(seed)]
        attention = RaggedAttention(model)
        attention.mode = "tail-32"
        stack.context(None, False)
        with attention.installed():
            for group in groups:
                current = rows[group*BATCH:(group+1)*BATCH]
                data, ind, cursor, _ = batch_tokens(attention, current)
                collected.append(state(model, data, ind, cursor-1).float())
        del model, stack, attention, base_attention
    return transform, torch.cat(collected), [r["question_id"] for k in groups for r in rows[k*BATCH:(k+1)*BATCH]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("choice", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--calibration-context", nargs=4, type=Path, metavar=("WORK", "ROOT", "SOURCE", "CHECKPOINTS"))
    args = parser.parse_args()
    if args.calibration_context and args.device != "cuda":
        parser.error("--calibration-context requires --device cuda")
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    choice = json.loads(args.choice.read_bytes())
    raw = torch.randn(4096, HIDDEN, generator=torch.Generator().manual_seed(INPUT_SEED)).to(torch.bfloat16)
    transform = projection(args.device)
    result = {"choice_sha256": digest(args.choice),
              "synthetic": compare(choice, transform, raw.float().to(args.device), args.repeats)}
    if args.calibration_context:
        transform, states, qids = calibration_hidden(choice, *args.calibration_context)
        result["calibration"] = compare(choice, transform, states, args.repeats) | {"question_ids": qids}
    write_json(args.output, result)
