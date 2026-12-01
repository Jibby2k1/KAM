#!/usr/bin/env python3
"""Score saved rotary fits and separate precision diagnostics from task outcomes."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import OPTIONS, WIDTH, file_hash, measure, model
from kam_mixed_position_training import ARMS, PROTOCOL, SEEDS, STEPS, install, material, set_offsets
from prepare_kam_qasper_sufficiency import read

MODE = "rotary-trained"
DIAGNOSTIC = "kam-ld04-mixed-rotary-precision-replay-v1"


@contextmanager
def routing(net):
    decisions = []
    handles = [layer.router.register_forward_hook(
        lambda _, _args, route: decisions.append(route.indices.clone()))
        for layer in net.memory_layers]
    try:
        yield decisions
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def diagnostic(net, sample, precision):
    torch.set_float32_matmul_precision(precision)
    with routing(net) as selected_here:
        set_offsets(net, 0, MODE)
        origin = net(sample)
    with routing(net) as selected_there:
        set_offsets(net, 32, MODE)
        shifted = net(sample)
    set_offsets(net, 0, MODE)
    error = (origin-shifted).abs()
    limit = 1e-4+1e-4*shifted.abs()
    assert torch.isfinite(origin).all() and torch.isfinite(shifted).all()
    return {
        "matmul_precision": precision, "largest_logit_error_under_translation": float(error.max()),
        "mean_logit_error": float(error.mean()), "elements_above_original_tolerance": int((error>limit).sum()),
        "elements": origin.numel(),
        "last_token_prediction_changes": int((origin[:, -1, :OPTIONS].argmax(-1)
                                             != shifted[:, -1, :OPTIONS].argmax(-1)).sum()),
        "different_topk_rows": [int(((a.sort(-1).values != b.sort(-1).values).any(-1)).sum())
                                for a, b in zip(selected_here, selected_there, strict=True)],
    }


def run(work, original):
    torch.set_num_threads(1)
    device = torch.device("cuda")
    manifest = original/"manifest.json"
    plan = read(manifest)
    assert plan["protocol"] == PROTOCOL
    panel = material(plan, device)
    sample = panel[WIDTH][0][1][0][:8]
    summary = {}
    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}-{MODE}-{seed}"
            source = original/name
            fit = source/f"{STEPS}.pt"
            assert fit.is_file()
            receipt = torch.load(fit, map_location="cpu", weights_only=True)
            assert receipt["stage"] == MODE and receipt["manifest_sha256"] == file_hash(manifest)
            torch.set_float32_matmul_precision("high")
            net = model(seed, arm, device)
            install(net, MODE, device)
            net.load_state_dict(receipt["model"])
            precision = {p: diagnostic(net, sample, p) for p in ("high", "highest")}
            torch.set_float32_matmul_precision("high")
            test = measure(net, panel, True)
            old_file = source/"outcome.json"
            old = read(old_file) if old_file.exists() else None
            if old is not None:
                assert old["profile"]["new_checkpoint_sha256"] == file_hash(fit)
                for w, tasks in test.items():
                    for task, r in tasks.items():
                        assert r["right"] == old["test"][w][task]["right"]
                        assert np.allclose(r["loss"], old["test"][w][task]["loss"], rtol=2e-6, atol=2e-6)
            out = work/name
            out.mkdir(parents=True, exist_ok=True)
            record = {
                "protocol": PROTOCOL, "manifest_sha256": file_hash(manifest), "arm": arm, "mode": MODE, "seed": seed,
                "train_sample_sha256": plan["references"][f"{arm}-{seed}"]["train_sample_sha256"],
                "test": test, "train_seconds": receipt["training_time"], "gpu": torch.cuda.get_device_name(),
                "profile": {"new_checkpoint_sha256": file_hash(fit), **precision["high"],
                            "precision_audit": precision, "recovery_without_retraining": True},
                "peak_total_bytes": old["peak_total_bytes"] if old is not None else None,
            }
            write_json(out/"outcome.json", record)
            summary[name] = precision
    write_json(work/"precision-summary.json", {
        "protocol": DIAGNOSTIC, "source_sha256": file_hash(Path(__file__)), "fit_manifest_sha256": file_hash(manifest),
        "same_trained_weights": True, "precision_audits": summary, "gpu": torch.cuda.get_device_name(),
        "heldout_task_policy": "original high matmul precision, native absolute origin in the rotary frame",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("original", type=Path)
    a = parser.parse_args()
    run(a.work, a.original)
