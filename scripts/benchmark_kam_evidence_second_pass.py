#!/usr/bin/env python3
"""Time fixed single, mirrored and sequential choice policies on updated models."""
import argparse
from pathlib import Path
from time import perf_counter

import torch

from audit_kam_natural_data import stable
from eval_kam_evidence_loss_extensions import RUNS as FITS, load_checkpoint
from eval_kam_pretrained import next_logits
from kam_adapter_preservation import SEEDS, digest
from kam_evidence_second_pass_protocol import MODES, PROTOCOL, RUNS, WIDTH, choose
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read

def policy(score, mode, first, offset, threshold):
    remaining = 1 - first
    if mode == "mirror-batched":
        a, b = score(None)
        return b - a, True, [a, b]
    initial = score(first)
    needs_second = mode == "mirror-serial" or (mode == "gated" and abs(initial - offset) <= threshold)
    if needs_second:
        second = score(remaining)
        a, b = (initial, second) if first == 0 else (second, initial)
        return b - a, True, [a, b]
    return initial - offset, False, [initial]


@torch.inference_mode()
def run(root, source, work, index):
    seed, arm = RUNS[index]
    assert torch.cuda.get_device_name() == GPU
    fit_index = FITS.index((seed, "evidence"))
    _, identity, model, stack, projection, attention = load_checkpoint(root, source, work, fit_index, arm=arm)
    config_path = work / "second-pass-calibration.json"
    calibration = read(config_path)
    setup = calibration["offsets"][str(WIDTH)][f"{arm}-evidence_{arm}"]
    offset = setup["offsets_by_seed"][SEEDS.index(seed)]
    threshold = setup["margin_thresholds_by_seed"]["0.25"][SEEDS.index(seed)]
    manifest_path, data_path = (work / n for n in ("replication-manifest.json", "replication-inputs.json"))
    manifest, rows = map(read, (manifest_path, data_path))
    assert (digest(manifest_path), digest(data_path)) == (calibration["target_fixture_sha256"][1], manifest["input_sha256"])
    picked = choose(manifest["questions"])
    cases = {r["id"]: r for r in manifest["questions"]}
    pairs = {r["id"]: (r, other) for r, other in zip(rows[::2], rows[1::2], strict=True)
             if r["id"] == other["id"] and r["expected"] == 0 and other["expected"] == 1}
    assert len(pairs) == len(cases) == 256
    attention.mode = arm
    torch.cuda.reset_peak_memory_stats()
    timings = []
    with attention.installed():
        for question, first in [picked[0], picked[1], *picked]:
            pair = torch.tensor([r["ids"] for r in pairs[question]], device="cuda")
            mask = torch.ones_like(pair, dtype=torch.bool)
            assert pair.shape == (2, WIDTH)

            def score(order):
                x, m = (pair, mask) if order is None else (pair[order:order+1], mask[order:order+1])
                logits, _ = next_logits(model, stack, x, m, projection=projection)
                diffs = (logits[:, 1] - logits[:, 0]).tolist()
                return diffs if order is None else diffs[0]

            shot = {}
            sequence = sorted(MODES, key=lambda mode: stable(f"{PROTOCOL}:{seed}:{question}:{mode}"))
            for mode in sequence:
                for repeat in range(3):
                    torch.cuda.synchronize()
                    start = perf_counter()
                    result, second, margins = policy(score, mode, first, offset, threshold)
                    torch.cuda.synchronize()
                    elapsed = (perf_counter() - start) * 1000
                    if repeat == 0:
                        shot[mode] = {"decision": result, "second_pass": second, "raw_margins": margins, "wall_ms": []}
                    assert (result, second, margins) == (shot[mode]["decision"], shot[mode]["second_pass"], shot[mode]["raw_margins"])
                    shot[mode]["wall_ms"].append(elapsed)
            assert shot["single"]["raw_margins"][0] == shot["mirror-serial"]["raw_margins"][first]
            timings.append({"id": question, "linked": cases[question]["anchored_foil"], "first_order": first, "policies": shot})
    assert [(r["id"], r["first_order"]) for r in timings[2:]] == picked
    write_json(work / f"second-pass-timing-{seed}-{arm}.json", identity | {
        "protocol": PROTOCOL, "arm": arm, "width": WIDTH, "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "offset": offset, "threshold": threshold, "fixture_sha256": digest(manifest_path),
        "calibration_sha256": digest(config_path), "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "observations": timings[2:]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "source", "work"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("index", type=int, choices=range(len(RUNS)))
    a = parser.parse_args()
    run(a.root, a.source, a.work, a.index)
