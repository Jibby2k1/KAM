#!/usr/bin/env python3
"""Time one arrival group of evidence requests under locked scoring policies."""
import argparse
from contextlib import nullcontext
from itertools import product
from pathlib import Path
from time import perf_counter

import torch

from audit_kam_natural_data import stable
from eval_kam_evidence_loss_extensions import RUNS as FITS, load_checkpoint
from eval_kam_pretrained import next_logits
from kam_adapter_preservation import SEEDS, digest
from kam_evidence_second_pass_protocol import RUNS, WIDTH, choose
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read

PROTOCOL = "kam-evidence-batched-serving-v1"
MIXED_PROTOCOL = "kam-mixed-evidence-batched-serving-v1"
REUSE_PROTOCOL = "kam-mixed-evidence-batched-serving-gate-reuse-v1"
BATCHES = (4, 8)
MODES = ("single", "mirror-batched", "gated")
MIXED_MODES = ("mirror-batched", "protected-swapped", "flash-swapped")
ACTIVATIONS = ("separate", "reuse")


def group_actions(score, inputs, first, offset, threshold, mode, start, alternate=None):
    n = len(first)
    if mode == "mirror-batched":
        flat = score(inputs.flatten(0, 1))
        margin = [flat[2*i+1] - flat[2*i] for i in range(n)]
        return margin, [True] * n, [(perf_counter()-start)*1000] * n

    rows = torch.arange(n, device=inputs.device)
    first_tensor = torch.tensor(first, device=inputs.device)
    near = score(inputs[rows, first_tensor])
    first_done = (perf_counter()-start)*1000
    margin = [x-offset for x in near]
    latency = [first_done] * n
    gate = [mode != "single" and abs(x) <= threshold for x in margin]
    send = [i for i,v in enumerate(gate) if v]
    if send:
        labels = torch.tensor(send, device=inputs.device)
        score_swap = alternate[0] if alternate else score
        opposing = score_swap(inputs[labels, 1-first_tensor[labels]])
        both_done = (perf_counter()-start)*1000
        for i, swapped in zip(send, opposing, strict=True):
            if alternate is None:
                a, b = (near[i], swapped) if first[i] == 0 else (swapped, near[i])
                margin[i] = b-a
            else:
                _, offset_swap, scale_swap, scale_first = alternate
                difference = (near[i]-offset)/scale_first - (swapped-offset_swap)/scale_swap
                margin[i] = difference if first[i] == 1 else -difference
            latency[i] = both_done
    return margin, gate, latency


@torch.inference_mode()
def run(root, source, work, index, *, mixed=False, reuse_gate=False):
    assert not reuse_gate or mixed
    seed, arm = (SEEDS[index], "protected") if mixed else RUNS[index]
    protocol, modes = (MIXED_PROTOCOL, MIXED_MODES) if mixed else (PROTOCOL, MODES)
    assert torch.cuda.get_device_name() == GPU
    _, identity, model, stack, projection, attention = load_checkpoint(root, source, work, FITS.index((seed, "evidence")), arm=arm)
    activation = None
    if reuse_gate:
        from benchmark_kam_fused_swiglu import LlamaSwiGLU
        protocol = REUSE_PROTOCOL
        activation = LlamaSwiGLU(model, preserve_tiny=True)
    conditions = tuple(product(modes, ACTIVATIONS if reuse_gate else ("separate",)))
    config = work / "second-pass-calibration.json"
    frozen = read(config)
    setup = frozen["offsets"][str(WIDTH)][f"{arm}-evidence_{arm}"]
    offset = setup["offsets_by_seed"][SEEDS.index(seed)]
    threshold = setup["margin_thresholds_by_seed"]["0.25"][SEEDS.index(seed)]
    scales_path = work / "cross-runtime-scales.json"
    runtime_stats = {}
    if mixed:
        mixed_config = read(scales_path)
        offsets = frozen["offsets"][str(WIDTH)]
        assert mixed_config["protocol"] == "kam-cross-runtime-second-pass-v1"
        runtime_stats = {runtime: (offsets[f"protected-evidence_{runtime}"]["offsets_by_seed"][index],
                                   mixed_config["scales_by_seed"][runtime][index]) for runtime in ("flash", "protected")}
        assert runtime_stats["protected"][0] == offset and all(s > 0 for _,s in runtime_stats.values())
    path, inputs_path = (work / n for n in ("replication-manifest.json", "replication-inputs.json"))
    manifest, records = map(read, (path, inputs_path))
    assert digest(path) == frozen["target_fixture_sha256"][1] and digest(inputs_path) == manifest["input_sha256"]
    selected = choose(manifest["questions"])
    pairs = {a["id"]: (a, b) for a,b in zip(records[::2], records[1::2], strict=True)
             if a["id"] == b["id"] and (a["expected"],b["expected"]) == (0,1)}
    assert len(pairs) == len(manifest["questions"]) == 256
    attention.mode = arm
    results = {}
    with attention.installed(), (activation.installed() if activation else nullcontext()):
        for batch in ((8,) if reuse_gate else BATCHES):
            groups = [selected[i:i+batch] for i in range(0, len(selected), batch)]
            reports = []
            warm = groups if mixed else groups[:1]
            for i, group in enumerate([*warm, *groups]):
                first = [o for _,o in group]
                inputs = torch.tensor([[r["ids"] for r in pairs[q]] for q,_ in group], device="cuda")
                assert inputs.shape == (batch, 2, WIDTH)

                def read_score(ids, runtime=arm):
                    if mixed:
                        attention.mode = runtime
                    mask = torch.ones_like(ids, dtype=torch.bool)
                    logits, _ = next_logits(model, stack, ids, mask, projection=projection)
                    return (logits[:, 1] - logits[:, 0]).tolist()

                measures = {}
                for j in range(1 if mixed and i < len(warm) else 3):
                    order = sorted(conditions, key=lambda row: stable(
                        f"{protocol}:{seed}:{batch}:{i}:{j}:{'@'.join(row) if reuse_gate else row[0]}"))
                    for policy, ffn_mode in order:
                        if activation:
                            activation.mode = ffn_mode
                        alternate = None
                        if mixed and policy != "mirror-batched":
                            runtime = policy.split("-", 1)[0]
                            alternate = (lambda ids, runtime=runtime: read_score(ids, runtime),
                                         *runtime_stats[runtime], runtime_stats["protected"][1])
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        resident = torch.cuda.memory_allocated()
                        start = perf_counter()
                        values, used, request_ms = group_actions(read_score, inputs, first, offset, threshold, policy, start, alternate)
                        torch.cuda.synchronize()
                        wall_ms = (perf_counter()-start)*1000
                        peak = torch.cuda.max_memory_allocated() - resident
                        key = f"{policy}@{ffn_mode}" if reuse_gate else policy
                        slot = measures.setdefault(key, {"gate_taken": used, "decision": values,
                                                            "wall_ms": [], "request_ms": [], "incremental_peak_bytes": []})
                        assert slot["gate_taken"] == used and slot["decision"] == values
                        slot["wall_ms"].append(wall_ms)
                        slot["request_ms"].append(request_ms)
                        slot["incremental_peak_bytes"].append(peak)
                reports.append({"questions": [[q,o] for q,o in group], "modes": measures})
            results[str(batch)] = reports[len(warm):]
    name = f"mixed-batched-serving-{seed}" if mixed else f"batched-serving-{seed}-{arm}"
    if reuse_gate:
        name = f"fused-serving-{seed}"
    result = {"protocol": protocol, "arm": arm, "width": WIDTH, "fixture_sha256": digest(path),
              "calibration_sha256": digest(config), "offset": offset, "threshold": threshold, "observations": results}
    if mixed:
        result.update(scales_sha256=digest(scales_path), runtime_stats=runtime_stats)
    write_json(work / f"{name}.json", identity | result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work"):
        p.add_argument(name, type=Path)
    p.add_argument("index", type=int)
    p.add_argument("--mixed", action="store_true")
    p.add_argument("--reuse-gate", action="store_true")
    a = p.parse_args()
    assert 0 <= a.index < len(SEEDS if a.mixed else RUNS)
    run(a.root, a.source, a.work, a.index, mixed=a.mixed, reuse_gate=a.reuse_gate)
