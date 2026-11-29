#!/usr/bin/env python3
"""Time one arrival group of evidence requests under locked scoring policies."""
import argparse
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
BATCHES = (4, 8)
MODES = ("single", "mirror-batched", "gated")


def group_actions(score, inputs, first, offset, threshold, mode, start):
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
    gate = [mode == "gated" and abs(x) <= threshold for x in margin]
    send = [i for i,v in enumerate(gate) if v]
    if send:
        labels = torch.tensor(send, device=inputs.device)
        opposing = score(inputs[labels, 1-first_tensor[labels]])
        both_done = (perf_counter()-start)*1000
        for i, swapped in zip(send, opposing, strict=True):
            a, b = (near[i], swapped) if first[i] == 0 else (swapped, near[i])
            margin[i] = b-a
            latency[i] = both_done
    return margin, gate, latency


@torch.inference_mode()
def run(root, source, work, index):
    seed, arm = RUNS[index]
    assert torch.cuda.get_device_name() == GPU
    _, identity, model, stack, projection, attention = load_checkpoint(root, source, work, FITS.index((seed, "evidence")), arm=arm)
    config = work / "second-pass-calibration.json"
    frozen = read(config)
    setup = frozen["offsets"][str(WIDTH)][f"{arm}-evidence_{arm}"]
    offset = setup["offsets_by_seed"][SEEDS.index(seed)]
    threshold = setup["margin_thresholds_by_seed"]["0.25"][SEEDS.index(seed)]
    path, inputs_path = (work / n for n in ("replication-manifest.json", "replication-inputs.json"))
    manifest, records = map(read, (path, inputs_path))
    assert digest(path) == frozen["target_fixture_sha256"][1] and digest(inputs_path) == manifest["input_sha256"]
    selected = choose(manifest["questions"])
    pairs = {a["id"]: (a, b) for a,b in zip(records[::2], records[1::2], strict=True)
             if a["id"] == b["id"] and (a["expected"],b["expected"]) == (0,1)}
    assert len(pairs) == len(manifest["questions"]) == 256
    attention.mode = arm
    results = {}
    with attention.installed():
        for batch in BATCHES:
            groups = [selected[i:i+batch] for i in range(0, len(selected), batch)]
            reports = []
            for i, group in enumerate([groups[0], *groups]):
                first = [o for _,o in group]
                inputs = torch.tensor([[r["ids"] for r in pairs[q]] for q,_ in group], device="cuda")
                assert inputs.shape == (batch, 2, WIDTH)

                def read_score(ids):
                    mask = torch.ones_like(ids, dtype=torch.bool)
                    logits, _ = next_logits(model, stack, ids, mask, projection=projection)
                    return (logits[:, 1] - logits[:, 0]).tolist()

                measures = {}
                for j in range(3):
                    order = sorted(MODES, key=lambda name: stable(f"{PROTOCOL}:{seed}:{batch}:{i}:{j}:{name}"))
                    for policy in order:
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        resident = torch.cuda.memory_allocated()
                        start = perf_counter()
                        values, used, request_ms = group_actions(read_score, inputs, first, offset, threshold, policy, start)
                        torch.cuda.synchronize()
                        wall_ms = (perf_counter()-start)*1000
                        peak = torch.cuda.max_memory_allocated() - resident
                        slot = measures.setdefault(policy, {"gate_taken": used, "decision": values,
                                                            "wall_ms": [], "request_ms": [], "incremental_peak_bytes": []})
                        assert slot["gate_taken"] == used and slot["decision"] == values
                        slot["wall_ms"].append(wall_ms)
                        slot["request_ms"].append(request_ms)
                        slot["incremental_peak_bytes"].append(peak)
                reports.append({"questions": [[q,o] for q,o in group], "modes": measures})
            results[str(batch)] = reports[1:]
    write_json(work / f"batched-serving-{seed}-{arm}.json", identity | {
        "protocol": PROTOCOL, "arm": arm, "width": WIDTH, "fixture_sha256": digest(path),
        "calibration_sha256": digest(config), "offset": offset, "threshold": threshold, "observations": results})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work"):
        p.add_argument(name, type=Path)
    p.add_argument("index", type=int, choices=range(len(RUNS)))
    a = p.parse_args()
    run(a.root, a.source, a.work, a.index)
