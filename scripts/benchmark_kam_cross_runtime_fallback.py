#!/usr/bin/env python3
"""Time matched protected-first routing with a protected or Flash second pass."""
import argparse
from pathlib import Path
from time import perf_counter

import torch

from audit_kam_natural_data import stable
from eval_kam_evidence_loss_extensions import RUNS as FITS, load_checkpoint
from eval_kam_pretrained import next_logits
from kam_adapter_preservation import SEEDS, digest
from kam_evidence_second_pass_protocol import WIDTH, choose
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read

PROTOCOL = "kam-cross-runtime-second-pass-latency-v1"
MODES = ("protected-swapped", "flash-swapped", "mirror-batched")


def action(score, first, mode, offsets, scales, threshold):
    if mode == "mirror-batched":
        scores = score("protected", None)
        return scores[first] - scores[1-first], True
    primary = score("protected", first) - offsets["protected"]
    if abs(primary) > threshold:
        return primary, False
    runtime = "flash" if mode == "flash-swapped" else "protected"
    alternate = score(runtime, 1-first) - offsets[runtime]
    return primary/scales["protected"] - alternate/scales[runtime], True


@torch.inference_mode()
def run(root, source, work, index):
    seed = SEEDS[index]
    assert torch.cuda.get_device_name() == GPU
    name, identity, model, stack, projection, attention = load_checkpoint(root, source, work, FITS.index((seed,"evidence")))
    path = work / "replication-manifest.json"
    prompts = work / "replication-inputs.json"
    config = work / "second-pass-calibration.json"
    mixed = work / "cross-runtime-scales.json"
    fixture, rows, common, frozen = map(read,(path,prompts,config,mixed))
    assert digest(path) == common["target_fixture_sha256"][1] and digest(prompts) == fixture["input_sha256"]
    assert frozen["protocol"] == "kam-cross-runtime-second-pass-v1"
    setup = common["offsets"][str(WIDTH)]
    offsets = {mode: setup[f"protected-evidence_{mode}"]["offsets_by_seed"][index] for mode in ("protected","flash")}
    scales = {mode: frozen["scales_by_seed"][mode][index] for mode in offsets}
    assert min(scales.values()) > 0
    threshold = setup["protected-evidence_protected"]["margin_thresholds_by_seed"]["0.25"][index]
    pairs = {a["id"]: (a,b) for a,b in zip(rows[::2],rows[1::2], strict=True) if a["id"]==b["id"]}
    assert len(pairs) == 256
    selected = choose(fixture["questions"])
    core_path = work / f"eval-{name}.json"
    core = read(core_path)
    assert digest(core_path) == identity["core_eval_sha256"]
    stored = {mode: {(r["id"],r["expected"]):r["margin"] for r in core["outcomes"][str(WIDTH)][mode]["fresh_hotpot"]}
              for mode in offsets}
    observations = []
    with attention.installed():
        for question, first in [selected[0],selected[1],*selected]:
            tokens = torch.tensor([r["ids"] for r in pairs[question]], device="cuda")
            assert tokens.shape == (2, WIDTH)
            mask = torch.ones_like(tokens, dtype=torch.bool)

            def score(runtime, order):
                attention.mode = runtime
                batch, allow = (tokens,mask) if order is None else (tokens[order:order+1],mask[order:order+1])
                p, _ = next_logits(model,stack,batch,allow,projection=projection)
                margins = (p[:,1]-p[:,0]).tolist()
                return margins if order is None else margins[0]

            def archive(runtime, order):
                if order is None:
                    return [stored[runtime][question,k] for k in range(2)]
                return stored[runtime][question,order]

            data = {}
            for rep in range(3):
                order = sorted(MODES, key=lambda k: stable(f"{PROTOCOL}:{seed}:{question}:{rep}:{k}"))
                for mode in order:
                    torch.cuda.synchronize()
                    start = perf_counter()
                    margin, route = action(score,first,mode,offsets,scales,threshold)
                    torch.cuda.synchronize()
                    ms=(perf_counter()-start)*1000
                    ref, ref_route = action(archive,first,mode,offsets,scales,threshold)
                    row = data.setdefault(mode,{"wall_ms":[],"gate":route,"archive_gate":ref_route,
                                                "margin":margin,"archive_margin":ref})
                    assert (row["gate"],row["margin"]) == (route,margin)
                    row["wall_ms"].append(ms)
            observations.append({"id":question,"first":first,"policies":data})
    assert [(r["id"], r["first"]) for r in observations[2:]]==selected
    write_json(work / f"cross-runtime-timing-{seed}.json", identity | {"protocol":PROTOCOL,"fixture_sha256":digest(path),
        "calibration_sha256":digest(config),"scales_sha256":digest(mixed),"offset":offsets,"scale":scales,
        "threshold":threshold,"observations":observations[2:]})


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","source","work"):
        p.add_argument(n,type=Path)
    p.add_argument("index",type=int,choices=range(len(SEEDS)))
    a=p.parse_args()
    run(a.root,a.source,a.work,a.index)
