#!/usr/bin/env python3
"""Test independently generated output and wall time for the cached response window."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest, stable
from diagnose_kam_window_cache import BATCH, DECODE_CAP, POSITIONS, SEEDS, WIDTHS, capture_attention, trace
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read


PROTOCOL = "kam-squad-32-window-closed-loop-cache-v1"
ARMS = ("uncached","cached")


def freeze(depth, pilot, output):
    previous, manifest = read(pilot),read(depth)
    assert previous["depth_manifest_sha256"] == digest(depth)
    prior_ids = {k for groups in previous["positions"].values() for group in groups for k in group}
    used = {r["title_sha256"] for r in manifest["qids"] if prior_ids.intersection(r["qids"])}
    cases = []
    for r in sorted(manifest["qids"],key=lambda row:stable(PROTOCOL+row["qids"][0])):
        title = r["title_sha256"]
        if title in used:
            continue
        cases.append(r)
        used.add(title)
        if len(cases) == 24:
            break
    assert len(cases) == 24 and len(used) == 32
    write_json(output,{"protocol":PROTOCOL,"depth_manifest_sha256":digest(depth),"pilot_manifest_sha256":digest(pilot),
        "widths":WIDTHS,"seeds":SEEDS,"cases":{name:cases[12*i:12*(i+1)] for i,name in enumerate(POSITIONS)}})


def run(work, depth, root, source, checkpoints, seed, width):
    import torch

    from benchmark_kam_full_cached_decode import CachedAdapters, memory
    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens, project
    from eval_kam_qasper_sufficiency import unembed
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from kam_pretrained_adapters import mixed_precision

    path = work/"window-cache-closed-loop-manifest.json"
    spec = read(path)
    source_manifest = depth/"context-depth-manifest.json"
    assert spec["protocol"] == PROTOCOL and spec["depth_manifest_sha256"] == digest(source_manifest)
    assert torch.cuda.get_device_name() == GPU and seed in spec["seeds"] and width in spec["widths"]
    _, model, stack, _, ckpt = load_trained(root,source,checkpoints,RUNS.index((seed,"answer_and_abstention")))
    assert ckpt["adapter_sha256"] == read(depth/"qasper-choice.json")["adapter_sha256"][str(seed)]
    stack.context(None,False)
    eos = torch.tensor(model.generation_config.eos_token_id,device="cuda").reshape(1,-1)
    reference, candidate = RaggedAttention(model),capture_attention(model)
    reference.mode = candidate.mode = "tail-32"
    adapters = CachedAdapters(stack,width)
    live = width-DECODE_CAP
    batches = []

    def full(data, indices, pos, offset):
        return project(model,data,indices,pos)

    def incremental(data, indices, pos, offset):
        if not offset:
            candidate.position = adapters.position = None
            candidate.cache.clear()
            adapters.cache.clear()
            return project(model,data,indices,pos)
        candidate.position = adapters.position = live+offset-1
        hidden = model.model(input_ids=data[indices,pos][:,None],position_ids=pos[:,None],
                             use_cache=False).last_hidden_state[:,0]
        return unembed(model,hidden)

    with torch.inference_mode(),mixed_precision():
        for side in POSITIONS:
            fixture = depth/f"{width}-{side}.json"
            assert digest(fixture) == read(source_manifest)["files_sha256"][f"{width}-{side}"]
            groups = {tuple(r["id"] for r in pair):pair for pair in read(fixture)}
            selected = [r for pair in spec["cases"][side] for r in groups[tuple(pair["qids"])]]
            for at in range(0,len(selected),BATCH):
                rows = selected[at:at+BATCH]
                data, indices, end, lengths = batch_tokens(reference,rows)
                assert lengths == (live,)*BATCH
                candidate.plan = reference.plan
                if not batches:
                    with reference.installed():
                        full(data,indices,end-1,0)
                    with candidate.installed(),adapters.installed():
                        for offset in range(DECODE_CAP):
                            incremental(data,indices,end+offset-1,offset)
                    candidate.cache.clear()
                    adapters.cache.clear()
                timings, results = {}, {}
                order = ARMS if (len(batches)+SEEDS.index(seed))%2 == 0 else ARMS[::-1]
                for arm in order:
                    if arm == "cached":
                        with candidate.installed(),adapters.installed():
                            scores = trace(incremental,data,indices,end,eos,record_history=False)
                        footprint = memory((candidate.cache,adapters.cache))
                        candidate.cache.clear()
                        adapters.cache.clear()
                    else:
                        with reference.installed():
                            scores = trace(full,data,indices,end,eos,record_history=False)
                    timings[arm] = {k:scores[k] for k in ("first_seconds","generation_seconds","peak_bytes")}
                    results[arm] = scores
                a,b = (results[x] for x in ARMS)
                exact = ((a["ids"] == b["ids"]).all(dim=-1) & (a["counts"] == b["counts"])).tolist()
                batches.append({"ids":[r["id"] for r in rows],"position":side,"order":order,"exact_outputs":exact,
                    "first_logits_exact":torch.equal(a["first_logits"],b["first_logits"]),
                    "tokens":{k:results[k]["counts"].tolist() for k in ARMS},"timing":timings,"resident_cache":footprint})
    write_json(work/f"window-cache-closed-loop-{width}-{seed}.json",{"protocol":PROTOCOL,"seed":seed,"width":width,
        "gpu":GPU,"adapter_sha256":ckpt["adapter_sha256"],"manifest_sha256":digest(path),"batches":batches})


def summarize(work):
    manifest = work/"window-cache-closed-loop-manifest.json"
    spec, choice = read(manifest),read(work/"qasper-choice.json")
    expected = [k for side in POSITIONS for group in spec["cases"][side] for k in group["qids"]]
    ranks, hashes = {}, {}
    for width,seed in product(WIDTHS,SEEDS):
        path = work/f"window-cache-closed-loop-{width}-{seed}.json"
        raw = read(path)
        assert (raw["protocol"],raw["width"],raw["seed"]) == (PROTOCOL,width,seed)
        assert raw["manifest_sha256"] == digest(manifest) and raw["adapter_sha256"] == choice["adapter_sha256"][str(seed)]
        assert [k for r in raw["batches"] for k in r["ids"]] == expected
        ranks[width,seed] = raw["batches"]
        hashes[path.stem] = digest(path)
    rows = {}
    for width in WIDTHS:
        batch = [ranks[width,seed] for seed in SEEDS]
        timing = {arm:{k:np.array([[r["timing"][arm][k] for r in part] for part in batch])
                       for k in ("first_seconds","generation_seconds","peak_bytes")} for arm in ARMS}
        matches = sum(sum(r["exact_outputs"]) for part in batch for r in part)
        first_exact = all(r["first_logits_exact"] for part in batch for r in part)
        fraction = 1-timing["cached"]["generation_seconds"]/timing["uncached"]["generation_seconds"]
        draw = np.random.default_rng(731827).integers(fraction.shape[1],size=(10000,fraction.shape[1]))
        saving = float(np.median(fraction))
        interval = np.quantile(np.median(fraction[:,draw],axis=(0,2)),(.025,.975)).tolist()
        coverage = len(expected)*len(SEEDS)
        rows[width] = {"matches":matches,"presentations":coverage,"bitwise_first_logits":first_exact,
            "median_completion_fraction_saved":saving,"batch_bootstrap95_given_seeds":interval,
            "passes":matches == coverage and first_exact and saving >= .25,
            "latency_and_memory":{arm:{k:dict(zip(("p50","p95"),np.quantile(value,(.5,.95)).tolist(), strict=True))
                                      for k,value in arm_timing.items()} for arm,arm_timing in timing.items()}}
    return {"protocol":PROTOCOL,"manifest_sha256":digest(manifest),"raw_sha256":hashes,"widths":rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    methods = parser.add_subparsers(dest="action",required=True)
    for action, fields in (("freeze",("depth","pilot","output")),("run",("work","depth","root","source","checkpoints")),
                           ("summary",("work","output"))):
        cmd = methods.add_parser(action)
        for field in fields:
            cmd.add_argument(field,type=Path)
        if action == "run":
            cmd.add_argument("seed",type=int,choices=SEEDS)
            cmd.add_argument("width",type=int,choices=WIDTHS)
    a = parser.parse_args()
    if a.action == "freeze":
        freeze(a.depth,a.pilot,a.output)
    elif a.action == "run":
        run(a.work,a.depth,a.root,a.source,a.checkpoints,a.seed,a.width)
    else:
        write_json(a.output,summarize(a.work))
