#!/usr/bin/env python3
"""Check full-width prefill and incremental decode on a fixed answerability slice."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from audit_kam_natural_data import digest, stable
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, DECODE_CAP, SEEDS, read


PROTOCOL = "kam-squad-window-cache-shape-pilot-v1"
WIDTHS = (4096, 8192)
POSITIONS = ("first", "last")
READERS = ("tail-32", "flash")
CONFIDENCE = .25


def capture_attention(model):
    from benchmark_kam_full_cached_decode import ExtendedFlash
    from eval_kam_qasper_open_answer import RaggedAttention

    class CaptureAttention(RaggedAttention):
        def __init__(self):
            super().__init__(model)
            self.cache = {}
            self.position = None

        def forward(self, module, q, k, v, mask, dropout=0., scaling=None, **kwargs):
            layer = module.layer_idx
            if self.position is None:
                assert layer not in self.cache
                self.cache[layer] = ExtendedFlash(k, v, self.plan.physical_width)
                return super().forward(module, q, k, v, mask, dropout, scaling, **kwargs)
            assert mask is None and not dropout and module.is_causal and q.size(-2) == 1
            assert scaling == q.size(-1)**-.5
            out = self.cache[layer].step(q[:,:,0], k[:,:,0], v[:,:,0], self.position)
            return out[:,None], None

    return CaptureAttention()


def freeze(depth_manifest, destination):
    fixed = read(depth_manifest)
    items = sorted(fixed["qids"], key=lambda row: stable(PROTOCOL + row["title_sha256"] + row["qids"][0]))
    ids, chosen = {}, set()
    for row in items:
        title = row["title_sha256"]
        if title in chosen:
            continue
        ids[title] = row["qids"]
        chosen.add(title)
        if len(ids) == 8:
            break
    assert len(ids) == 8
    groups = list(ids.values())
    write_json(destination, {"protocol": PROTOCOL, "depth_manifest_sha256": digest(depth_manifest),
        "seed": SEEDS[0], "widths": WIDTHS, "positions": {name: groups[4*i:4*i+4] for i, name in enumerate(POSITIONS)},
        "confidence_threshold": CONFIDENCE, "fidelity_minimum": .99})


def trace(project_at, data, indices, cursor, eos, *, teacher=None, record_history=True, record_stop=False,
          decode_cap=DECODE_CAP):
    work = data.clone()
    rows = len(indices)
    active = torch.ones(rows, device=data.device, dtype=torch.bool)
    history, masks = [], []
    output = torch.zeros((rows,decode_cap),device=data.device,dtype=torch.long)
    counts = torch.zeros(rows,device=data.device,dtype=torch.long)
    if record_stop:
        stops = torch.zeros_like(counts)
    if data.is_cuda:
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for offset in range(decode_cap):
        logits = project_at(work, indices, cursor+offset-1, offset)
        choice = logits.argmax(dim=-1) if teacher is None else teacher[offset].argmax(dim=-1)
        if record_history:
            masks.append(active.clone())
            history.append(logits)
        stop = (choice[:, None] == eos).any(dim=-1) & active
        if record_stop:
            stops = torch.where(stop,choice,stops)
        active &= ~stop
        counts += active
        output[:,offset] = torch.where(active,choice,0)
        work[indices, cursor+offset] = output[:,offset]
        done = not bool(active.any())
        if offset == 0:
            first = perf_counter()-start
            first_logits = logits
        if done:
            break
    full = perf_counter()-start
    peak = torch.cuda.max_memory_allocated()-baseline if data.is_cuda else 0
    result = {"history":history,"masks":masks,"ids":output,"counts":counts,"first_logits":first_logits,"first_seconds":first,
              "generation_seconds":full,"peak_bytes":peak}
    if record_stop:
        result["stop_tokens"] = stops
    return result


def compare(expected, actual):
    assert len(expected["history"]) == len(actual["history"])
    assert all(torch.equal(a,b) for a,b in zip(expected["masks"], actual["masks"], strict=True))
    first_error = (expected["history"][0]-actual["history"][0]).abs()
    base = torch.cat([row[keep] for row,keep in zip(expected["history"], expected["masks"], strict=True)])
    test = torch.cat([row[keep] for row,keep in zip(actual["history"], expected["masks"], strict=True)])
    assert base.shape == test.shape and torch.isfinite(base).all() and torch.isfinite(test).all()
    top = base.topk(2, dim=-1).values
    matched = base.argmax(dim=-1) == test.argmax(dim=-1)
    confident = top[:,0] - top[:,1] >= CONFIDENCE
    error = (base-test).abs()
    return {"decisions":len(base),"matches":int(matched.sum()), "confident_disagreements": int((~matched & confident).sum()),
            "max_abs_logit_delta":float(error.max()), "mean_abs_logit_delta":float(error.mean()),
            "prefill_exact": not bool(first_error.any()), "prefill_max_abs_logit_delta": float(first_error.max())}


@torch.inference_mode()
def run(work, depth, root, source, checkpoints, width):
    from benchmark_kam_full_cached_decode import CachedAdapters, memory
    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens, project
    from eval_kam_qasper_sufficiency import unembed
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from kam_pretrained_adapters import mixed_precision

    audit_path = work/"window-cache-manifest.json"
    spec = read(audit_path)
    depth_manifest = depth/"context-depth-manifest.json"
    assert spec["protocol"] == PROTOCOL and spec["depth_manifest_sha256"] == digest(depth_manifest)
    assert torch.cuda.get_device_name() == GPU
    seed = spec["seed"]
    checkpoint = RUNS.index((seed, "answer_and_abstention"))
    _, model, stack, _, receipt = load_trained(root, source, checkpoints, checkpoint)
    weights = read(depth/"qasper-choice.json")
    assert receipt["adapter_sha256"] == weights["adapter_sha256"][str(seed)]
    ref, cached = RaggedAttention(model), capture_attention(model)
    adapters = CachedAdapters(stack, width)
    eos = torch.tensor(model.generation_config.eos_token_id, device="cuda").reshape(1,-1)
    stack.context(None, False)
    bwidth = width-DECODE_CAP
    rows = {mode: [] for mode in READERS}
    with mixed_precision():
        for position in POSITIONS:
            path = depth/f"{width}-{position}.json"
            assert digest(path) == read(depth_manifest)["files_sha256"][f"{width}-{position}"]
            groups = {tuple(r["id"] for r in group): group for group in read(path)}
            selected = [r for pair in spec["positions"][position] for r in groups[tuple(pair)]]
            for start in range(0,len(selected),BATCH):
                batch = selected[start:start+BATCH]
                data, ids, cursor, lens = batch_tokens(ref, batch)
                assert lens == (bwidth,)*BATCH and data.shape == (BATCH,width)
                cached.plan = ref.plan

                def full(work_ids, indices, positions, offset):
                    return project(model, work_ids, indices, positions)

                def incremental(work_ids, indices, positions, offset):
                    if not offset:
                        cached.cache.clear()
                        adapters.cache.clear()
                        cached.position = adapters.position = None
                        return project(model, work_ids, indices, positions)
                    cached.position = adapters.position = bwidth+offset-1
                    hidden = model.model(input_ids=work_ids[indices, positions][:, None],
                                         position_ids=positions[:, None], use_cache=False).last_hidden_state[:,0]
                    return unembed(model, hidden)

                for mode in READERS:
                    ref.mode = cached.mode = mode
                    with ref.installed():
                        expected = trace(full, data, ids, cursor, eos)
                    with cached.installed(), adapters.installed():
                        observed = trace(incremental, data, ids, cursor, eos, teacher=expected["history"])
                        footprint = memory((cached.cache,adapters.cache))
                    checked = compare(expected, observed)
                    rows[mode].append({"position":position,"ids":[r["id"] for r in batch],"resident_cache":footprint, **checked})
                    cached.cache.clear()
                    adapters.cache.clear()
    aggregate = {}
    for mode, records in rows.items():
        counts = {metric: sum(r[metric] for r in records) for metric in ("decisions", "matches", "confident_disagreements")}
        counts["agreement"] = counts["matches"]/counts["decisions"]
        counts["passes"] = all(r["prefill_exact"] for r in records) and (
            counts["agreement"] >= spec["fidelity_minimum"] and not counts["confident_disagreements"])
        aggregate[mode] = counts
    write_json(work/f"window-cache-{width}.json", {"protocol":PROTOCOL,"width":width,"seed":seed,"gpu":GPU,
        "manifest_sha256":digest(audit_path),"adapter_sha256":receipt["adapter_sha256"],
        "runtime_sha256":digest(Path(__file__)),"outcomes":rows,"aggregate":aggregate})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True,dest="action")
    f = commands.add_parser("freeze")
    f.add_argument("depth_manifest", type=Path)
    f.add_argument("destination", type=Path)
    r = commands.add_parser("run")
    for arg in ("work","depth","root","source","checkpoints"):
        r.add_argument(arg,type=Path)
    r.add_argument("width",type=int,choices=WIDTHS)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.depth_manifest,args.destination)
    else:
        run(args.work,args.depth,args.root,args.source,args.checkpoints,args.width)
