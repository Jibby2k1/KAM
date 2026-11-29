#!/usr/bin/env python3
"""Compare stable eager and CUDA-graph prefill on the same BF16 reader."""
import argparse
from pathlib import Path
from time import perf_counter_ns

import torch
from torch.nn import functional as F

from benchmark_kam_fused_swiglu import LlamaSwiGLU
from benchmark_kam_query_graph import unpadded_dispatch
from benchmark_kam_sparse_kernel_tuning import TunedAttention
from benchmark_kam_sparse_live_read import profile
from eval_kam_evidence_loss_extensions import RUNS, load_checkpoint
from eval_kam_pretrained import next_logits
from kam_adapter_preservation import SEEDS, digest
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_pretrained_adapters import mixed_precision
from prepare_kam_evidence_loss import read

PROTOCOL = "kam-prefill-graph-v1"
SHAPES = ((1,4096),(4,4096),(1,8192),(4,8192))


def allocated():
    return {"active": torch.cuda.memory_allocated(), "reserved": torch.cuda.memory_reserved()}


def delta(a, b):
    return {k: b[k]-v for k,v in a.items()}


def capture(call, sample):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call(sample)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    start = allocated()
    static = sample.clone()
    graph = torch.cuda.CUDAGraph()
    stamp = perf_counter_ns()
    with torch.cuda.graph(graph, stream=stream):
        output = call(static)
    torch.cuda.synchronize()
    elapsed = (perf_counter_ns()-stamp)/1e6
    resident = delta(start, allocated())

    def replay(tokens):
        static.copy_(tokens)
        graph.replay()
        return output

    return graph, replay, elapsed, resident


def one_policy(model, stack, projection, policy, attention, activation, tokens, dataset):
    attention.mode = policy
    mask = torch.ones_like(tokens,dtype=torch.bool)
    positions = torch.arange(tokens.size(1),device="cuda").unsqueeze(0).expand(tokens.size(0),-1).contiguous()

    def ordinary(sample):
        activation.mode = "separate"
        return next_logits(model,stack,sample,mask,projection=projection)[0]

    def static_eager(sample, mode):
        activation.mode = mode
        stack.context(None,False)
        with mixed_precision():
            hidden = model.model(input_ids=sample,position_ids=positions,use_cache=False).last_hidden_state
            return F.linear(hidden[:, -1:, :],projection)[:, 0, :].float()

    with attention.installed():
        expected = [ordinary(sample) for sample in dataset]
    bits = sum(x.numel() for x in expected)
    modes = ("separate","reuse")
    graphs, residency, rejected = {}, {}, {}
    checks = list(zip(dataset,expected,strict=True))
    with unpadded_dispatch(model,attention):
        for mode in modes:
            differences = []
            for i,(sample,want) in enumerate(checks):
                actual = static_eager(sample,mode)
                if not torch.equal(want,actual):
                    differences.append({"arrival_group":i,"max_abs_delta":float((want-actual).abs().max()),
                                        "changed_logits":int((want!=actual).sum())})
            if differences:
                rejected[f"{mode}_eager"] = differences
        if rejected:
            return {"fidelity_failure":rejected}
        for mode in modes:
            graph, replay, capture_ms, memory = capture(lambda x: static_eager(x,mode),tokens)
            evaluated = 0
            for i,(sample,want) in enumerate([*checks,checks[0]]):
                actual = replay(sample)
                if torch.equal(want,actual):
                    evaluated += want.numel()
                else:
                    rejected.setdefault(f"{mode}_graph",[]).append(
                        {"arrival_group":i,"max_abs_delta":float((want-actual).abs().max()),
                         "changed_logits":int((want!=actual).sum())})
            graphs[mode] = (graph,replay)
            residency[mode] = {"replay_equal_logits":evaluated,"graph_capture_ms":capture_ms,
                               "graph_retained_bytes":memory}
        timings = None
        if not rejected:
            actions = {f"{mode}_eager":lambda mode=mode: static_eager(tokens,mode) for mode in modes}
            actions.update({f"{mode}_graph":lambda mode=mode: graphs[mode][1](tokens) for mode in modes})
            timings = profile(actions,repeats=25)
    torch.cuda.synchronize()
    for graph, _ in graphs.values():
        graph.reset()
    if rejected:
        return {"fidelity_failure":rejected,"capture":residency}
    return {"eager_equal_logits_per_activation":bits,"capture":residency,"timing":timings}


@torch.inference_mode()
def run(root,source,work,index,output=None):
    assert torch.cuda.get_device_name()==GPU
    batch,width = SHAPES[index]
    shape = f"{batch}x{width}"
    schedule = work/"sparse-kernel-calibration.json"
    manifest = work/"transfer-manifest.json"
    inputs = work/f"transfer-{width}.json"
    assert read(manifest)["fixture"][str(width)]["sha256"]==digest(inputs)
    index = RUNS.index((SEEDS[0],"evidence"))
    _,info,model,stack,projection,_ = load_checkpoint(root,source,work,index)
    attention = TunedAttention(model)
    attention.config = read(schedule)["selected"][shape]
    panel = read(inputs)
    dataset = [torch.tensor([r["ids"] for r in panel["retrieval"][i:i+batch]],device="cuda")
               for i in range(0,8,batch)]
    assert len(dataset)==8//batch
    tokens = torch.tensor([book["windows"][0][:-1] for book in panel["pg19"][:batch]],device="cuda")
    result={}
    activation = LlamaSwiGLU(model,preserve_tiny=True)
    with activation.installed():
        for policy in ("tuned","flash"):
            result[policy]=one_policy(model,stack,projection,policy,attention,activation,tokens,dataset)
            torch.cuda.empty_cache()
    write_json(output or work/f"prefill-graph-{shape}.json",info | {"protocol":PROTOCOL,"shape":shape,
        "fixture_sha256":digest(manifest),"config_sha256":digest(schedule),"config":attention.config,
        "results":result})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","source","work"):
        p.add_argument(key,type=Path)
    p.add_argument("index",type=int,choices=range(len(SHAPES)))
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    run(args.root,args.source,args.work,args.index,args.output)
