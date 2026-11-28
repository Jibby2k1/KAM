#!/usr/bin/env python3
"""Attribute measured GPU prefill time to nonoverlapping reader components."""
import argparse
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile as trace, record_function

from benchmark_kam_causal_proxy_tiles import SHAPES
from benchmark_kam_sparse_kernel_tuning import BASELINE, TunedAttention, read, select
from benchmark_kam_sparse_live_read import profile
from eval_kam_backbone_shortlist import load
from eval_kam_pretrained import next_logits
from kam_adapter_preservation import SEEDS, digest
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json

PROTOCOL = "kam-prefill-component-v1"
STAGES = ("feed_forward", "backbone_attention", "backbone_attention_kernel", "live_adapter")
MODES = ("flash", "protected", "tuned")


@contextmanager
def ranges(model, stack, attention):
    scopes = [(layer.mlp,"feed_forward") for layer in model.model.layers]
    scopes += [(layer.self_attn,"backbone_attention") for layer in model.model.layers]
    scopes += [(layer,"live_adapter") for layer in stack.modules]
    scopes.append((attention,"backbone_attention_kernel"))
    restores = []
    for scope,key in scopes:
        original = scope.forward
        def wrapped(*args, _name=key, _forward=original, **kwargs):
            with record_function("kam:" + _name):
                return _forward(*args, **kwargs)
        restores.append((scope, original))
        scope.forward = wrapped
    try:
        yield
    finally:
        for module,original in restores:
            module.forward = original


def collect(action):
    torch.cuda.synchronize()
    with trace(activities=(ProfilerActivity.CPU,ProfilerActivity.CUDA), record_shapes=False) as p:
        action()
        torch.cuda.synchronize()
    scopes = {event.key.removeprefix("kam:"): (event.count, event.device_time_total / 1000)
              for event in p.key_averages() if event.key.startswith("kam:")}
    assert set(scopes)==set(STAGES)
    assert [scopes[stage][0] for stage in STAGES] == [32,32,32,4]
    devices = [event for event in p.events() if event.device_type==DeviceType.CUDA]
    assert len(devices)>0
    total = sum(r.device_time_total for r in devices)/1000
    assert total>0 and all(milliseconds>0 for _, milliseconds in scopes.values())
    times = {stage: scopes[stage][1] for stage in STAGES}
    projection = times["backbone_attention"]-times["backbone_attention_kernel"]
    unassigned = total-times["backbone_attention"]-times["feed_forward"]-times["live_adapter"]
    assert projection>0 and unassigned>-.02*total
    return {"cuda_activity_ms":total,"cuda_events":len(devices),"named_scopes":times,
            "attention_projections_ms":projection,"unassigned_ms":unassigned}


@torch.inference_mode()
def run(root,source,work,index):
    seed = SEEDS[0]
    batch,width = SHAPES[index]
    shape = f"{batch}x{width}"
    setting_path = work/"sparse-kernel-calibration.json"
    setting = read(setting_path)
    assert setting["gpu"]==GPU and setting["selected"][shape]==select(setting["records"][shape]["trials"])
    fixture_path = work/"transfer-manifest.json"
    source_path = work/f"transfer-{width}.json"
    assert digest(source_path)==read(fixture_path)["fixture"][str(width)]["sha256"]
    model,stack,projection,_,checkpoint,attention = load(root,source,work,seed,TunedAttention)
    attention.config = setting["selected"][shape]
    tokens = torch.tensor([b["windows"][0][:-1] for b in read(source_path)["pg19"][:batch]],device="cuda")
    mask = torch.ones_like(tokens,dtype=torch.bool)

    def action(arm):
        attention.mode = arm
        return next_logits(model,stack,tokens,mask,projection=projection)[0]

    def actions(modes):
        return {arm: lambda arm=arm: action(arm) for arm in modes}

    arms = MODES if attention.config!=BASELINE else MODES[:2]
    results = {k: [] for k in arms}
    with attention.installed():
        if "tuned" in arms:
            assert torch.equal(action("protected"),action("tuned"))
        runtime = profile(actions(arms),repeats=15)
    with ranges(model,stack,attention), attention.installed():
        for j in range(3):
            for arm,invoke in actions(arms[j:]+arms[:j]).items():
                results[arm].append(collect(invoke))
    write_json(work/f"component-{shape}.json",{"protocol":PROTOCOL,"gpu":GPU,"seed":seed,"checkpoint_sha256":checkpoint,
        "fixture_sha256":digest(fixture_path),"selection_sha256":digest(setting_path),"shape":shape,
        "components":results,"untraced_profile":runtime,"kernel_config":attention.config})


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root","source","work"):
        cli.add_argument(name,type=Path)
    cli.add_argument("index",type=int,choices=range(len(SHAPES)))
    args=cli.parse_args()
    run(args.root,args.source,args.work,args.index)
