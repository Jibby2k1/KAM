#!/usr/bin/env python3
"""Refit matched positional controls with fixed exposure and fresh width transfer."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from kam.data.markov_induction import posterior_predictive
from kam.transformer.positional_controls import RotaryCausalAttention,TranslatedSinusoid
from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import ALPHA, OPTIONS, PANEL, SEEDS, STEP_BATCH, STEPS, TASKS, WIDTH, bundle_hash, file_hash, generate, measure, model
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld04-mixed-position-training-v1"
ARMS = ("T1","K1")
MODES = ("native-reference","offset-trained","rotary-trained")
WIDTHS = (48,80,112)
EPISODE_SEED = 660019
EPISODE_SPLIT = 619
RANGE = 48
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ("scripts/kam_mixed_position_training.py","scripts/kam_mixed_capability_acquisition.py",
          "kam/transformer/positional_controls.py")


def freeze(work,parent):
    p = parent/"manifest.json"
    lock = read(p)
    attest = {}
    for w in WIDTHS:
        items = generate(EPISODE_SEED,EPISODE_SPLIT,PANEL,w)
        hashes = {task:bundle_hash(*part) for task,part in zip(TASKS,items,strict=True)}
        assert not set(hashes.values()).intersection(
            h for split in lock["heldout_hashes"].values() for cases in split.values() for h in cases.values())
        attest[str(w)] = hashes
    original = {}
    for arm in ARMS:
        for seed in SEEDS:
            directory = parent/f"{arm}-{seed}"
            raw = directory/"outcome.json"
            info = read(raw)
            assert info["manifest_sha256"]==file_hash(p)
            original[directory.name] = {"receipt_sha256":file_hash(raw),
                                        "checkpoint_sha256":info["trace"][str(STEPS)]["checkpoint_sha256"],
                                        "train_sample_sha256":info["train_sample_sha256"]}
    work.mkdir(parents=True,exist_ok=True)
    write_json(work/"manifest.json",{"protocol":PROTOCOL,"parent_sha256":file_hash(p),
             "sources":{k:file_hash(ROOT/k) for k in SOURCE},"references":original,
             "widths":WIDTHS,"modes":MODES,"arms":ARMS,"seeds":SEEDS,"test_locks":attest,
             "primary":"fresh 80-token delayed copy treatment minus same-exposure absolute reference",
             "minimum_improvement_points":20,"maximum_48_accuracy_loss_points":2,
             "offset_bounds_inclusive":[-RANGE,RANGE],"training_steps":STEPS,"labeled_batch_size":STEP_BATCH})


def material(plan,device):
    out = {}
    for width in WIDTHS:
        values = generate(EPISODE_SEED,EPISODE_SPLIT,PANEL,width)
        pins = {task:bundle_hash(*v) for task,v in zip(TASKS,values,strict=True)}
        assert pins==plan["test_locks"][str(width)]
        em = [(torch.tensor(tokens,device=device,dtype=torch.long),y) for tokens,y in values]
        probs = posterior_predictive(values[0][0][:,1:].astype(np.int64),np.full((OPTIONS,OPTIONS),ALPHA))[:,-1]
        out[width] = (em,probs)
    return out


def install(net,mode,device):
    if mode=="rotary-trained":
        net.position = torch.nn.Identity()
        for block in net.blocks:
            block.attn = RotaryCausalAttention(block.attn,minimum=-RANGE,
                                               maximum=max(WIDTHS)+RANGE).to(device)
    else:
        phase = TranslatedSinusoid(net.config.d_model,minimum=-RANGE,maximum=max(WIDTHS)+RANGE).to(device)
        saved = net.position.table
        assert torch.equal(saved,phase.table[RANGE:RANGE+len(saved)])
        net.position = phase


def set_offsets(net,offset,mode):
    if mode=="rotary-trained":
        for block in net.blocks:
            block.attn.offset=offset
    else:
        net.position.offset=offset


def run(work,parent,arm,mode,seed,smoke=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    manifest = work/"manifest.json"
    plan = read(manifest)
    assert plan["protocol"]==PROTOCOL and all(file_hash(ROOT/p)==h for p,h in plan["sources"].items())
    assert plan["parent_sha256"]==file_hash(parent/"manifest.json")
    device = torch.device("cpu" if smoke else "cuda")
    if not smoke:
        torch.cuda.reset_peak_memory_stats()
    net = model(seed,arm,device)
    ref_dir = parent/f"{arm}-{seed}"
    evidence = plan["references"][ref_dir.name]
    assert file_hash(ref_dir/"outcome.json")==evidence["receipt_sha256"]
    out = work/(("smoke-" if smoke else "")+f"{arm}-{mode}-{seed}")
    out.mkdir(parents=True,exist_ok=True)
    runtime = {}
    if mode=="native-reference":
        file = ref_dir/f"{STEPS}.pt"
        assert file_hash(file)==evidence["checkpoint_sha256"]
        net.load_state_dict(torch.load(file,map_location="cpu",weights_only=True)["model"])
        elapsed = read(ref_dir/"outcome.json")["trace"][str(STEPS)]["train_seconds"]
        install(net,mode,device)
    else:
        install(net,mode,device)
        n_steps = 2 if smoke else STEPS
        rows = generate(seed,701,n_steps*STEP_BATCH//len(TASKS),WIDTH)
        pins = {task:bundle_hash(*v) for task,v in zip(TASKS,rows,strict=True)}
        if not smoke:
            assert evidence["train_sample_sha256"]==pins
        xs,ys = (torch.as_tensor(np.stack([
            group[i].reshape(n_steps,STEP_BATCH//len(TASKS),*(group[i].shape[1:])) for group in rows],axis=1).reshape(
                n_steps,STEP_BATCH,*(rows[0][i].shape[1:])),device=device,dtype=torch.long) for i in (0,1))
        shifts = np.random.default_rng(seed+691177).integers(-RANGE,RANGE+1,size=n_steps)
        opt = torch.optim.AdamW((v for v in net.parameters() if v.requires_grad),
                                lr=.001,weight_decay=.01,fused=device.type=="cuda")
        if not smoke:
            torch.cuda.synchronize()
        start = perf_counter()
        for t in range(n_steps):
            if mode=="offset-trained":
                set_offsets(net,int(shifts[t]),mode)
            opt.zero_grad(set_to_none=True)
            logits=net(xs[t])[:,-1,:OPTIONS]
            loss=cross_entropy(logits,ys[t])
            loss.backward()
            opt.step()
        if not smoke:
            torch.cuda.synchronize()
        elapsed = perf_counter()-start
        checkpoint = out/f"{n_steps}.pt"
        pending = checkpoint.with_suffix(".pending")
        torch.save({"model":net.state_dict(),"optimizer":opt.state_dict(),"training_time":elapsed,
                    "stage":mode,"manifest_sha256":file_hash(manifest)},pending)
        pending.replace(checkpoint)
        runtime["new_checkpoint_sha256"]=file_hash(checkpoint)
    set_offsets(net,0,mode)
    panel = material(plan,device)
    if mode=="rotary-trained":
        sample = panel[WIDTH][0][1][0][:8]
        with torch.inference_mode():
            origin = net(sample)
            set_offsets(net,32,mode)
            shifted = net(sample)
            torch.testing.assert_close(origin,shifted,rtol=1e-4,atol=1e-4)
            runtime["largest_logit_error_under_translation"] = float((origin-shifted).abs().max())
        set_offsets(net,0,mode)
    test=measure(net,panel,True)
    write_json(out/"outcome.json",{"protocol":PROTOCOL,"arm":arm,"mode":mode,"seed":seed,"test":test,
               "manifest_sha256":file_hash(manifest),"train_sample_sha256":evidence["train_sample_sha256"],
               "train_seconds":elapsed,"gpu":torch.cuda.get_device_name() if not smoke else None,
               "profile":runtime,"peak_total_bytes":torch.cuda.max_memory_allocated() if not smoke else 0})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=("freeze","run","smoke"))
    ap.add_argument("work",type=Path)
    ap.add_argument("parent",type=Path)
    ap.add_argument("--arm",choices=ARMS)
    ap.add_argument("--mode",choices=MODES)
    ap.add_argument("--seed",type=int,choices=SEEDS)
    args=ap.parse_args()
    if args.phase=="freeze":
        freeze(args.work,args.parent)
    else:
        run(args.work,args.parent,args.arm,args.mode,args.seed,args.phase=="smoke")
