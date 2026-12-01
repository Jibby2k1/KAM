#!/usr/bin/env python3
"""Measure matched hidden trajectories, held-out probes and causal subspace effects."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import ARMS, OPTIONS, SEEDS, TASKS, WIDTH, build_panel, file_hash, model
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld02-mixed-acquisition-hidden-v1"
AGES = (0,16,128,512,2048,4096)
POS = ("0-attention","0-ffn","0-memory","1-attention","1-ffn","1-memory")
RANK = 8


@contextmanager
def tap(net):
    stored = defaultdict(list)
    handles = []

    def capture(place, pre):
        if pre:
            def take(_, args):
                stored[place].append(args[0][:,-1].detach().cpu())
        else:
            def take(_, _args, result):
                stored[place].append(result[:,-1].detach().cpu())
        return take

    for i,layer in enumerate(net.blocks):
        handles.append(layer.norm_ff.register_forward_pre_hook(capture(f"{i}-attention",True)))
        handles.append(layer.register_forward_hook(capture(f"{i}-ffn",False)))
    handles.append(net.blocks[1].register_forward_pre_hook(capture("0-memory",True)))
    handles.append(net.final_norm.register_forward_pre_hook(capture("1-memory",True)))
    try:
        yield stored
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def collect(net, x):
    predictions = []
    with tap(net) as data:
        for part in x.split(64):
            predictions.append(net(part)[:,-1,:OPTIONS].log_softmax(-1).cpu().numpy())
    return {name:torch.cat(data[name]).double().numpy() for name in POS},np.concatenate(predictions)


def spectrum(x,anchor):
    center = x-x.mean(0)
    _, singular, axes = np.linalg.svd(center,full_matrices=False)
    eigenvalues = singular**2/len(x)
    trace = eigenvalues.sum()
    assert trace>0
    p = eigenvalues[eigenvalues>0]/trace
    residual = np.linalg.norm(anchor.T@center,ord="fro")**2
    cov_size = np.linalg.norm(center.T@center,ord="fro")
    anchor_size = np.linalg.norm(anchor.T@anchor,ord="fro")
    return {"variance_trace":float(trace),"effective_rank":float(np.exp(-(p*np.log(p)).sum())),
            "participation_ratio":float(1./np.square(p).sum()),
            "top_eigenvalue_share":float(p[0]),"linear_cka_from_init":float(residual/(cov_size*anchor_size)),
            "eigenvalues":eigenvalues.tolist()}, axes[:RANK]


def probe_fit(train,y):
    center = train.mean(0)
    state = train-center
    gram = state.T@state
    penalty = float(np.trace(gram)/len(gram))*.1
    coefficient = np.linalg.solve(gram+np.eye(len(gram))*penalty,state.T@(y-y.mean(0)))
    return center,coefficient,y.mean(0)


def probe_error(probe,test,y):
    c,w,p = probe
    output = (test-c)@w+p
    return {"accuracy":float((output.argmax(1)==y.argmax(1)).mean()),"mse":float(np.square(output-y).mean())}


def centered(d):
    return d-d.mean(0)


@torch.inference_mode()
def causal(net, train, test, reference, target, case_seed, device):
    C,W,_ = probe_fit(train,reference)
    basis = np.linalg.svd(W,full_matrices=False)[0][:,:RANK-1]
    random = np.random.default_rng(case_seed)
    artificial = np.linalg.qr(random.standard_normal((W.shape[0],RANK-1)))[0]
    z = test-C
    real_delta = (z@basis)@basis.T
    alternative_delta = (z@artificial)@artificial.T
    sizes = np.linalg.norm(real_delta,axis=1)
    placebo_sizes = np.linalg.norm(alternative_delta,axis=1)
    alternative_delta *= (sizes/np.maximum(placebo_sizes,1e-16))[:,None]
    assert np.allclose(np.linalg.norm(alternative_delta,axis=1),sizes,rtol=1e-11,atol=1e-11)
    metrics = {}
    for tag,arr in (("intact",test),("probe_removed",test-real_delta),("random_removed",test-alternative_delta)):
        h = torch.as_tensor(arr,device=device,dtype=net.lm_head.weight.dtype)
        logits = net.lm_head(net.final_norm(h))[:,:OPTIONS].log_softmax(-1)
        y = torch.tensor(target,device=device,dtype=torch.long)
        nll = -logits.gather(1,y[:,None])[:,0]
        metrics[tag] = {"accuracy":float((logits.argmax(1)==y).float().mean()),
                        "mean_nll":float(nll.mean()),"pointwise_nll":nll.tolist()}
    return {"conditions":metrics,"mean_displacement_l2":float(sizes.mean()),"projection_rank":RANK-1}


def run(work,fits,arm,seed):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    use = torch.device("cuda")
    f = fits/"manifest.json"
    lock = read(f)
    source = fits/f"{arm}-{seed}"
    receipt = read(source/"outcome.json")
    assert receipt["manifest_sha256"]==file_hash(f) and len(lock["arms"])==4
    net = model(seed,arm,use)
    val,val_p = build_panel("validation",WIDTH,lock,use)
    test,test_p = build_panel("test",WIDTH,lock,use)
    within,base,directions,interventions = {},{},{},{}
    started = perf_counter()
    for age in AGES:
        s = str(age)
        snapshot = source/f"{age}.pt"
        assert file_hash(snapshot)==receipt["trace"][s]["checkpoint_sha256"]
        ckpt = torch.load(snapshot,map_location="cpu",weights_only=True)
        assert ckpt["step"]==age and ckpt["manifest_sha256"]==file_hash(f)
        net.load_state_dict(ckpt["model"])
        # The fitted checkpoint receipts used inference mode with training-mode
        # modules. Switching MultiheadAttention's fast path can move near ties.
        net.train()
        stage = {}
        for j,task in enumerate(TASKS):
            train,target_train = val[j]
            x,target = test[j]
            states,_ = collect(net,train)
            held,actual = collect(net,x)
            if not net.memory_layers:
                assert np.array_equal(states["0-ffn"],states["0-memory"])
                assert np.array_equal(states["1-ffn"],states["1-memory"])
            if age==0:
                base[task] = {name:centered(h) for name,h in held.items()}
                directions[task] = {}
            Y0,Y1 = (val_p,test_p) if j==0 else (np.eye(OPTIONS)[target_train],np.eye(OPTIONS)[target])
            stages = {}
            for name in POS:
                geometry, axes = spectrum(held[name],base[task][name])
                if age==0:
                    directions[task][name] = axes
                    assert abs(geometry["linear_cka_from_init"]-1.)<1e-10
                angles = np.linalg.svd(axes@directions[task][name].T,compute_uv=False)
                stages[name] = geometry|{"mean_squared_top8_cosine_from_init":float(np.square(angles).mean()),
                                         "heldout_linear_probe":probe_error(probe_fit(states[name],Y0),held[name],Y1)}
            stage[task] = stages
            if age==AGES[-1]:
                paired = causal(net,states["1-memory"],held["1-memory"],Y0,target,seed+17*j,use)
                observed = receipt["test"][str(WIDTH)][task]
                computed = -actual[np.arange(len(target)),target]
                assert np.array_equal(actual.argmax(1)==target,observed["right"])
                assert np.allclose(computed,observed["loss"],rtol=2e-6,atol=2e-6)
                direct = paired["conditions"]["intact"]["mean_nll"]
                paired["direct_readout_mean_nll_delta"] = direct-observed["nll"]
                assert abs(paired["direct_readout_mean_nll_delta"])<1e-4
                paired["matched_recorded_full_forward"] = True
                interventions[task] = paired
        within[s] = stage
    work.mkdir(parents=True,exist_ok=True)
    write_json(work/f"{arm}-{seed}.json",{"protocol":PROTOCOL,"script_sha256":file_hash(Path(__file__)),
                   "fit_manifest_sha256":file_hash(f),"fit_outcomes_sha256":file_hash(source/"outcome.json"),
                   "seed":seed,"arm":arm,"checkpoint_ages":AGES,"summary":within,"interventions":interventions,
                   "final_only_causal_ablation":True,"seconds":perf_counter()-started,"gpu":torch.cuda.get_device_name()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("fits",type=Path)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    run(a.work,a.fits,a.arm,a.seed)
