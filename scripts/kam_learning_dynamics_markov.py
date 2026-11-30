#!/usr/bin/env python3
"""Paired developmental trajectories on independent Dirichlet–Markov episodes."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn.functional import cross_entropy

from kam.data.markov_induction import episodes, posterior_predictive, posterior_unigram
from kam.memory import SparseMemoryConfig, SparseSeparableMemory
from kam.phase6.parameter_trace import ParameterTraceRecorder, tensor_hash
from kam.transformer.config import TransformerConfig
from kam.transformer.decoder import ModernDecoder
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld04-markov-trajectory-v1"
ARMS = ("T0", "T1", "K0", "K1")
MATRIX_PRIOR = .5
STATES, WIDTH, BATCH = 8, 64, 32
D_MODEL, D_FF, N_LAYERS, SUPPORTS, TOP_K = 48, 128, 2, 32, 4
STEPS = 1024
PANELS = 128
SEEDS = (570351, 570367, 570391)
CHECKPOINTS = (0,1,2,3,4,6,8,10,12,16,20,24,32,40,48,64,80,96,128,160,192,256,
               320,384,448,512,640,768,896,1024)
LENGTHS = (8,16,32,64,128)
EVAL_SEED = 570488
FILES = ("scripts/kam_learning_dynamics_markov.py", "kam/data/markov_induction.py", "kam/memory/sparse_kam.py",
         "kam/memory/routers.py", "kam/memory/gates.py", "kam/memory/experts.py",
         "kam/transformer/decoder.py", "kam/transformer/layers.py", "kam/phase6/parameter_trace.py")


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def pins():
    root = Path(__file__).resolve().parents[1]
    return {name: hash_file(root/name) for name in FILES}


def freeze(work):
    inputs = validation_panels()
    write_json(work/"ld-markov-manifest.json", {"protocol":PROTOCOL, "source_sha256":pins(),
               "arms":ARMS, "seeds":SEEDS, "optimizer":{"lr":.001,"weight_decay":.01,"betas":[.9,.999]},
               "training":{"batch":BATCH,"context":WIDTH,"steps":STEPS,"initial_concentration":MATRIX_PRIOR},
               "architecture":{"dim":D_MODEL,"ffn":D_FF,"layers":N_LAYERS,"heads":4,"supports":SUPPORTS,"top_k":TOP_K,
                               "positions":"sinusoidal","dropout":0.},
               "evaluation":{"episodes":PANELS,"seed":EVAL_SEED,"validation_matrix_sha256":inputs["matrix_sha256"],
                             "contexts":LENGTHS,"prior_shifts":[.1,2.],"checkpoints":CHECKPOINTS,
                             "primary_guard":"K1 minus T1 oracle KL <= -0.01 nats at 64 on held-out episodes"}})


def construct(seed, arm, device):
    cfg = TransformerConfig(d_model=D_MODEL,n_heads=4,n_layers=N_LAYERS,d_ff=D_FF,
                            vocab_size=STATES,max_seq_len=max(LENGTHS),positional_encoding="sinusoidal")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        baseline = ModernDecoder(cfg)
        if arm.startswith("K"):
            geom = "fixed_random" if arm == "K0" else "learned_full"
            memory = SparseMemoryConfig(d_model=D_MODEL,num_supports=SUPPORTS,top_k=TOP_K,geometry_mode=geom)
            baseline.memory_layers.extend(SparseSeparableMemory(memory,seed=seed+i) for i in range(N_LAYERS))
        elif arm == "T1":
            bank = 2 * SUPPORTS * D_MODEL + D_MODEL + 1
            wider = D_FF + round(bank/(3*D_MODEL+2))
            torch.manual_seed(seed)
            matched = ModernDecoder(replace(cfg,d_ff=wider))
            common = {k:v for k,v in baseline.state_dict().items() if v.shape == matched.state_dict()[k].shape}
            assert set(matched.load_state_dict(common,strict=False).missing_keys) == (
                set(matched.state_dict()) - set(common))
            baseline = matched
        return baseline.to(device)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def optimizer(model, device):
    return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.001,weight_decay=.01,
                             fused=device.type=="cuda")


def data_panel(split, number, width, prior):
    data = episodes(split=split,seed=EVAL_SEED,batch=number,rows=PANELS,states=STATES,width=width,concentration=prior)
    seen = data.symbols[:,:-1]
    oracle = posterior_predictive(seen,np.full((STATES,STATES),prior))
    return {"inputs":seen,"answers":data.symbols[:,1:],"oracle":oracle,
            "laplace":posterior_predictive(seen,np.ones((STATES,STATES))),"unigram":posterior_unigram(seen,STATES),
            "matrix_sha256":data.matrix_ids()}


def validation_panels():
    return data_panel("validation",0,WIDTH,MATRIX_PRIOR)


@contextmanager
def route_capture(model):
    rows = [None] * len(model.memory_layers)
    handles = []
    for i,layer in enumerate(model.memory_layers):
        def capture(_m, _inp, route, index=i):
            rows[index] = (route.indices.detach(), route.weights.detach())
        handles.append(layer.router.register_forward_hook(capture))
    try:
        yield rows
    finally:
        for hook in handles:
            hook.remove()


def route_stats(routes):
    states = []
    for route in routes:
        index,weights = (x.flatten().cpu().numpy() for x in route)
        counts = np.bincount(index,minlength=SUPPORTS)
        mass = np.bincount(index,weights=weights,minlength=SUPPORTS)

        def effective(values):
            p = values[values>0] / values.sum()
            return float(np.exp(-(p*np.log(p)).sum()))

        states.append({"visited":int((counts>0).sum()),"count_effective":effective(counts),
                       "weight_effective":effective(mass),"counts":counts.tolist(),"mass":mass.tolist()})
    return states


def measure(model, material, lengths, device, *, inspect=False):
    model.eval()
    inputs = torch.as_tensor(material["inputs"],device=device)
    with torch.no_grad(), route_capture(model) as sampled:
        logits = model(inputs)
        values = logits.log_softmax(-1).double().cpu().numpy()
    assert np.isfinite(values).all()
    results = {}
    for width in lengths:
        i = width - 1
        p = material["oracle"][:,i]
        log_p = np.log(p)
        options = {"model":values[:,i],"oracle":log_p,"unigram":np.log(material["unigram"][:,i]),
                   "laplace":np.log(material["laplace"][:,i]),"uniform":np.full_like(p,-np.log(STATES))}
        targets = material["answers"][:,i]
        view = {}
        for name,scores in options.items():
            gap = (p*(log_p-scores)).sum(-1)
            loss = -scores[np.arange(len(targets)),targets]
            view[name] = {"kl_mean":float(gap.mean()),"nll_mean":float(loss.mean()),
                          "accuracy":float((scores.argmax(-1)==targets).mean())}
            if inspect:
                view[name]["kl_per_episode"] = gap.tolist()
        results[str(width)] = view
    return results, route_stats(sampled) if sampled else []


def make_batch(seed, step, device):
    batch = episodes(split="train",seed=seed,batch=step,rows=BATCH,states=STATES,width=WIDTH,concentration=MATRIX_PRIOR)
    return torch.as_tensor(batch.symbols,device=device), batch


def objective(model, tokens, diagnostics=False):
    predictions = model(tokens[:,:-1],return_diagnostics=diagnostics)
    if diagnostics:
        predictions, _ = predictions
    return cross_entropy(predictions.reshape(-1,STATES),tokens[:,1:].reshape(-1))


def optimization_step(model, adam, inputs, *, diagnostics=False):
    model.train()
    adam.zero_grad(set_to_none=True)
    loss = objective(model,inputs,diagnostics)
    loss.backward()
    return loss


def save(work, name, model, adam, step):
    path = work / name
    temporary = path.with_suffix(".tmp")
    gpu_rng = torch.cuda.get_rng_state().cpu() if next(model.parameters()).is_cuda else None
    torch.save({"step":step,"model":model.state_dict(),"optimizer":adam.state_dict(),
                "cpu_rng":torch.get_rng_state(),"gpu_rng":gpu_rng},temporary)
    temporary.replace(path)
    return hash_file(path)


def restore(path, model, adam, device):
    data = torch.load(path,map_location="cpu",weights_only=True)
    model.load_state_dict(data["model"])
    adam.load_state_dict(data["optimizer"])
    torch.set_rng_state(data["cpu_rng"])
    if data["gpu_rng"] is not None:
        torch.cuda.set_rng_state(data["gpu_rng"],device)


def exact_trace(model):
    moments = [(name,value) for name,value in model.named_parameters()]
    return tensor_hash(moments)


def smoke(work, device):
    start = perf_counter()
    manifest = work/"ld-markov-manifest.json"
    spec = read(manifest)
    assert spec["source_sha256"] == pins()
    seed = SEEDS[0]
    packed,_ = make_batch(seed,0,device)
    models = {arm: construct(seed,arm,device) for arm in ARMS}
    params = {arm:sum(p.numel() for p in model.parameters()) for arm,model in models.items()}
    assert abs(params["T1"]-params["K1"])/params["K1"] <= .005
    with torch.no_grad():
        raw = {arm:model(packed[:,:-1]) for arm,model in models.items()}
        assert torch.equal(raw["T0"],raw["K0"]) and torch.equal(raw["T0"],raw["K1"])
    assert exact_trace(models["K0"]) == exact_trace(models["K1"])
    for arm in ARMS:
        assert torch.isfinite(raw[arm]).all()
    records = {}
    for arm,model in models.items():
        off, on = (construct(seed,arm,device) for _ in range(2))
        opt_off,opt_on = (optimizer(t,device) for t in (off,on))
        a = optimization_step(off,opt_off,packed)
        b = optimization_step(on,opt_on,packed,diagnostics=True)
        assert torch.equal(a,b)
        for pa,pb in zip(off.parameters(),on.parameters(),strict=True):
            if pa.grad is None:
                assert pb.grad is None
            else:
                assert torch.equal(pa.grad,pb.grad)
        first = []
        for layer in off.memory_layers:
            values = layer.experts.values
            assert values.grad is not None and values.grad.count_nonzero() == 0
            assert layer.keys.grad is None or layer.keys.grad.count_nonzero() == 0
            first.append(float(layer.gate.logit.grad))
        assert all(x != 0 for x in first)
        opt_off.step()
        opt_on.step()
        assert exact_trace(off) == exact_trace(on)
        checkpoint = f"ld-smoke-{arm}.pt"
        digest = save(work,checkpoint,off,opt_off,1)
        restore(work/checkpoint,on,opt_on,device)
        second,_ = make_batch(seed,1,device)
        a = optimization_step(off,opt_off,second)
        b = optimization_step(on,opt_on,second)
        assert torch.equal(a,b)
        next_grad = [float(layer.experts.values.grad.norm()) for layer in off.memory_layers]
        assert all(x > 0. for x in next_grad)
        opt_off.step()
        opt_on.step()
        assert exact_trace(off) == exact_trace(on)
        timings = {}
        for mode in (False,True):
            samples = []
            for _ in range(4):
                synchronize(device)
                ready = perf_counter()
                optimization_step(model,optimizer(model,device),packed,diagnostics=mode)
                synchronize(device)
                samples.append(1000*(perf_counter()-ready))
            timings["with_summaries" if mode else "without_summaries"] = float(np.median(samples))
        records[arm] = {"initial_logits_sha256":tensor_hash((("logits",raw[arm]),)),
                        "exact_diagnostic_parity":True,"exact_reload_next_update":True,"checkpoint_sha256":digest,
                        "first_gate_gradients":first,"second_expert_gradient_norms":next_grad,"time_ms":timings}
    write_json(work/"ld-markov-smoke.json", {"protocol":PROTOCOL,"source_sha256":spec["source_sha256"],
               "manifest_sha256":hash_file(manifest), "gpu":torch.cuda.get_device_name(device) if device.type=="cuda" else None,
               "torch":str(torch.__version__),"numpy":np.__version__,"passed":True,"parameters":params,
               "seconds":perf_counter()-start,"arms":records})


def train(work, seed, arm, device):
    manifest = work/"ld-markov-manifest.json"
    lock = work/"ld-markov-smoke.json"
    spec, passed = read(manifest),read(lock)
    assert spec["source_sha256"] == pins() and passed["passed"] and passed["manifest_sha256"] == hash_file(manifest)
    gpu = torch.cuda.get_device_name(device) if device.type=="cuda" else None
    assert passed["gpu"] == gpu and passed["torch"] == str(torch.__version__) and passed["numpy"] == np.__version__
    model = construct(seed,arm,device)
    adam = optimizer(model,device)
    initial = exact_trace(model)
    recorder = ParameterTraceRecorder(model)
    panel = validation_panels()
    assert list(panel["matrix_sha256"]) == spec["evaluation"]["validation_matrix_sha256"]
    validation_ids = set(panel["matrix_sha256"])
    train_ids = set()
    rng_hash = sha256()
    points = []
    checkpoint_files = work/"snapshots"/f"{seed}-{arm}"
    checkpoint_files.mkdir(parents=True,exist_ok=True)
    start = perf_counter()
    model_step_seconds = 0.
    heldout_diagnostics_seconds = 0.
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(STEPS+1):
        observe = step in CHECKPOINTS
        raw_gradients, pre_step = None, None
        if step:
            packed,data = make_batch(seed,step-1,device)
            rng_hash.update(data.symbols.astype("<i8",copy=False).tobytes())
            incoming = set(data.matrix_ids())
            assert len(incoming) == BATCH and not incoming & (train_ids | validation_ids)
            train_ids.update(incoming)
            synchronize(device)
            tick = perf_counter()
            loss = optimization_step(model,adam,packed)
            synchronize(device)
            model_step_seconds += perf_counter()-tick
            if observe:
                raw_gradients = recorder.gradient_norms()
                pre_step = recorder.pre_step_snapshot()
            tick = perf_counter()
            adam.step()
            synchronize(device)
            model_step_seconds += perf_counter()-tick
        if observe:
            tick = perf_counter()
            results, usage = measure(model,panel,LENGTHS[:-1],device)
            fingerprint = save(checkpoint_files,f"{step}.pt",model,adam,step)
            trace = recorder.record(model,arm=arm,seed=seed,tokens=step*BATCH*WIDTH,step=step,phase="learning",
                                    validation_loss=results[str(WIDTH)]["model"]["nll_mean"],
                                    train_loss=float(loss) if step else None,probes=None,raw_gradients=raw_gradients,
                                    pre_step=pre_step)
            trace.update({"validation":results,"support_usage":usage,"snapshot_sha256":fingerprint,
                          "model_step_seconds":model_step_seconds})
            points.append(trace)
            heldout_diagnostics_seconds += perf_counter()-tick
    heldout={}
    for name,split,prior,width in (("primary","test",MATRIX_PRIOR,128),
                                  ("concentrated-prior","shifted-test",.1,128),
                                  ("diffuse-prior","shifted-test",2.,128)):
        material = data_panel(split,1 if prior<1. else 2,width,prior)
        ids = set(material["matrix_sha256"])
        assert len(ids)==PANELS and not ids & (validation_ids | train_ids)
        heldout[name] = {"matrix_sha256":material["matrix_sha256"],
                         "results":measure(model,material,LENGTHS,device,inspect=True)[0]}
        validation_ids.update(ids)
    write_json(work/f"ld-markov-{seed}-{arm}.json", {"protocol":PROTOCOL,"source_sha256":spec["source_sha256"],
               "manifest_sha256":hash_file(manifest),"smoke_sha256":hash_file(lock),"seed":seed,"arm":arm,
               "initial_state":initial,"train_exposure_sha256":rng_hash.hexdigest(),"steps":STEPS,"tokens":STEPS*BATCH*WIDTH,
               "total_parameters":sum(p.numel() for p in model.parameters()),
               "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
               "active_parameters_budget":model.active_parameters_per_token,
               "gpu":gpu,"torch":str(torch.__version__),"numpy":np.__version__,
               "peak_allocated_bytes":torch.cuda.max_memory_allocated(device) if gpu else None,
               "timing":{"wall_seconds":perf_counter()-start,"training_seconds":model_step_seconds,
                         "validation_and_trace_seconds":heldout_diagnostics_seconds},
               "validation":points,"test":heldout})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","smoke","train"))
    p.add_argument("work",type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a = p.parse_args()
    if a.mode == "freeze":
        freeze(a.work)
    else:
        torch.set_float32_matmul_precision("highest")
        torch.use_deterministic_algorithms(True)
        if a.device == "cpu":
            torch.set_num_threads(1)
        d = torch.device(a.device)
        if a.mode == "smoke":
            smoke(a.work,d)
        else:
            assert a.seed is not None and a.arm is not None
            train(a.work,a.seed,a.arm,d)
