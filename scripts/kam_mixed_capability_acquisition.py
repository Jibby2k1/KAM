#!/usr/bin/env python3
"""Train matched shallow decoders on a balanced, prefix-verifiable capability mixture."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from kam.data.markov_induction import posterior_predictive
from kam.memory import SparseMemoryConfig, SparseSeparableMemory
from kam.transformer.config import TransformerConfig
from kam.transformer.decoder import ModernDecoder
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld01-mixed-capability-acquisition-v1"
TASKS = ("transition", "delayed-copy", "association", "composition")
ARMS = ("T0","T1","K0","K1")
SEEDS = (658621,658639,658663)
VOCAB, OPTIONS, ALPHA = 70,8,.5
WIDTH, LONG_WIDTH, STEP_BATCH, STEPS = 48,80,64,4096
PANEL = 512
D, FF, BANK, LAYERS = 48,128,32,2
AGES = (0,1,4,16,32,64,128,256,512,1024,1536,2048,3072,4096)
CENSORED_THRESHOLDS = (.40,.60,.80)
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ("scripts/kam_mixed_capability_acquisition.py","kam/data/markov_induction.py",
          "kam/transformer/decoder.py","kam/transformer/config.py","kam/transformer/layers.py",
          "kam/memory/sparse_kam.py","kam/memory/routers.py","kam/memory/gates.py","kam/memory/experts.py")


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def bundle_hash(rows, targets):
    h = sha256()
    h.update(rows.tobytes())
    h.update(targets.tobytes())
    return h.hexdigest()


def markov(n,width,rng):
    rates = rng.dirichlet(np.full(OPTIONS,ALPHA),size=(n,OPTIONS)).cumsum(-1)
    rates[:,:,-1] = 1.
    seq = np.empty((n,width),dtype=np.uint8)
    seq[:,0] = rng.integers(OPTIONS,size=n)
    choices = rng.random((n,width-1))
    ids = np.arange(n)
    for k in range(1,width):
        seq[:,k] = (choices[:,k-1,None]>rates[ids,seq[:,k-1]]).sum(-1)
    return seq[:,:-1],seq[:,-1]


def sample(task, n, width, rng):
    tokens = rng.integers(56,64,(n,width),dtype=np.uint8)
    tokens[:,0] = 64+task
    rows = np.arange(n)
    if task==0:
        prefix,target = markov(n,width,rng)
        tokens[:,1:] = prefix
    elif task==1:
        tokens[:,1:-1] = rng.integers(OPTIONS,size=(n,width-2))
        delays = rng.integers(4,20,size=n)
        tokens[:,-1] = 40 + delays - 4
        target = tokens[rows,width-1-delays]
    elif task==2:
        keys = rng.random((n,16)).argsort(axis=1)[:,:12]+24
        values = rng.integers(OPTIONS,size=keys.shape)
        query = rng.integers(keys.shape[1],size=n)
        start = rng.integers(1,width-2*keys.shape[1]-1,size=n)
        entries = start[:,None]+2*np.arange(keys.shape[1])
        tokens[rows[:,None],entries] = keys
        tokens[rows[:,None],entries+1] = values
        tokens[:,-1] = keys[rows,query]
        target = values[rows,query]
    else:
        first,second = (rng.random((n,OPTIONS)).argsort(axis=1) for _ in range(2))
        first_order,second_order = (rng.random((n,OPTIONS)).argsort(axis=1) for _ in range(2))
        start = rng.integers(1,width-4*OPTIONS-2,size=n)
        A = start[:,None]+2*np.arange(OPTIONS)
        B = A+2*OPTIONS+1
        tokens[rows[:,None],A] = 8+first_order
        tokens[rows[:,None],A+1] = 16+first[rows[:,None],first_order]
        tokens[rows,A[:,-1]+2] = 68
        tokens[rows[:,None],B] = 16+second_order
        tokens[rows[:,None],B+1] = second[rows[:,None],second_order]
        query = rng.integers(OPTIONS,size=n)
        tokens[:,-1] = 8+query
        target = second[rows,first[rows,query]]
    target = np.asarray(target,dtype=np.uint8)
    assert len(target)==n and tokens.shape==(n,width) and np.all(target<OPTIONS)
    return tokens,target


def extract(tokens, task):
    if task==1:
        return int(tokens[len(tokens)-1-(int(tokens[-1])-40+4)])
    sequence = list(map(int,tokens[1:-1]))
    if task==2:
        return sequence[sequence.index(int(tokens[-1]))+1]
    head = int(tokens[-1])
    middle = sequence[sequence.index(head)+1]
    start = sequence.index(68)+1
    return sequence[sequence.index(middle,start)+1]


def generate(seed, split, n, width):
    return [sample(task,n,width,np.random.default_rng(np.random.SeedSequence([628011,seed,split,width,task])))
            for task in range(len(TASKS))]


def check_examples():
    original = generate(658603,101,64,WIDTH)
    batch = torch.tensor(original[1][0][:2],dtype=torch.long)
    with torch.inference_mode():
        base = model(SEEDS[0],"T0","cpu")(batch)
        assert all(torch.equal(base,model(SEEDS[0],arm,"cpu")(batch)) for arm in ("K0","K1"))
    for j,(tokens,y) in enumerate(original[1:],1):
        assert [extract(t,j) for t in tokens] == y.tolist()
        old = tokens.copy()
        if j==1:
            for i,row in enumerate(tokens):
                row[len(row)-1-(int(row[-1])-40+4)] = (int(y[i])+1)%OPTIONS
        elif j==2:
            for i,row in enumerate(tokens):
                pos = np.flatnonzero(row[:-1]==row[-1])[0]
                row[pos+1] = (int(y[i])+1)%OPTIONS
        else:
            for i,row in enumerate(tokens):
                first = np.flatnonzero(row[:-1]==row[-1])[0]
                divider = np.flatnonzero(row==68)[0]
                second = divider+1+np.flatnonzero(row[divider+1:-1]==row[first+1])[0]
                row[second+1] = (int(y[i])+1)%OPTIONS
        assert np.all((tokens!=old).sum(1)==1)
        assert [extract(t,j) for t in tokens] == ((y+1)%OPTIONS).tolist()


def freeze(work):
    check_examples()
    plans = {}
    for stage,split in (("validation",211),("test",313)):
        plans[stage] = {}
        for width in (WIDTH,LONG_WIDTH):
            items = generate(658607,split,PANEL,width)
            plans[stage][str(width)] = {task:bundle_hash(*chunk) for task,chunk in zip(TASKS,items,strict=True)}
    assert len({key for panels in plans.values() for sample in panels.values() for key in sample.values()})==16
    work.mkdir(parents=True,exist_ok=True)
    write_json(work/"manifest.json", {"protocol":PROTOCOL,"sources":{name:file_hash(ROOT/name) for name in SOURCE},
                                     "skills":TASKS,"width":WIDTH,"long_width":LONG_WIDTH,"seeds":SEEDS,"arms":ARMS,
                                     "steps":STEPS,"supervised_examples_per_step":STEP_BATCH,
                                     "position":"sinusoidal","checkpoints":AGES,"panel_size_per_skill":PANEL,
                                     "heldout_hashes":plans,
                                     "primary":"K1 versus T1, exact associative recall on previously unseen length-80 inputs",
                                     "minimum_positive_advantage_points":3,
                                     "declared_thresholds":CENSORED_THRESHOLDS,
                                     "one_token_counterfactuals_correct":True})


def model(seed,arm,device):
    config = TransformerConfig(d_model=D,n_heads=4,n_layers=LAYERS,d_ff=FF,
                               vocab_size=VOCAB,max_seq_len=LONG_WIDTH,positional_encoding="sinusoidal")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        exact = ModernDecoder(config)
        if arm in ("K0","K1"):
            geometry = "fixed_random" if arm=="K0" else "learned_full"
            sparse = SparseMemoryConfig(d_model=D,num_supports=BANK,top_k=4,geometry_mode=geometry)
            exact.memory_layers.extend(SparseSeparableMemory(sparse,seed=seed+i) for i in range(LAYERS))
        elif arm=="T1":
            added = 2*BANK*D+D+1
            increase = round(added/(3*D+2))
            torch.manual_seed(seed)
            widened = ModernDecoder(replace(config,d_ff=FF+increase))
            common = {k:v for k,v in exact.state_dict().items() if v.shape==widened.state_dict()[k].shape}
            widened.load_state_dict(common,strict=False)
            exact = widened
    return exact.to(device)


def panel(stage, lock, device):
    return {w:build_panel(stage, w, lock,device) for w in (WIDTH,LONG_WIDTH)}


def build_panel(stage, w, lock, device):
    fixed = generate(658607,211 if stage=="validation" else 313,PANEL,w)
    assert {t:bundle_hash(*p) for t,p in zip(TASKS,fixed,strict=True)}==lock["heldout_hashes"][stage][str(w)]
    references = posterior_predictive(fixed[0][0][:,1:].astype(np.int64),np.full((OPTIONS,OPTIONS),ALPHA))[:,-1]
    return [(torch.as_tensor(x,device=device,dtype=torch.long),y) for x,y in fixed],references


@torch.inference_mode()
def measure(net, archive, per_episode):
    result = {}
    for width,(examples,reference) in archive.items():
        scores = []
        for j,(x,y) in enumerate(examples):
            p = torch.cat([net(batch)[:,-1,:OPTIONS].log_softmax(-1) for batch in x.split(64)],dim=0)
            nll = -p.cpu().numpy()[np.arange(len(y)),y]
            right = p.argmax(-1).cpu().numpy()==y
            data = {"accuracy":float(right.mean()),"nll":float(nll.mean())}
            if j==0:
                matrix = p.double().cpu().numpy()
                kl = (reference*(np.log(reference)-matrix)).sum(1)
                gain = (reference*(np.log(OPTIONS)+matrix)).sum(1)
                data |= {"oracle_kl":float(kl.mean()),"oracle_gain_from_uniform":float(gain.mean())}
            if per_episode:
                data |= {"right":right.tolist(),"loss":nll.tolist()}
                if j==0:
                    data["oracle_kl_by_episode"] = kl.tolist()
            scores.append(data)
        result[str(width)] = dict(zip(TASKS,scores,strict=True))
    return result


def fit(work,arm,seed,smoke=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    manifest = work/"manifest.json"
    lock = read(manifest)
    assert lock["protocol"]==PROTOCOL and all(file_hash(ROOT/p)==h for p,h in lock["sources"].items())
    device = torch.device("cpu" if smoke else "cuda")
    if smoke:
        n_steps = 4
    else:
        torch.cuda.reset_peak_memory_stats()
        n_steps = STEPS
    net = model(seed,arm,device)
    param_count = sum(t.numel() for t in net.parameters())
    other_name = "T1" if arm=="K1" else "K1"
    other_count = sum(t.numel() for t in model(seed,other_name,"cpu").parameters())
    if arm in ("K1","T1"):
        assert abs(param_count-other_count)/max(param_count,other_count)<.005
    optim = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),
                             lr=.001,weight_decay=.01,fused=device.type=="cuda")
    valid = panel("validation",lock,device)
    raw = generate(seed,701,n_steps*STEP_BATCH//len(TASKS),WIDTH)
    pinned = {t:bundle_hash(*p) for t,p in zip(TASKS,raw,strict=True)}
    train_x,train_y = (torch.as_tensor(np.stack([
        data[i].reshape(n_steps,STEP_BATCH//len(TASKS),*(data[i].shape[1:])) for data in raw],axis=1).reshape(
            n_steps,STEP_BATCH,*(raw[0][i].shape[1:])),device=device,dtype=torch.long) for i in (0,1))
    out = work/(f"smoke-{arm}-{seed}" if smoke else f"{arm}-{seed}")
    out.mkdir(parents=True,exist_ok=True)
    elapsed, diagnostics = 0.,0.
    last = perf_counter()
    traces, gradients = {},{}
    for step in range(n_steps+1):
        if step in AGES or step==n_steps:
            if device.type=="cuda":
                torch.cuda.synchronize()
            elapsed += perf_counter()-last
            start = perf_counter()
            with torch.no_grad():
                gates = [float(layer.gate.logit) for layer in net.memory_layers]
            traces[str(step)] = {"validation":measure(net,valid,False),"train_seconds":elapsed,"gates":gates}
            if not smoke:
                snapshot = out/f"{step}.pt"
                staging = snapshot.with_suffix(".pending")
                torch.save({"model":net.state_dict(),"optimizer":optim.state_dict(),"step":step,
                            "train_hashes":pinned,"manifest_sha256":file_hash(manifest)},staging)
                staging.replace(snapshot)
                traces[str(step)]["checkpoint_sha256"] = file_hash(snapshot)
            diagnostics += perf_counter()-start
            last = perf_counter()
        if step < n_steps:
            optim.zero_grad(set_to_none=True)
            score = net(train_x[step])[:,-1,:OPTIONS]
            loss = cross_entropy(score,train_y[step])
            loss.backward()
            if step+1 in AGES and net.memory_layers:
                if device.type=="cuda":
                    torch.cuda.synchronize()
                diag = perf_counter()
                gradients[str(step+1)] = [{name:(None if p.grad is None else float(p.grad.norm()))
                                           for name,p in layer.named_parameters()} for layer in net.memory_layers]
                duration = perf_counter()-diag
                last += duration
                diagnostics += duration
            optim.step()
    test = measure(net,panel("test",lock,device),True)
    write_json(out/"outcome.json",{"protocol":PROTOCOL,"seed":seed,"arm":arm,"trace":traces,"gradients":gradients,
                                   "manifest_sha256":file_hash(manifest),"train_sample_sha256":pinned,
                                   "test":test,"measure_seconds":diagnostics,"params":param_count,
                                   "steps":n_steps,"fit_targets":n_steps*STEP_BATCH,
                                   "peak_gpu_bytes":torch.cuda.max_memory_allocated() if not smoke else 0,
                                   "gpu":torch.cuda.get_device_name() if not smoke else None})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","fit","smoke"))
    p.add_argument("work",type=Path)
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--seed",type=int,choices=SEEDS)
    a = p.parse_args()
    if a.phase=="freeze":
        freeze(a.work)
    else:
        fit(a.work,a.arm,a.seed,smoke=a.phase=="smoke")
