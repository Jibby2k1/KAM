"""Paired learning and fixed-checkpoint interventions for generated table retrieval."""
from argparse import ArgumentParser
from dataclasses import replace
import json
import math
from pathlib import Path
from time import perf_counter
from contextlib import nullcontext

import numpy as np
import torch
from torch.nn import functional as F

from inherited_qk import FixedCausalQK, norm_preserving_silu
from kam.memory import SparseMemoryConfig, SparseSeparableMemory
from kam.memory.routers import routing_diagnostics
from kam.transformer.config import TransformerConfig
from kam.transformer.decoder import ModernDecoder
from panel import A, VOCAB, WIDTH, FAR, make, verify, fixture, digest

SEEDS=(881431,881449,881461)
ARMS=("dot","kam","live_q","live_k","live_qk","bank_qk")
AGES=(0,64,256,1024,4096)
GROUPS=32
CFG=TransformerConfig(d_model=32,n_heads=4,n_layers=2,d_ff=64,vocab_size=VOCAB,max_seq_len=FAR,
                      positional_encoding="sinusoidal")


class MatchedLive(FixedCausalQK):
    def __init__(self, layer, q, k):
        super().__init__(layer,"identity")
        self.register_buffer("use_q",torch.tensor(q),persistent=False)
        self.register_buffer("use_k",torch.tensor(k),persistent=False)

    def conditioned(self,q,k,v):
        return (torch.where(self.use_q,norm_preserving_silu(q),q),
                torch.where(self.use_k,norm_preserving_silu(k),k),v)


class MatchedBank(SparseSeparableMemory):
    def __init__(self,cfg,seed,active):
        super().__init__(cfg,seed=seed)
        self.register_buffer("use_shape",torch.tensor(active),persistent=False)

    def route(self, query, *, return_diagnostics=True):
        q=query.reshape(-1, query.shape[-1])
        keys=self.keys
        route=self.router(torch.where(self.use_shape,norm_preserving_silu(q),q),
                          torch.where(self.use_shape,norm_preserving_silu(keys),keys))
        if return_diagnostics:
            route.diagnostics.update(routing_diagnostics(route,self.config.num_supports))
        return route


def parameter_count(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def build(seed,arm):
    torch.manual_seed(seed)
    cfg=replace(CFG,d_ff=75) if arm=="dot" else CFG
    net=ModernDecoder(cfg)
    if arm!="dot":
        bank=SparseMemoryConfig(d_model=cfg.d_model,num_supports=16,top_k=4)
        net.memory_layers.extend(MatchedBank(bank,seed+i,arm=="bank_qk") for i in range(cfg.n_layers))
    for block in net.blocks:
        block.attn=MatchedLive(block.attn,arm in ("live_q","live_qk"),arm in ("live_k","live_qk"))
    return net


def atomic_json(path,data):
    tmp=path.with_suffix(".pending")
    tmp.write_text(json.dumps(data,allow_nan=False,sort_keys=True)+"\n")
    tmp.replace(path)


def amp(device):
    return torch.autocast("cuda",dtype=torch.bfloat16) if device.type=="cuda" else nullcontext()


def predict(net,x):
    return net(x)[:,-1,A:A+2].float()


@torch.inference_mode()
def basic(net,x,y,device):
    nll, correctness, pairs=[],[],[]
    net.eval()
    for xi,yi in zip(x.split(128),y.split(128),strict=True):
        with amp(device):
            p=predict(net,xi)
        correct=p.argmax(-1)==yi
        nll.append(F.cross_entropy(p,yi,reduction="none").double())
        correctness.append(correct.double())
        pairs.append(correct.reshape(-1,2).all(1).double())
    return {"nll":torch.cat(nll).mean().item(),"accuracy":torch.cat(correctness).mean().item(),
            "both":torch.cat(pairs).mean().item()}


def tensor_panel(panel,device):
    x,y,t,s,_=panel
    return (torch.from_numpy(x.reshape(-1,x.shape[-1])).to(device).long(),
            torch.from_numpy(y.reshape(-1)).to(device).long(),
            torch.from_numpy(np.repeat(t.reshape(-1),2)).to(device).long(),
            torch.from_numpy(np.repeat(s.reshape(-1),2)).to(device).long())


def same_init(seed):
    main=build(seed,"kam").state_dict()
    for arm in ARMS[2:]:
        other=build(seed,arm).state_dict()
        assert main.keys()==other.keys() and all(torch.equal(main[k],other[k]) for k in main)
    assert abs(parameter_count(build(seed,"dot"))/parameter_count(build(seed,"kam"))-1)<.01


def train(stage,device,seed,short=False):
    ages=(0,2,4) if short else AGES
    same_init(seed)
    rng=np.random.default_rng(seed+35000)
    fit=make(rng,ages[-1]*GROUPS,WIDTH,"train")
    val=make(np.random.default_rng(182273),16 if short else 256,WIDTH,"dev",True)
    verify(fit,"train")
    verify(val,"dev")
    xt,yt,_,_=tensor_panel(fit,device)
    xv,yv,_,_=tensor_panel(val,device)
    directory=stage/str(seed)
    directory.mkdir(parents=True,exist_ok=False)
    train_seal=digest(fit)
    bounds={"train_sha256":train_seal,"dev_sha256":digest(val),"steps":ages[-1],
            "targets":int(yt.numel()),"arms":{}}
    for arm in ARMS:
        net=build(seed,arm).to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01,fused=device.type=="cuda")
        rows={}
        log_time=0.
        step_loss=[]
        if device.type=="cuda":
            torch.cuda.synchronize()
        previous=perf_counter()
        for step in range(ages[-1]+1):
            if step in ages:
                if device.type=="cuda":
                    torch.cuda.synchronize()
                log_time+=perf_counter()-previous
                rows[step]=basic(net,xv,yv,device)
                path=directory/f"{arm}-{step}.pt"
                pending=path.with_suffix(".pending")
                torch.save({"weights":net.state_dict(),"seed":seed,"step":step,"arm":arm,
                            "train_sha256":train_seal},pending)
                pending.replace(path)
                if device.type=="cuda":
                    torch.cuda.synchronize()
                previous=perf_counter()
            if step==ages[-1]:
                break
            net.train()
            lo,hi=step*GROUPS*2,(step+1)*GROUPS*2
            with amp(device):
                scores=predict(net,xt[lo:hi])
                loss=F.cross_entropy(scores,yt[lo:hi])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step_loss.append(loss.detach())
        if not torch.isfinite(torch.stack(step_loss)).all():
            raise ValueError(f"Nonfinite loss in {arm}")
        bounds["arms"][arm]={"dev":rows,"trainable":parameter_count(net),"optimizer_seconds":log_time}
        print(seed,arm,rows[ages[-1]],flush=True)
    atomic_json(directory/"fit.safe.json",bounds)


def received(values):
    return torch.cat(values).double().mean().item()


@torch.inference_mode()
def evaluate(net,panel,device,bank_off=False):
    net.eval()
    x,y,target,sham=tensor_panel(panel,device)
    captures, states=[],[]
    def state_hook(_m,_inp,out):
        states.append(out[:,-1].detach().cpu())
    def capture(module, args):
        q,k,_=module.conditioned(*module.projections(args[0]))
        with torch.autocast(device.type,enabled=False):
            captures.append(torch.softmax(q.float()[:,:,-1:]@k.float().transpose(-1,-2) /
                                          math.sqrt(q.shape[-1]),dim=-1).squeeze(-2))
    metrics={k:[] for k in ("nll","accuracy","both","necessity","sufficiency")}
    mass, hit=[],[]
    if bank_off:
        metrics["bank_off_both"]=[]
        metrics["bank_off_margin_cost"]=[]
    for at in range(0,len(x),128):
        xi,yi,ti,si=(z[at:at+128] for z in (x,y,target,sham))
        idx=torch.arange(len(xi),device=device)
        captures.clear()
        handles=[block.attn.register_forward_pre_hook(capture) for block in net.blocks]
        handles.append(net.final_norm.register_forward_hook(state_hook))
        try:
            with amp(device):
                stock=predict(net,xi)
        finally:
            for h in handles:
                h.remove()
        mm=torch.stack(captures,dim=1)
        matched=mm.gather(-1,ti[:,None,None,None].expand(-1,mm.shape[1],mm.shape[2],1)).squeeze(-1)
        mass.append(matched.cpu())
        hit.append((mm.argmax(-1)==ti[:,None,None]).cpu())
        right=stock.argmax(-1)==yi
        metrics["accuracy"].append(right)
        metrics["both"].append(right.reshape(-1,2).all(1))
        metrics["nll"].append(F.cross_entropy(stock,yi,reduction="none"))
        scale=(2*yi-1)
        def margin(value):
            return (value[:,1]-value[:,0])*scale
        def invert(seq,slot):
            out=seq.clone()
            out[idx,slot]=2*A+1-out[idx,slot]
            return out
        # Both worlds for every group/query are adjacent and share one answer orientation.
        opposite=xi.reshape(-1,2,xi.shape[-1]).flip(1).reshape_as(xi)
        with amp(device):
            target_flip=predict(net,invert(xi,ti))
            sham_flip=predict(net,invert(xi,si))
            target_restore=predict(net,invert(opposite,ti))
            sham_restore=predict(net,invert(opposite,si))
            if bank_off:
                gates=[layer.gate.logit for layer in net.memory_layers]
                values=[g.clone() for g in gates]
                try:
                    for gate in gates:
                        gate.zero_()
                    off=predict(net,xi)
                finally:
                    for g,original in zip(gates,values,strict=True):
                        g.copy_(original)
                metrics["bank_off_both"].append((off.argmax(-1)==yi).reshape(-1,2).all(1))
                metrics["bank_off_margin_cost"].append(margin(stock)-margin(off))
        metrics["necessity"].append(margin(sham_flip)-margin(target_flip))
        metrics["sufficiency"].append(margin(target_restore)-margin(sham_restore))
    stat={name:received(v) for name,v in metrics.items()}
    stat["target_attention_mass"]=torch.cat(mass).double().mean(0).tolist()
    stat["target_attention_top1"]=torch.cat(hit).double().mean(0).tolist()
    h=torch.cat(states).double()
    h-=h.mean(0)
    corr=h.T@h
    stat["effective_rank"]=float(corr.trace().square()/corr.square().sum())
    return stat


def held(stage,device,seed,short=False):
    selected=(seed,) if short else SEEDS
    for other in selected:
        assert (stage/str(other)/"fit.safe.json").is_file()
    ages=(0,2,4) if short else AGES
    panels={str(w):make(np.random.default_rng(812787+i),13 if short else 512,w,"test",True)
            for i,w in enumerate((WIDTH,FAR))}
    for p in panels.values():
        verify(p,"test")
    directory=stage/str(seed)
    provenance=json.loads((directory/"fit.safe.json").read_text())
    result={"test_hashes":{w:digest(p) for w,p in panels.items()},"cells":{}}
    for arm in ARMS:
        net=build(seed,arm).to(device)
        result["cells"][arm]={}
        for age in ages:
            state=torch.load(directory/f"{arm}-{age}.pt",weights_only=True,map_location="cpu")
            assert (state["seed"],state["step"],state["arm"],state["train_sha256"])==(
                seed,age,arm,provenance["train_sha256"])
            net.load_state_dict(state["weights"])
            result["cells"][arm][age]={w:evaluate(net,p,device,age==ages[-1] and arm!="dot")
                                        for w,p in panels.items()}
    atomic_json(directory/"held.safe.json",result)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("role",choices=("fixture","fixture_cuda","fit","held"))
    p.add_argument("stage",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if a.role=="fixture":
        fixture()
        train(a.stage,torch.device("cpu"),a.seed,True)
        held(a.stage,torch.device("cpu"),a.seed,True)
    elif a.role=="fixture_cuda":
        fixture()
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            train(a.stage,torch.device("cuda"),a.seed,True)
            held(a.stage,torch.device("cuda"),a.seed,True)
    elif a.role=="fit":
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            train(a.stage,torch.device("cuda"),a.seed)
    else:
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            held(a.stage,torch.device("cuda"),a.seed)
