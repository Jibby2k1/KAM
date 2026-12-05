"""Train a raw-token lookup decoder with matched label and pointer treatments."""
from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
import json
from math import log
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import raw_base
from label_balance import all_panels
from larger import panel as larger_panel
from panel import A, FAR, WIDTH, digest, make, verify
from regime import alter, audit, layout_sha, plan
from run import ARCHIVED_TRAIN, ARCHIVED_DEV

SEEDS=(881431,881449,881461)
REGIMES=("historical","anchor","iid_full")
ARCH=("dot","kam","live_qk")
OBJECTIVES=("answer","pointer")
AGES=(0,64,256,1024,4096)
GROUPS=32


class PointerAttention(raw_base.MatchedLive):
    def __init__(self, original, shaped):
        super().__init__(original,shaped,shaped)
        self.read=None
        self.forced=None

    def forward(self,query,key,value,*,attn_mask,need_weights=False):
        assert key is query and value is query and not need_weights and attn_mask is not None
        b,t,d=query.shape
        q,k,v=self.conditioned(*self.projections(query))
        with torch.autocast(query.device.type,enabled=False):
            scores=q[:,:,-1:].float() @ k.float().transpose(-1,-2) / q.shape[-1]**.5
            head=scores.squeeze(-2).log_softmax(-1)
            self.read=(torch.logsumexp(head,dim=1)-log(head.shape[1]),head)
        out=F.scaled_dot_product_attention(q,k,v,dropout_p=0.,is_causal=True)
        if self.forced is not None:
            at=torch.arange(b,device=query.device)
            replacement=v.transpose(1,2)[at,self.forced].unsqueeze(2)
            out=torch.cat((out[:,:,:-1],replacement),dim=2)
        return self.original.out_proj(out.transpose(1,2).reshape(b,t,d)),None


def build(seed,arm):
    raw_base.CFG=replace(raw_base.CFG,max_seq_len=128)
    net=raw_base.build(seed,arm)
    for block in net.blocks:
        block.attn=PointerAttention(block.attn.original,arm=="live_qk")
    return net


def distributions(net):
    attention=net.blocks[-1].attn
    result=attention.read
    attention.read=None
    net.blocks[0].attn.read=None
    return result


def model_call(net,x,device):
    with raw_base.amp(device):
        p=net(x)[:,-1,A:A+2].float()
    address,heads=distributions(net)
    return p,address,heads


def init_sha(net):
    h=sha256()
    for name,v in net.state_dict().items():
        h.update(name.encode()+b"\0")
        h.update(v.detach().numpy().tobytes())
    return h.hexdigest()


def tensors(view,device):
    x,y,g,s,slots=view
    x=torch.from_numpy(x.reshape(-1,x.shape[-1])).long()
    y=torch.from_numpy(y.reshape(-1)).long()
    g=torch.from_numpy(g.reshape(-1)).repeat_interleave(2)
    s=torch.from_numpy(s.reshape(-1)).repeat_interleave(2)
    slots=torch.from_numpy(slots.reshape(-1,slots.shape[-1])).repeat_interleave(2,dim=0)
    at=torch.arange(len(y))
    assert torch.equal(x[at,g]-A,y)
    assert (((x[at,s]==A)|(x[at,s]==A+1))).all()
    assert (g!=s).all()
    assert (slots==g[:,None]).sum(1).eq(1).all()
    assert (slots==s[:,None]).sum(1).eq(1).all()
    return tuple(a.to(device) for a in (x,y,g,s,slots))


@torch.inference_mode()
def metric(net,data,device,causal=False,size=256):
    net.eval()
    logs={key:[] for key in ("accuracy","both","both_wrong","answer_loss","pointer_top1","slot_top1",
          "gold_mass","sham_mass","pointer_nll","literal_answer")}
    heads=[]
    if causal:
        logs.update({k:[] for k in ("edit_margin","edit_pointer_mass","forced_gold_acc","forced_sham_acc",
                                     "forced_gold_both","forced_sham_both","forced_margin")})
    for x,y,g,s,slots in zip(*(v.split(size) for v in data),strict=True):
        p,addr,by_head=model_call(net,x,device)
        at=torch.arange(len(y),device=device)
        right=(p.argmax(-1)==y)
        pair=right.reshape(-1,2)
        logs["accuracy"].append(right)
        logs["both"].append(pair.all(-1))
        logs["both_wrong"].append((~pair).all(-1))
        logs["answer_loss"].append(F.cross_entropy(p,y,reduction="none"))
        chosen=addr.argmax(-1)
        logs["pointer_top1"].append(chosen==g)
        logs["slot_top1"].append(slots[at,addr[at[:,None],slots].argmax(-1)]==g)
        logs["gold_mass"].append(addr[at,g].exp())
        logs["sham_mass"].append(addr[at,s].exp())
        logs["pointer_nll"].append(-addr[at,g])
        logs["literal_answer"].append(x[at,chosen]-A==y)
        hh=by_head.gather(-1,g[:,None,None].expand(-1,by_head.shape[1],1)).squeeze(-1)
        heads.append(hh.exp().cpu())
        if not causal:
            continue
        def margin(logits):
            return (logits[:,1]-logits[:,0])*(2*y-1)
        real=x.clone()
        wrong=x.clone()
        real[at,g]=2*A+1-real[at,g]
        wrong[at,s]=2*A+1-wrong[at,s]
        real_out,real_p,_=model_call(net,real,device)
        sham_out,sham_p,_=model_call(net,wrong,device)
        logs["edit_margin"].append(margin(sham_out)-margin(real_out))
        logs["edit_pointer_mass"].append(sham_p[at,g].exp()-real_p[at,g].exp())
        last=net.blocks[-1].attn
        try:
            last.forced=g
            gold_out,_,_=model_call(net,x,device)
            last.forced=s
            off_out,_,_=model_call(net,x,device)
        finally:
            last.forced=None
        ga,sa=(out.argmax(-1)==y for out in (gold_out,off_out))
        logs["forced_gold_acc"].append(ga)
        logs["forced_sham_acc"].append(sa)
        logs["forced_gold_both"].append(ga.reshape(-1,2).all(-1))
        logs["forced_sham_both"].append(sa.reshape(-1,2).all(-1))
        logs["forced_margin"].append(margin(gold_out)-margin(off_out))
    return {**{name:torch.cat(rows).double().mean().item() for name,rows in logs.items()},
            "head_gold_mass":torch.cat(heads).double().mean(0).tolist()}


def timer(device):
    if device.type=="cuda":
        torch.cuda.synchronize()
    return perf_counter()


def fit(root,seed,regime,device,short=False):
    ages=(0,2,4) if short else AGES
    original=make(np.random.default_rng(seed+35000),ages[-1]*GROUPS,WIDTH,"train")
    dev=make(np.random.default_rng(182273),16 if short else 256,WIDTH,"dev",True)
    verify(original,"train")
    verify(dev,"dev")
    if not short:
        assert digest(original)==ARCHIVED_TRAIN[seed] and digest(dev)==ARCHIVED_DEV
    assignment=plan(len(original[0]),seed)
    tape=alter(original,regime,assignment)
    support=audit(original,tape,regime,assignment)
    sha,layout=digest(tape),layout_sha(tape)
    data=tensors(tape,device)
    dev_data=tensors(dev,device)
    parent=root/str(seed)/regime
    parent.mkdir(parents=True,exist_ok=False)
    summaries={}
    for arm in ARCH:
        starts={}
        for mode in OBJECTIVES:
            net=build(seed,arm)
            seal=init_sha(net)
            net=net.to(device)
            opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01,fused=device.type=="cuda")
            t0=timer(device)
            elapsed=0.
            snapshot={}
            losses=[]
            for step in range(ages[-1]+1):
                if step in ages:
                    elapsed+=timer(device)-t0
                    snapshot[step]=metric(net,dev_data,device)
                    out=parent/f"{arm}-{mode}-{step}.pt"
                    tmp=out.with_suffix(".pending")
                    torch.save({"weights":net.state_dict(),"seed":seed,"step":step,"arm":arm,"mode":mode,
                                "regime":regime,"train_sha256":sha},tmp)
                    tmp.replace(out)
                    t0=timer(device)
                if step==ages[-1]:
                    break
                net.train()
                sl=slice(step*GROUPS*2,(step+1)*GROUPS*2)
                x,y,g,_,_=(v[sl] for v in data)
                logits,pointer,_=model_call(net,x,device)
                loss=F.cross_entropy(logits,y)+(.5 if mode=="pointer" else 0.)*F.nll_loss(pointer,g)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(loss.detach())
            assert torch.isfinite(torch.stack(losses)).all()
            starts[mode]={"init_sha256":seal,"parameters":raw_base.parameter_count(net),
                          "optimizer_seconds":elapsed,"dev":snapshot}
            print(seed,regime,arm,mode,snapshot[ages[-1]],flush=True)
        assert starts["answer"]["init_sha256"]==starts["pointer"]["init_sha256"]
        summaries[arm]=starts
    assert summaries["kam"]["answer"]["init_sha256"]==summaries["live_qk"]["answer"]["init_sha256"]
    raw_base.atomic_json(parent/"fit.safe.json",{"layout_sha256":layout,"train_sha256":sha,
                         "original_sha256":digest(original),"dev_sha256":digest(dev),
                         "targets":len(data[0]),"steps":ages[-1],"audit":support,"arms":summaries})


def held(root,seed,regime,device,short=False):
    ages=(0,2,4) if short else AGES
    ready=[(seed,regime)] if short else [(s,r) for s in SEEDS for r in REGIMES]
    for s,r in ready:
        assert(root/str(s)/r/"fit.safe.json").is_file()
    n=13 if short else 512
    cases={str(w):make(np.random.default_rng(812787+i),n,w,"test",True)
           for i,w in enumerate((WIDTH,FAR))}
    for case in cases.values():
        verify(case,"test")
    cases["9x128"]=larger_panel(n)
    cases["unbalanced"]=all_panels(13 if short else 128)["unbalanced"]
    data={k:tensors(v,device) for k,v in cases.items()}
    home=root/str(seed)/regime
    expected=json.loads((home/"fit.safe.json").read_text())
    result={"panels":{name:digest(v) for name,v in cases.items()},
            "pairs":{k:int(v[1].size//2) for k,v in cases.items()},"arms":{}}
    for arm in ARCH:
        outcome={}
        for mode in OBJECTIVES:
            net=build(seed,arm).to(device)
            trace={}
            for age in ages:
                ck=torch.load(home/f"{arm}-{mode}-{age}.pt",weights_only=True,map_location="cpu")
                assert (ck["seed"],ck["step"],ck["arm"],ck["mode"],ck["regime"],ck["train_sha256"])==(
                    seed,age,arm,mode,regime,expected["train_sha256"])
                net.load_state_dict(ck["weights"])
                trace[age]={k:metric(net,x,device,causal=(age in (256,ages[-1]) and k in ("64","unbalanced")))
                            for k,x in data.items()}
            outcome[mode]=trace
        result["arms"][arm]=outcome
    raw_base.atomic_json(home/"held.safe.json",result)


def fixture():
    torch.manual_seed(822)
    x=torch.randint(96,(2,64))
    for arm in ARCH:
        previous=raw_base.build(881431,arm).eval()
        candidate=build(881431,arm).eval()
        with torch.no_grad():
            assert init_sha(previous)==init_sha(candidate)
            torch.testing.assert_close(previous(x),candidate(x),atol=0,rtol=0)
            lp,_=distributions(candidate)
            torch.testing.assert_close(lp.exp().sum(-1),torch.ones(len(x)))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("role",choices=("fixture","fixture_cuda","fit","held"))
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("regime",choices=REGIMES)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if a.role=="fixture":
        fixture()
        fit(a.root,a.seed,a.regime,torch.device("cpu"),True)
        held(a.root,a.seed,a.regime,torch.device("cpu"),True)
    else:
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            if a.role=="fixture_cuda":
                fit(a.root,a.seed,a.regime,torch.device("cuda"),True)
                held(a.root,a.seed,a.regime,torch.device("cuda"),True)
            elif a.role=="fit":
                fit(a.root,a.seed,a.regime,torch.device("cuda"))
            else:
                held(a.root,a.seed,a.regime,torch.device("cuda"))
