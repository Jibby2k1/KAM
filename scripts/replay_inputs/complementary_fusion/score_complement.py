"""Seal validation fits and test bounded geometric fusion on untouched panels."""
import argparse
from pathlib import Path

import numpy as np
import torch

from capture_complement import ARMS
from fit_complement import Fusion,blend,dose,features,load
from prepare import sha_file
from readout import BOUND,SEEDS,read,write
from state_score import intervals


ROLES=("train","validation","web","temporal")


def signature(root):
    config=sha_file(root/"PROTOCOL.md")
    cap=sha_file(root/"capture_complement.py")
    copies={}
    model={}
    captured={}
    for role in ROLES:
        path=root/"features"/f"{role}.json"
        r=read(path)
        assert r["code"]==cap
        copies[role]=r["copy"]
        model[role]=r["checkpoint"]
        captured[role]=sha_file(path)
    assert len(set(copies.values()))==len(set(model.values()))==1
    fits={}
    for seed in SEEDS:
        path=root/"fits"/f"{seed}.json"
        f=read(path)
        assert f["seed"]==seed and f["protocol"]==config
        assert f["train"]==captured["train"] and f["validation"]==captured["validation"]
        fits[str(seed)]=sha_file(path)
    return dict(protocol=config,capture=cap,code=sha_file(Path(__file__)),features=captured,
                copy=copies["train"],checkpoint=model["train"],fits=fits)


def as_model(row,device):
    state={k:torch.as_tensor(v,device=device) for k,v in row.items()}
    f=Fusion(state["center"],state["scale"]).to(device)
    f.load_state_dict(state)
    return f.eval()


def swap(vote,value,gold,base,copy,g):
    vote,base,copy,g=(x.double() for x in (vote,base,copy,g))
    wrong=~gold
    at=wrong.to(torch.int64).argmax(-1)
    recipient=value.gather(-1,at[:,None])
    controls=wrong&(value!=recipient)
    mass=(vote*gold).sum(-1)
    shammass=(vote*controls).sum(-1)
    transport=torch.minimum(mass,shammass)
    offer=dose(base,vote,gold)
    q=blend(copy,offer,g)

    target=torch.zeros_like(vote).scatter_(-1,at[:,None],transport[:,None])
    def move(mask,amount,restore=False):
        remove=vote*mask*(transport/amount.clamp_min(1e-20))[:,None]
        w=vote-remove+(remove if restore else target)
        torch.testing.assert_close(w.sum(-1),vote.sum(-1),rtol=0,atol=1e-14)
        return blend(copy,dose(base,w,gold),g)
    cut=move(gold,mass)
    sham=move(controls,shammass)
    restored=move(gold,mass,True)
    torch.testing.assert_close(q,restored,rtol=0,atol=0)
    torch.testing.assert_close(q,sham,rtol=0,atol=1e-12)
    return transport,sham.log()-cut.log()


@torch.inference_mode()
def panel(d,registry):
    _,idx=np.unique(d["group"],return_inverse=True)
    group=int(idx.max()+1)
    rng=np.random.default_rng(620763)
    bootstrap=rng.multinomial(group,np.full(group,1/group),size=10000).astype(np.float64)
    seed_draws=rng.multinomial(3,np.full(3,1/3),size=len(bootstrap))
    base={}
    mass={}
    geom={}
    treatment=[]
    affected=[]
    ratio=[]
    nll=lambda x:-x.double().log().cpu().numpy()
    for s in SEEDS:
        before={}
        moving={}
        before["local"]=-d["local"].cpu().numpy().astype(np.float64)
        before["full"]=-d["full"].cpu().numpy().astype(np.float64)
        before["adaptive"]=-d[f"copy_{s}"].cpu().numpy().astype(np.float64)
        for arm in ARMS:
            x,g,p,copy,gold=features(d,arm,s)
            row=registry[s]["arms"][arm]
            fixed_vote=(10*x[...,0]).softmax(-1)
            fixed_expert=dose(p,fixed_vote,gold)
            before[arm+"/static"]=nll(blend(copy,fixed_expert,row["constant"]["blend"]))
            if row["selected"]["fit"] is None:
                q,vote,gate=copy,fixed_vote,torch.zeros_like(copy)
            else:
                model=as_model(row["selected"]["fit"],p.device)
                q,vote,gate=model(x,g,p,copy,gold)
            geo=dose(p,vote,gold)
            before[arm+"/learned"]=nll(q)
            assert torch.all(q+1e-12>=(1-BOUND)*p)
            moving[arm]=gate.cpu().numpy()
            if arm=="dot":
                before["oracle_expert"]=nll(torch.maximum(copy,geo))
                before["oracle_support"]=nll(torch.maximum(copy,(1-BOUND)*p+BOUND*gold.any(-1)))
                weight,delta=swap(vote,d["dot_token"],gold,p,copy,gate)
                treatment.append(delta.cpu().numpy())
                affected.append(weight.cpu().numpy())
                ratio.append((geo.double()/copy.double()-1).cpu().numpy())

            if s==SEEDS[0]:
                values=d[arm+"_token"]
                dup=values[:,None]==values[:,:,None]
                old=torch.ones(values.shape[-1],values.shape[-1],device=values.device,dtype=torch.bool).tril(-1)
                first=~(dup&old).any(-1)
                independent=(x[...,4]==0)&first
                geom[arm]=dict(hit=float(gold.any(-1).float().mean()),far=float(gold[:,16:].any(-1).float().mean()),
                               novel_hit=float((gold.any(-1)&~d["lex_hit"]).float().mean()),
                               distinct=float(first.sum(-1).float().mean()),novel_values=float(independent.sum(-1).float().mean()))
        for k,a in before.items():
            base.setdefault(k,[]).append(a)
        for k,a in moving.items():
            mass.setdefault(k,[]).append(a)
    vals={k:np.asarray(v) for k,v in base.items()}
    lex=d["lex_hit"].cpu().numpy()
    gh=d["dot_gold"].any(-1).cpu().numpy()
    eligible=np.min(affected,axis=0)>0
    mask=dict(all=np.ones_like(lex),novel=gh&~lex,lex_only=lex&~gh,both=lex&gh,
              neither=~(lex|gh),transport=eligible)
    controls=("adaptive","dot/static","wider_lexical/learned","silu/learned","product/learned","recency/learned")
    primary=vals["dot/learned"]
    stats={}
    for k in controls:
        stats[k]={n:intervals(idx,bootstrap,seed_draws,vals[k]-primary,m)
                  for n,m in mask.items() if n!="transport"}
    stats["value_transport"]={n:intervals(idx,bootstrap,seed_draws,np.asarray(treatment),m)
                for n,m in (("eligible",eligible),("novel_eligible",eligible&mask["novel"]))}
    return dict(groups=group,targets=len(lex),lex_hit=float(lex.mean()),geometry=geom,
                loss={k:{n:float(v[:,m].mean()) for n,m in mask.items()} for k,v in vals.items()},
                mass={k:{n:float(np.asarray(v)[:,m].mean()) for n,m in mask.items()} for k,v in mass.items()},
                ratio=intervals(idx,bootstrap,seed_draws,np.asarray(ratio),mask["all"]),comparisons=stats)


def gate(p):
    def ok(c,n,margin):
        v=p["comparisons"][c][n]
        return v["mean"]>=margin and v["ci"][0]>0 and sum(x>0 for x in v["per_seed"])>=2
    return dict(adaptive=ok("adaptive","all",.002),constant=ok("dot/static","all",0.),
                wider=ok("wider_lexical/learned","all",0.),novel=ok("adaptive","novel",.002),
                causal=ok("value_transport","eligible",0.))


def run(root):
    device="cuda" if torch.cuda.is_available() else "cpu"
    models={s:read(root/"fits"/f"{s}.json") for s in SEEDS}
    result={}
    decisions={}
    for role in ROLES[2:]:
        result[role]=panel(load(root,role,device),models)
        decisions[role]=gate(result[role])
    write(root/"result.json",dict(panels=result,decisions=decisions,
          advance=all(all(v.values()) for v in decisions.values()),seal=sha_file(root/"SEALED.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("mode",choices=("seal","amend","score"))
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    checked=signature(a.root)
    path=a.root/"SEALED.json"
    if a.mode=="seal":
        assert not path.exists()
        write(path,checked)
    elif a.mode=="amend":
        initial=a.root/"SEALED.initial.json"
        prior=read(path)
        assert not initial.exists() and not (a.root/"result.json").exists()
        assert all(k=="code" or prior[k]==v for k,v in checked.items())
        initial.write_bytes(path.read_bytes())
        write(path,checked)
    else:
        assert read(path)==checked
        run(a.root)
