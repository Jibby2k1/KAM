"""Check paired synthetic traces, then estimate preregistered optimizer contrasts."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
SEEDS=list(range(4941,4957))
GEOM=("mixed","aligned","equal")
PRE=("raw","diagonal","full")
METHODS=("adam","gradient","fisher")
FIELDS=("loss","drop","batch","held","norm","first","second","bound")
REPS,RNG=24000,493202

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(folder):
    manifest=folder/"INPUT.sha256"
    for line in manifest.read_text().splitlines():
        digest,name=line.split()
        assert len(digest)==64
        if name in ("whiten.py","fixture.py","FROZEN.sha256","PROTOCOL.md"):
            assert sha(HERE/name)==digest
    data=[]
    audits=dict(budget=0.,identity=0.,cubic=0.,whitening=0.,replay=0.)
    def update(name,x,tol):
        v=float(np.max(np.abs(x)))
        assert v<=tol,(name,v)
        audits[name]=max(audits[name],v)
    sample=base=None
    for cell in range(9):
        path=folder/f"CELL_{cell}.json"
        receipt=folder/f"RESULT_{cell}.sha256"
        if receipt.exists():
            assert receipt.read_text().split()==[sha(path),path.name]
        d=json.loads(path.read_bytes())
        assert d["inputs"]==sha(manifest) and d["cell"]==cell
        assert d["geometry"]==GEOM[cell//3] and d["transform"]==PRE[cell%3]
        assert d["seeds"]==SEEDS and d["arms"]==list(METHODS) and d["fields"]==list(FIELDS)
        rows=d["rows"]
        assert [r["seed"] for r in rows]==SEEDS
        hashes=[r["data"] for r in rows]
        init=np.array([r["initial"] for r in rows])
        if sample is None:
            sample,base=hashes,init
            assert len(set(hashes))==16 and min(init)>0
        assert sample==hashes
        np.testing.assert_allclose(base,init,atol=1e-10,rtol=0.)
        budget=np.array([r["budget"] for r in rows])
        traj=np.array([r["trace"] for r in rows])
        assert traj.shape==(16,64,3,8) and budget.shape==(16,64)
        assert np.isfinite(traj).all() and np.isfinite(budget).all()
        loss,drop,actual,held,norm,first,second,bound=np.moveaxis(traj,-1,0)
        assert all(np.min(x)>0 for x in (loss,actual,held,norm,second,bound,budget))
        if cell%3==0:
            anchor=actual[:,:,0]
        update("replay",budget-anchor,1e-9)
        update("budget",actual-budget[:,:,None],1e-9)
        update("identity",drop+first+held,1e-10)
        update("cubic",np.maximum(0.,abs(drop+first+second*.5)-bound),1e-10)
        np.testing.assert_allclose(init[:,None,None]-drop.cumsum(axis=1),loss,rtol=0.,atol=1e-10)
        moment={k:np.array([r["moment"][k] for r in rows]) for k in ("before","after","error")}
        if cell%3==0:
            ref=moment["before"]
        np.testing.assert_allclose(ref,moment["before"],rtol=1.e-11)
        if cell%3==2:
            update("whitening",moment["error"],1e-10)
        data.append((traj,moment))
    return data,base,audits


def reduce(data,base,audits):
    idx=np.random.Generator(np.random.PCG64(RNG)).integers(16,size=(REPS,16))
    mult=np.bincount((idx+16*np.arange(REPS)[:,None]).ravel(),minlength=REPS*16).reshape(-1,16)/16
    def summary(x,raw=True):
        assert x.shape[0]==16 and np.isfinite(x).all()
        lo,hi=np.quantile(mult@x,[.025,.975],axis=0)
        z=dict(mean=x.mean(0).tolist(),lo=lo.tolist(),hi=hi.tolist())
        if raw:z["seeds"]=x.tolist()
        return z
    def endpoints(x):
        return dict(step8=summary(x[:,7]),early=summary(x[:,:8].mean(1)),
                    final=summary(x[:,-1]),mean=summary(x.mean(1)))
    out=dict(seeds=SEEDS,steps=64,draws=REPS,rng=RNG,less_is_better=True,units="millinats",
             initial=summary(1000*base),checks=audits,protocol=sha(HERE/"PROTOCOL.md"),geometries={})
    for i,geom in enumerate(GEOM):
        cells={}
        values={}
        for j,pre in enumerate(PRE):
            a,m=data[i*3+j]
            row=cells[pre]=dict(condition=summary(m["after"]),arms={},gaps={})
            for k,name in enumerate(METHODS):
                loss,drop,batch,held,norm,first,second,bound=1000*a[:,:,k,:].transpose(2,0,1)
                values[pre,name]=loss
                row["arms"][name]=dict(excess=endpoints(loss),curve=summary(loss,False),
                                  held=summary(held.mean(1)),train=summary(batch.mean(1)),
                                  movement=summary(held,False),first=summary(first.mean(1)),
                                  second=summary(second.mean(1)),step_norm=summary(norm.mean(1)/1000))
            for name in METHODS[:2]:
                row["gaps"][name]=endpoints(values[pre,name]-values[pre,"fisher"])
        desc={}
        for name in METHODS[:2]:
            raw=values["raw",name]-values["raw","fisher"]
            full=values["full",name]-values["full","fisher"]
            desc["compression_"+name]=endpoints(full-.1*raw)
            desc["raw_fisher_vs_full_"+name]=endpoints(values["full",name]-values["raw","fisher"])
        desc["full_vs_diagonal_gradient"]=endpoints(values["diagonal","gradient"]-values["full","gradient"])
        desc["full_vs_raw_gradient"]=endpoints(values["raw","gradient"]-values["full","gradient"])
        desc["diagonal_vs_raw_gradient"]=endpoints(values["raw","gradient"]-values["diagonal","gradient"])
        out["geometries"][geom]=dict(cells=cells,contrasts=desc)
    primary=out["geometries"]["mixed"]
    terms=[(arm,end) for arm in METHODS[:2] for end in ("final","mean")]
    def wins(pre):
        return all(primary["cells"][pre]["gaps"][arm][end]["lo"]>0 for arm,end in terms)
    raw,full=wins("raw"),wins("full")
    compressed=all(primary["contrasts"]["compression_"+arm][end]["hi"]<0 for arm,end in terms)
    out["decision"]=dict(raw=raw,full=full,survival=raw and full,attenuation=raw and compressed)
    return out


def present(d):
    def s(x):return " ".join(f"{x[k]:.5f}" for k in ("mean","lo","hi"))
    print("Checks",d["checks"],"initial",s(d["initial"]))
    print("Decision",d["decision"])
    for name,geom in d["geometries"].items():
        for key,v in geom["cells"].items():
            print(name,key,"condition",round(v["condition"]["mean"],4))
            for arm,x in v["arms"].items():
                print(arm,*(f"{x['excess'][t]['mean']:.4f}" for t in ("step8","early","mean","final")),
                      f"train / held {x['train']['mean']:.5f} {x['held']['mean']:.5f}")
            if name=="mixed":
                for a,z in v["gaps"].items():
                    print("Fisher over",a,"final",s(z["final"]),"average",s(z["mean"]))
        for a,z in geom["contrasts"].items():
            if a=="full_vs_diagonal_gradient" or name=="mixed":
                print(a,"final",s(z["final"]),"average",s(z["mean"]))


if __name__=="__main__":
    assert __debug__
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    result=reduce(*collect(args.folder))
    raw=json.dumps(result,allow_nan=False,indent=2)+"\n"
    if args.output.exists():
        assert args.output.read_text()==raw,"use a fresh output"
    else:
        with args.output.open("x") as f:f.write(raw)
    present(result)
