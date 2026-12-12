"""Independent bootstrap and reference optimizer checks. No imports from the training program."""
from pathlib import Path
from hashlib import sha256
import json
import argparse
import numpy as np

HERE=Path(__file__).resolve().parent


def reference(seed,geom):
    """CPU replay of the reference only, using autograd and torch.optim.Adam."""
    import torch
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    rng=torch.Generator().manual_seed(seed)
    def draw(*shape):return torch.randn(*shape,generator=rng)
    digest=sha256()
    def record(v):digest.update(v.contiguous().numpy().tobytes())
    theta=draw(8,8)
    theta/=theta.norm()
    Q,_=torch.linalg.qr(draw(8,8))
    record(theta)
    record(Q)
    scale=torch.diag(torch.linspace(0.,-4.,8).exp2())
    A=(scale@Q,scale,Q)[geom]
    def batch(n):
        x,k=draw(n,8),draw(n,12,8)
        record(x)
        record(k)
        t=((x@theta)[:,None,:]*k).sum(-1).log_softmax(-1)
        return x@A,k,t
    test,keys,t=batch(4096)
    U=torch.zeros(8,8,requires_grad=True)
    opt=torch.optim.Adam([U],lr=.015)
    def predict(x,k):
        return ((x@U)[:,None,:]*k).sum(-1).log_softmax(-1)
    def kl(a,b):
        return ((a-b)*a.exp()).sum(-1).mean().item()
    previous=predict(test,keys).detach()
    trace=[]
    for step in range(64):
        x,k,u=batch(1024)
        y=torch.multinomial(u.exp(),1,generator=rng).flatten()
        record(y)
        opt.zero_grad()
        before=predict(x,k)
        torch.nn.functional.nll_loss(before,y).backward()
        opt.step()
        with torch.no_grad():
            now=predict(test,keys)
            trace.append([kl(t,now),kl(before,predict(x,k)),kl(previous,now)])
            previous=now
    return digest.hexdigest(),np.array(trace)


def audit(folder,summary,adam=True):
    s=json.loads(summary.read_bytes())
    ix=np.random.default_rng(493202).integers(0,16,size=(24000,16))
    errors=[]
    def check(a,x):
        estimates=a[ix].mean(axis=1)
        ref=[a.mean(),*np.percentile(estimates,[2.5,97.5])]
        got=[x[k] for k in ("mean","lo","hi")]
        errors.extend(np.abs(np.subtract(ref,got)))
    def series(a,x):
        for b,k in ((a[:,7],"step8"),(a[:,:8].mean(1),"early"),(a[:,-1],"final"),(a.mean(1),"mean")):
            check(b,x[k])
    for geom,name in enumerate(("mixed","aligned","equal")):
        if adam:stream,expected=reference(4941,geom)
        out=s["geometries"][name]
        paths={}
        for offset,key in enumerate(("raw","diagonal","full")):
            path=folder/f"CELL_{3*geom+offset}.json"
            raw=json.loads(path.read_bytes())
            z=out["cells"][key]
            for i,method in enumerate(("adam","gradient","fisher")):
                traces=np.array([[row[i] for row in v["trace"]] for v in raw["rows"]])
                if adam and offset==i==0:
                    # A separate numerical test across PyTorch and BLAS builds.
                    # The original GPU cells must still agree on data hashes in reduce.py.
                    same_digest=stream==raw["rows"][0]["data"]
                    err=np.max(np.abs(traces[0][:,[0,2,3]]-expected))
                    print(name,"CPU data byte match",same_digest,"max Adam discrepancy in nats",err)
                    assert err<1.e-10, "Use a matching PyTorch build for CPU reference replay."
                a=traces[:,:,0]*1000
                paths[key,method]=a
                series(a,z["arms"][method]["excess"])
                check(traces[:,:,3].mean(1)*1000,z["arms"][method]["held"])
                check(traces[:,:,2].mean(1)*1000,z["arms"][method]["train"])
            for k in ("adam","gradient"):
                series(paths[key,k]-paths[key,"fisher"],z["gaps"][k])
        for k in ("adam","gradient"):
            full=paths["full",k]-paths["full","fisher"]
            raw=paths["raw",k]-paths["raw","fisher"]
            series(full-.1*raw,out["contrasts"]["compression_"+k])
            series(paths["full",k]-paths["raw","fisher"],out["contrasts"]["raw_fisher_vs_full_"+k])
        for first,last in (("full","diagonal"),("full","raw"),("diagonal","raw")):
            series(paths[last,"gradient"]-paths[first,"gradient"],out["contrasts"][first+"_vs_"+last+"_gradient"])
    print("Direct-index bootstrap checks",len(errors),"max discrepancy in millinats",max(errors))
    assert np.max(errors)<1e-8


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("summary",type=Path)
    p.add_argument("--skip-adam",action="store_true")
    args=p.parse_args()
    audit(args.folder,args.summary,not args.skip_adam)
