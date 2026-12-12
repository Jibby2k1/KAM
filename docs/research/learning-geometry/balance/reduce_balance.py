"""Summarize the eight cells after all runs finish. Exports aggregate data only."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
LAWS=("bind","linear")
OPS=("sgd","adam")
CAND=("orbit","quad","orbit_quad")
REF=("affine","dot","query","frozen","mlp","product","sufficient")
MODELS=("query","affine","dot","frozen","mlp","product","sufficient","orbit","quad","orbit_quad","post_query","post_quad")
SURF=("query","orbit","quad","orbit_quad")
PANELS=("native","outer","stretch")
AGES=(0,32,128,256,512)
N=512
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def idx(name):return MODELS.index(name)
def readcell(root,law,opt,block,expected):
    path=root/f"{law}-{opt}-{block}.npz"
    receipt=path.with_suffix(".sha256")
    if receipt.exists():assert receipt.read_text().split()==[sha(path),path.name]
    with np.load(path,allow_pickle=False) as f:
        assert str(f["manifest"])==expected
        assert list(f["models"])==list(MODELS) and list(f["ages"])==list(AGES)
        assert list(f["surfaces"])==list(SURF) and list(f["panels"])==list(PANELS)
        assert list(f["quadratics"])==["quad","orbit_quad"]
        assert (str(f["law"]),str(f["opt"]),int(f["block"]))==(law,opt,block)
        d={k:f[k] for k in ("scores","drift","surface","coef","digest")}
    for k in ("scores","drift","surface","coef"):assert np.isfinite(d[k]).all()
    return d

def quad_drift(c,drift):
    # E[(q(4x,y/4,h)-q(x,y,h))²] over the native law. Contributions
    # of linear and squared terms are orthogonal under independent fair signs.
    _,b,g,_,e,f,_,_,k,l=np.moveaxis(c,-1,0)
    m2=13/12
    m4=(1.5**5-.5**5)/5
    parts=dict(x=9*m2*(b*b+k*k),y=.75**2*m2*(g*g+l*l),
               squares=m4*((15*e)**2+(15*f/16)**2)-2*15*e*(15*f/16)*m2**2)
    total=sum(parts.values())
    np.testing.assert_allclose(total,drift**2,atol=1e-10,rtol=1e-10)
    return {**{key:float(x.mean()) for key,x in parts.items()},"total":float(total.mean())}

def summarize(blocks):
    z=np.concatenate([b["scores"] for b in blocks],axis=3)
    d=np.concatenate([b["drift"] for b in blocks],axis=2)
    c=np.concatenate([b["coef"] for b in blocks],axis=2)
    assert z.shape==(12,5,3,N,4) and d.shape==(12,5,N,2) and c.shape==(2,5,N,10)
    assert z[:,:,:,:,0].min()>=-1e-8
    for k in ("orbit","orbit_quad","sufficient","post_query","post_quad"):
        assert np.count_nonzero(d[idx(k)])==0
    for k in ("quad","orbit_quad","post_quad"):
        base=c[1 if k=="orbit_quad" else 0,:,:,7]
        np.testing.assert_allclose(z[idx(k),:,:,:,1],np.repeat(base[:,None,:],3,axis=1),atol=1e-10,rtol=1e-10)
    out={}
    for i,age in enumerate(AGES):
        rows={}
        for a,name in enumerate(MODELS):
            metrics={}
            for j,panel in enumerate(PANELS):
                x=z[a,i,j]
                means=x.mean(0)
                metrics[panel]=dict(zip(("loss","ratio","ece","rmse"),means.tolist()))
                metrics[panel].update(hits=int((abs(x[:,1]-1)<=.25).sum()),
                    ratio_se=float(x[:,1].std(ddof=1)/math.sqrt(N)),loss_se=float(x[:,0].std(ddof=1)/math.sqrt(N)))
            rows[name]=dict(panels=metrics,drift_rms=float(np.mean(d[a,i,:,0]**2)**.5),
                            drift_max=float(d[a,i,:,1].max()))
        rows["quad"]["drift_components"]=quad_drift(c[0,i],d[idx("quad"),i,:,0])
        for k,name in enumerate(("quad","orbit_quad")):
            rows[name]["coefficient_mean"]=c[k,i].mean(0).tolist()
            rows[name]["coefficient_rms"]=np.sqrt((c[k,i]**2).mean(0)).tolist()
        out[age]=rows
    return z,out

def reduce(root,output):
    expected=sha(root/"INPUT.sha256")
    output.mkdir(exist_ok=True,parents=True)
    trajectories={};tests={};draws=set();surfaces={}
    for law in LAWS:
        series=trajectories[law]={}
        for opt in OPS:
            blocks=[readcell(root,law,opt,b,expected) for b in (0,1)]
            pair=[str(b["digest"]) for b in blocks]
            if opt=="sgd":
                assert all(k not in draws for k in pair)
                draws.update(pair);previous=pair
            else:assert pair==previous
            data,series[opt]=summarize(blocks)
            if law=="linear":continue
            surfaces[opt]=np.mean([x["surface"] for x in blocks],axis=0)
            tests[opt]={}
            for k in CAND:
                tests[opt][k]={}
                for j,panel in enumerate(PANELS):
                    gains={}
                    for ref in REF:
                        v=data[idx(ref),-1,j,:,0]-data[idx(k),-1,j,:,0]
                        mu=float(v.mean())
                        span=3.7*float(v.std(ddof=1))/math.sqrt(N)
                        gains[ref]=[mu,mu-span,mu+span]
                    tests[opt][k][panel]=gains
    assert len(draws)==4
    decisions={}
    for k in CAND:
        rec=decisions[k]={}
        for panel in PANELS:
            def low(reference):
                return min(tests[o][k][panel][reference][1] for o in OPS)
            hits=min(trajectories["bind"][o][512][k]["panels"][panel]["hits"] for o in OPS)
            gate=hits>=410 and low("affine")>20 and low("dot")>20
            ok=gate and (panel=="native" or rec["native"]["transfer"])
            row=rec[panel]=dict(panel_pass=gate,transfer=ok,benefits={name:low(name)>1 for name in REF})
            if panel!="native":
                floor=min(tests[o][k]["native"]["query"][1] for o in OPS)
                row["corrects"]=ok and low("query")>1 and floor> -5
        rec["both_corrected"]=rec["outer"]["corrects"] and rec["stretch"]["corrects"]
    result=dict(ages=AGES,streams=N,candidates=CAND,models=MODELS,surfaces=SURF,panels=PANELS,
                family=126,critical=3.7,trajectories=trajectories,tests=tests,decisions=decisions)
    (output/"BALANCE.json").write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
    np.savez_compressed(output/"SURFACES.npz",**surfaces)
    for name,panels in decisions.items():
        print(name,[(p,panels[p]["transfer"],panels[p].get("corrects")) for p in PANELS])
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",nargs="?",type=Path,default=HERE)
    p.add_argument("--output",type=Path,default=HERE)
    args=p.parse_args()
    reduce(args.root,args.output)
