"""Check source pairing and report the registered 56 comparisons over four training cells."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
LAWS=("bind","square")
OPS=("sgd","adam")
BASE=("quad","off","sham","direct","direct_off","direct_sham")
MODELS=BASE+("dot","product","sufficient")+tuple("rot_"+m for m in BASE)
PANELS=("native","outer","stretch")
AGES=(0,32,128,256,512)
N=512
T=3.5
PAIRS=(("off","quad"),("off","sham"),("off","dot"),("off","product"),("off","sufficient"),
       ("off","direct_off"),("direct_off","direct"),("direct_off","direct_sham"))
def ix(k):return MODELS.index(k)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()

def expected_seed(law):
    rng=np.random.default_rng([917654,LAWS.index(law)])
    u=rng.random((512,8,3))*(2/math.sqrt(3))-1/math.sqrt(3)
    code=hashlib.sha256(u.tobytes())
    for i in range(32):code.update(rng.random((16,N,32,6)).tobytes())
    return code.hexdigest()

def fetch(root,law,opt,seed):
    path=root/f"{law}-{opt}.npz"
    receipt=path.with_suffix(".sha256")
    if receipt.exists():assert receipt.read_text().split()==[sha(path),path.name]
    with np.load(path,allow_pickle=False) as f:
        assert str(f["manifest"])==sha(root/"INPUT.sha256")
        assert (str(f["law"]),str(f["opt"]),str(f["digest"]))==(law,opt,seed)
        assert tuple(f["models"])==MODELS and tuple(f["panels"])==PANELS and tuple(f["ages"])==AGES
        q=f["coef"];s=f["scores"]
    assert np.isfinite(s).all() and np.isfinite(q).all() and s[...,0].min()>-1e-8
    assert q.shape==(15,5,512,9) and s.shape==(15,5,3,512,4)
    assert np.count_nonzero(q[:,0])==0
    for j in range(3):np.testing.assert_allclose(s[:,:,j,:,1],q[:,:,:,4],atol=1e-11,rtol=1e-11)
    for net in ("off","direct_off"):
        assert np.count_nonzero(q[ix(net),:,:,7:])==0
        assert np.count_nonzero(q[ix("rot_"+net),:,:,4])==0
    for net in ("sham","direct_sham","rot_sham","rot_direct_sham"):
        assert np.count_nonzero(q[ix(net),:,:,5:7])==0
    return s,q

def interval(difference):
    mean=float(difference.mean())
    half=T*float(difference.std(ddof=1))/math.sqrt(N)
    return [mean,mean-half,mean+half]

def key(first,second):return first+"_over_"+second

def summarize(scores,coef):
    series={}
    for i,step in enumerate(AGES):
        models=series[step]={}
        for a,name in enumerate(MODELS):
            params=coef[a,i]
            output=models[name]=dict(mean_coef=params.mean(0).tolist(),rms_coef=np.sqrt((params**2).mean(0)).tolist())
            for j,panel in enumerate(PANELS):
                z=scores[a,i,j]
                output[panel]=dict(zip(("loss","ratio","ece","rmse"),z.mean(0).tolist()))
                output[panel].update(hits=int((abs(z[:,1]-1)<=.25).sum()),
                    loss_se=float(z[:,0].std(ddof=1)/np.sqrt(N)),
                    loss_quantiles=np.quantile(z[:,0],[.1,.5,.9]).tolist())
    return series

def reduce(root,output):
    output.mkdir(exist_ok=True,parents=True)
    trials={o:{} for o in OPS};series={};neg={o:{} for o in OPS}
    count=0
    for law in LAWS:
        seed=expected_seed(law)
        cells=series[law]={}
        for opt in OPS:
            s,c=fetch(root,law,opt,seed)
            cells[opt]=summarize(s,c)
            if law=="bind":
                for j,panel in enumerate(PANELS):
                    tests=trials[opt][panel]={}
                    for pref,base in PAIRS:
                        tests[key(pref,base)]=interval(s[ix(base),-1,j,:,0]-s[ix(pref),-1,j,:,0])
                        count+=1
            control="rotation" if law=="bind" else "square"
            prefix="rot_" if law=="bind" else ""
            neg[opt][control]={}
            for model,base in (("off","quad"),("direct_off","direct")):
                neg[opt][control][model]=interval(s[ix(prefix+model),-1,0,:,0]-s[ix(prefix+base),-1,0,:,0])
                count+=1
    assert count==56
    low=lambda panel,a,b:min(trials[opt][panel][key(a,b)][1] for opt in OPS)
    hits=min(series["bind"][opt][512]["off"][p]["hits"] for p in PANELS for opt in OPS)
    gates=dict(recovery=hits>=410,dot=all(low(p,"off","dot")>20 for p in PANELS),
               stretch=all(low("stretch","off",k)>20 for k in ("quad","sham")),
               other_panels=all(low(p,"off","quad")>=-5 for p in ("native","outer")))
    controls={negative:all(neg[o][negative][k][1]>5 for o in OPS for k in ("off","direct_off"))
              for negative in ("rotation","square")}
    basis=all(low("stretch","direct_off",b)>20 for b in ("direct","direct_sham"))
    benefits={p:{k:low(p,"off",k)>1 for k in ("product","sufficient","direct_off")} for p in PANELS}
    decisions=dict(primary=all(gates.values()),gates=gates,basis=basis,harmful=controls,benefits=benefits)
    report=dict(ages=AGES,models=MODELS,panels=PANELS,streams=N,family=count,critical=T,
                metrics=series,tests=trials,control_costs=neg,decisions=decisions)
    (output/"OFFDIAG.json").write_text(json.dumps(report,indent=1,allow_nan=False)+"\n")
    print(decisions)
    for o in OPS:print(o,"stretch",trials[o]["stretch"],"control",neg[o])
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path,nargs="?",default=HERE)
    p.add_argument("--output",type=Path,default=HERE)
    args=p.parse_args()
    reduce(args.root,args.output)
