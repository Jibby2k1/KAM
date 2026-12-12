"""Verify four cells and apply the 54 prespecified comparisons."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
LAWS=("bind","radius");OPS=("sgd","adam")
MODELS=("dot","full","axis","trace","sham","compact","moment","aligned","wrong",
        "oracle","known","unit","unit_small","project")
PANELS=("native","outer","stretch")
AGES=(0,32,128,256,512)
N=512
T=3.5
MULTI=(("trace","axis"),("trace","sham"),("trace","full"),
       ("moment","trace"),("moment","wrong"),("moment","oracle"))
EXTRA=(("unit","trace"),("unit_small","compact"),("project","compact"),
       ("aligned","compact"),("aligned","known"),("moment","axis"),("moment","full"))
CONTROL=(("full","trace"),("sham","trace"))

def pairs(law,panel):
    if law=="radius":return CONTROL if panel=="native" else ()
    return MULTI+(EXTRA if panel=="stretch" else ())

def ix(k):return MODELS.index(k)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def key(a,b):return a+"_over_"+b

def expected(law):
    rng=np.random.default_rng([948603,LAWS.index(law)])
    theta=rng.random(N)*2*math.pi
    digest=hashlib.sha256(theta.tobytes())
    z4=np.zeros(N,dtype=complex)
    for _ in range(32):
        z=rng.random((16,N,32,6))
        digest.update(z.tobytes())
        x,y=np.moveaxis((2*(z[...,:2]>.5)-1)*(.5+z[...,3:5]),-1,0)
        obs=(x-1j*y)*np.exp(1j*theta[:,None])
        z4-=(obs**4).sum((0,2))
    direction=np.exp(1j*np.angle(z4)/2)
    return digest.hexdigest(),theta,direction

def cell(root,law,opt,expected_values):
    path=root/f"{law}-{opt}.npz"
    assert path.with_suffix(".sha256").read_text().split()==[sha(path),path.name]
    digest,theta,w=expected_values
    with np.load(path,allow_pickle=False) as f:
        assert str(f["manifest"])==sha(root/"INPUT.sha256")
        assert (str(f["law"]),str(f["opt"]),str(f["digest"]))==(law,opt,digest)
        assert tuple(f["models"])==MODELS and tuple(f["panels"])==PANELS and tuple(f["ages"])==AGES
        c=f["coef"];s=f["scores"]
        np.testing.assert_array_equal(f["theta"],theta)
        np.testing.assert_allclose(f["estimated"],np.stack((w.real,w.imag),-1),atol=1e-12,rtol=1e-12)
    assert c.shape==(14,5,N,9) and s.shape==(14,5,3,N,4)
    assert np.isfinite(c).all() and np.isfinite(s).all() and s[...,0].min()>-1e-8
    assert np.count_nonzero(c[:,0])==0
    for j in range(3):np.testing.assert_allclose(s[:,:,j,:,1],c[:,:,:,6],atol=1e-10)
    for name in MODELS:
        if name not in ("full","sham"):assert not np.count_nonzero(c[ix(name),:,:,8])
    for name in ("known","oracle"):
        np.testing.assert_allclose(c[ix(name),:,:,7],0,atol=1e-11)
    dephased=w*np.exp(-2j*theta)
    for name in ("moment","aligned","project","wrong"):
        z=c[ix(name),:,:,6]+1j*c[ix(name),:,:,7]
        diff=z*np.conjugate(dephased)
        np.testing.assert_allclose(diff.real if name=="wrong" else diff.imag,0,atol=1e-11)
    for name,base in (("unit","trace"),("unit_small","compact")):
        z=c[ix(base),1:,:,6:8]
        np.testing.assert_allclose(c[ix(name),1:,:,6:8],z/np.linalg.norm(z,axis=-1,keepdims=True),atol=1e-11)
        np.testing.assert_array_equal(c[ix(name),:,:,:6],c[ix(base),:,:,:6])
    return s,c

def interval(d):
    mu=float(d.mean());diff=T*float(d.std(ddof=1))/math.sqrt(N)
    return [mu,mu-diff,mu+diff]

def summarize(s,c):
    out={}
    for i,age in enumerate(AGES):
        block=out[age]={}
        for a,name in enumerate(MODELS):
            coeff=c[a,i]
            A=coeff[:,6];B=coeff[:,7]
            angle=np.degrees(np.arctan2(abs(B),abs(A)))/2
            arm=block[name]=dict(mean_coef=coeff.mean(0).tolist(),rms_coef=np.sqrt((coeff**2).mean(0)).tolist(),
                median_degrees=float(np.median(angle)) if age and name!="dot" else None,
                rms_degrees=float(np.sqrt(np.mean(angle**2))) if age and name!="dot" else None,
                reversed=int((A<0).sum()))
            for j,panel in enumerate(PANELS):
                vals=s[a,i,j]
                arm[panel]=dict(zip(("loss","ratio","ece","rmse"),vals.mean(0).tolist()))
                arm[panel].update(se=float(vals[:,0].std(ddof=1)/math.sqrt(N)),
                     quantiles=np.quantile(vals[:,0],[.1,.5,.9]).tolist())
    return out

def reduce(root,output):
    output.mkdir(exist_ok=True,parents=True)
    metrics={};tests={};count=0
    for law in LAWS:
        exp=expected(law)
        metrics[law]={};tests[law]={}
        for opt in OPS:
            s,c=cell(root,law,opt,exp)
            metrics[law][opt]=summarize(s,c)
            group=tests[law][opt]={}
            for j,panel in enumerate(PANELS):
                group[panel]={}
                for pref,base in pairs(law,panel):
                    group[panel][key(pref,base)]=interval(s[ix(base),-1,j,:,0]-s[ix(pref),-1,j,:,0])
                    count+=1
    assert count==54
    def low(a,b,p="stretch",law="bind"):
        return min(tests[law][o][p][key(a,b)][1] for o in OPS)
    native=low("trace","full","native")>-5 and all(low("trace",b,"native")>20 for b in ("axis","sham"))
    robust=native and max(tests["bind"][o]["stretch"][key("moment","trace")][2] for o in OPS)<=20
    prior=all(low("moment",b)>20 for b in ("trace","wrong","axis","full")) and all(
             low("moment","oracle",p)>-5 for p in PANELS)
    decisions=dict(native=native,robust=robust,moment=prior,
         radial=all(low(a,b,"native","radius")>5 for a,b in CONTROL),
         normalization=low("unit","trace")>20 and low("unit_small","compact")>20,
         projection=low("project","compact")>20,alignment=low("aligned","compact")>20,
         near_known=low("aligned","known")>=-5)
    report=dict(ages=AGES,models=MODELS,panels=PANELS,streams=N,family=count,critical=T,
                metrics=metrics,tests=tests,decisions=decisions)
    (output/"ORIENTATION.json").write_text(json.dumps(report,indent=1,allow_nan=False)+"\n")
    print(decisions)
    for o in OPS:print(o,"stretch",tests["bind"][o]["stretch"])
    return report

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path,nargs="?",default=HERE)
    parser.add_argument("--output",type=Path,default=HERE)
    args=parser.parse_args()
    reduce(args.root,args.output)
