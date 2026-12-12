"""Independent NumPy replay of saved polynomial coefficients and final estimates."""
import argparse,json,math
from pathlib import Path
import numpy as np
from reduce_offdiag import HERE,LAWS,OPS,PANELS,AGES,MODELS,ix,N,PAIRS,key

def panel(name,law,degree):
    g,u=np.polynomial.legendre.leggauss(degree)
    v=1+.5*g if name!="outer" else 2+.4*g
    r=np.concatenate((-v,v))
    a,b,h=[x.flatten() for x in np.meshgrid(r,r,(-1.,1.),indexing="ij")]
    if name=="stretch":a*=4;b/=4
    w=np.tile(u/4,2)
    w=np.repeat(np.outer(w,w).flatten()/2,2)
    basis=np.stack((np.ones_like(a),a,b,h,a*b,a*h,b*h,a*a-13/12,b*b-13/12))
    z=(a*b if law=="bind" else a*a-13/12)+.6*h
    return basis,w,z

def calculate(coef,basis,w,z):
    q=coef@basis
    y=1/(1+np.exp(-z))
    pred=1/(1+np.exp(-q))
    loss=1000*((y*(np.logaddexp(0,-q)-np.logaddexp(0,-z))+
                        (1-y)*(np.logaddexp(0,q)-np.logaddexp(0,z)))@w)
    ratio=q@(w*basis[4])/(w@(basis[4]**2))
    bins=np.minimum((10*pred).astype(int),9)
    ece=[sum(abs(np.bincount(idx,weights=w*v,minlength=10))) for idx,v in zip(bins,pred-y)]
    rmse=np.sqrt((pred-y)**2@w)
    return np.stack((loss,ratio,ece,rmse),axis=1)

def compare(mu,delta):
    central=math.fsum(delta)/N
    se=(math.fsum((float(x)-central)**2 for x in delta)/(N*(N-1)))**.5
    return np.max(abs(np.array(mu)-np.array([central,central-3.5*se,central+3.5*se])))

def verify(root,report):
    records=json.loads(report.read_text())
    n=0;errors=[];replay=np.zeros(4);fine=np.zeros(4)
    for law in LAWS:
        native=[panel(k,law,12) for k in PANELS]
        extra=[panel(k,law,24) for k in PANELS]
        for opt in OPS:
            with np.load(root/f"{law}-{opt}.npz",allow_pickle=False) as f:
                c=f["coef"];s=f["scores"]
            for i,age in enumerate(AGES):
                ids=np.arange(N) if age==512 else np.arange(0,N,64)
                for j,k in enumerate(PANELS):
                    for a,name in enumerate(MODELS):
                        result=calculate(c[a,i,ids],*native[j])
                        test=s[a,i,j,ids]
                        replay=np.maximum(replay,np.max(abs(result-test),axis=0))
                        n+=len(ids)
                        if age==512:
                            check=calculate(c[a,i,::64],*extra[j])
                            fine=np.maximum(fine,np.max(abs(check-test[::64]),axis=0))
            if law=="bind":
                for j,k in enumerate(PANELS):
                    for pref,base in PAIRS:
                        vals=records["tests"][opt][k][key(pref,base)]
                        errors.append(compare(vals,s[ix(base),-1,j,:,0]-s[ix(pref),-1,j,:,0]))
            pre,control=("rot_","rotation") if law=="bind" else ("","square")
            for remove,all_terms in (("off","quad"),("direct_off","direct")):
                vals=records["control_costs"][opt][control][remove]
                errors.append(compare(vals,s[ix(pre+remove),-1,0,:,0]-s[ix(pre+all_terms),-1,0,:,0]))
    assert len(errors)==56 and max(errors)<1e-9 and replay.max()<1e-8
    print("vetted",n,"metric rows. Errors for loss, ratio, ECE, RMSE",replay)
    print("order 24 sensitivity at update 512 every 64th stream",fine)
    print("56 comparisons, maximum absolute error",max(errors))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path,nargs="?",default=HERE)
    parser.add_argument("--report",type=Path,default=HERE/"OFFDIAG.json")
    args=parser.parse_args()
    verify(args.root,args.report)
