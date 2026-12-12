"""Auxiliary representation check. No fitting to outcomes or additional training."""
import hashlib,itertools,json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
def summary(a):
    return dict(zip(("min","p10","median","p90","max"),np.quantile(a,[0,.1,.5,.9,1]).tolist()))
def audit(seed=186043,n=512):
    # Match the recorded x86 array byte-for-byte. Separate the two float64
    # operations, as ARM's fused uniform transform can change low-order bits.
    bound=1/np.sqrt(3)
    u=np.random.Generator(np.random.PCG64(seed)).random((n,8,3))*(2*bound)-bound
    x,y,h=np.array(list(itertools.product((-1.,1.),repeat=3))).T
    cube=np.stack((x,y,h))
    affine=np.stack((np.ones_like(x),x,y,h))
    pairs=np.stack((x*y,x*h,y*h))
    ulog=u@cube
    act=ulog/(1+np.exp(-ulog))
    odd=np.abs((act-act[...,::-1])-ulog).max()
    assert odd < 2e-15
    abc=(act@(x*y*h))/8
    assert abs(abc).max()<1e-15
    mat=pairs@act.transpose(0,2,1)/8
    sv=np.linalg.svd(mat,compute_uv=False)
    rank=(sv>1e-12).sum(axis=1)
    assert np.all(rank==3)
    # beta can cancel arbitrary affine components, so minimize the branch
    # coefficient norm subject only to representing pairwise coordinates.
    target=np.array([np.log(3.),0.,0.])
    c=np.linalg.pinv(mat,rcond=1.e-12)@target
    norm=np.linalg.norm(c,axis=1)
    truth=np.log(3)*(x*y+h)
    branch=(c[...,None]*act).sum(axis=1)
    beta=(truth-branch)@affine.T/8
    reconstructed=beta@affine+branch
    err=np.abs(reconstructed-truth).max()
    assert err<1e-11
    power=(mat[:,0,:]**2).mean(1)
    return dict(seed=seed,streams=n,hash=hashlib.sha256(u.astype("<f8").tobytes()).hexdigest(),
        full_pair_rank=int((rank==3).sum()),rank_tolerance=1e-12,
        odd_identity_max=float(odd),triple_max=float(abs(abc).max()),reconstruction_error=float(err),
        branch_l2=summary(norm),smallest_singular=summary(sv[:,2]),
        condition=summary(sv[:,0]/sv[:,2]),initial_power=float(power.mean()))

if __name__=="__main__":
    d=audit()
    f=HERE/"EMERGENCE.json"
    if f.exists():
        records=json.loads(f.read_text())
        for law in records["cells"].values():
            for cell in law.values():
                assert cell["init_hash"]==d["hash"]
                assert abs(cell["ages"]["0"]["kam"]["power"]-d["initial_power"])<1e-13
                assert max(z["kam"]["spread"] for z in cell["ages"].values())<1e-12
        d["checked_receipts"]=True
    print(json.dumps(d,indent=2))
    (HERE/"GEOMETRY.json").write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
