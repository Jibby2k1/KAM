"""Check the exported aggregates, shrinkage decisions, recorded bounds and synthetic pair."""
from pathlib import Path
import json
import numpy as np
from hashlib import sha256
from direction import DIRECTIONS as FIT, learn, train

HERE=Path(__file__).resolve().parent

def verify_fit(s):
    grid=s["shrinkage_grid"]
    assert grid==[0,.25,.5,.75,1] and set(s["choices"])==set(FIT)
    assert s["fit_count"]==109449 and s["cal_count"]==57173
    assert all(0<=z<=1 for z in s["cal_clip"].values())
    for k,z in s["choices"].items():
        f,c=z["fit"],z["calibration"]
        for x in (f,c):
            assert np.isfinite([x["base"],x["slope"],x["curvature"]]).all() and x["curvature"]<=0
            assert x["base"]==x["scores"][0] and x["gains"][0]==0 and len(x["scores"])==5
            np.testing.assert_allclose(np.add(x["base"],x["gains"]),x["scores"],rtol=0,atol=1.e-13)
            assert np.max(np.diff(x["gains"],n=2))<1e-12
            assert min(np.multiply(grid,x["slope"]*f["gamma"])-x["gains"])>=-1.e-12
        assert -1<=f["gamma"]<=1 and f["gamma"]*f["slope"]>=-1.e-13
        assert f["gains"][-1]>=max(f["gains"])-1.e-12 and f["fitted_log_score"]==f["scores"][-1]
        i=next(j for j,v in enumerate(c["gains"]) if v>=max(c["gains"])-1e-13)
        assert z["shrinkage"]==grid[i] and z["selected"]==grid[i]*f["gamma"]
        assert z["rejected"]==(z["selected"]==0)
        assert z["selected_fit_log_score"]==f["scores"][i] and z["selected_cal_log_score"]==c["scores"][i]
        if k in ("residual","shuffled_fit","permuted"):
            assert max(map(abs,s["params"][k]["orthogonality"]))<1.e-10


def check():
    assert __debug__
    d=json.loads((HERE/"DIRECTION.json").read_text())
    assert d["protocol"]==sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest()
    assert d["seeds"]==[1101,1102,1103]
    for seed,s in zip(d["seeds"],d["selection"]):
        verify_fit(s)
        assert s["seed"]==seed
        assert s["params"]["residual"]["beta"][1]<0
        assert s["choices"]["slope"]["selected"]>0
        assert s["choices"]["residual"]["selected"]>0
        assert s["choices"]["residual"]["shrinkage"]==1
        for z in s["choices"].values():
            f=z["fit"]
            assert f["gains"][-1]>=f["slope"]**2/6-1.e-13
    for p in d["panels"].values():
        m=np.array(p["slope_mn"]["seeds"])
        assert np.min(m)>0
        assert p["reading"]=="no_consistent_reversal"
        for t,pt in zip(d["grid"],p["curve_mn"]):
            assert (np.asarray(pt["seeds"])<=t*m+1e-9).all()
        for k,z in p["contrasts"].items():
            a,b=k.split("-")
            est=z["gain_mn"]
            assert np.isclose(est["mean"],np.mean(est["seeds"]))
            assert est["interval"][0]<=est["interval"][1]
            np.testing.assert_allclose(est["seeds"],1000*np.subtract(p["arms"][b]["nll"]["seeds"],
                p["arms"][a]["nll"]["seeds"]),atol=1e-8,rtol=0.)
            np.testing.assert_allclose(np.add(z["hit_mn"]["seeds"],z["miss_mn"]["seeds"]),est["seeds"],
                                       atol=1e-8,rtol=0.)
        assert max(p["contrasts"]["residual-slope"]["gain_mn"]["seeds"])<0
    for stem in ("CueDirection","CuePair"):
        pin=sha256((HERE/(stem+".lean")).read_bytes()).hexdigest()
        assert pin in (HERE/(stem+".audit")).read_text()


def pair():
    g=np.array([1/5,1/5,1/3,1/3])
    o=np.log(g/(1-g))
    r=np.array([1.,-1.,1.,-1.])
    t=dict(p=np.full(4,.1),copy=np.array([0.,4/15,0.,2/5]))
    logits=dict(O=o,F=o+r,S=o)
    _,vectors=learn(logits)
    np.testing.assert_allclose(vectors["residual"],r)
    fits=train(t,o,vectors)
    assert fits["residual"]["gamma"]==-1.
    assert np.isclose(fits["residual"]["gains"][-1],.5*np.log(1.6))
    assert abs(fits["slope"]["gains"][-1])<1.e-12
    assert abs(fits["intercept"]["gains"][-1])<1.e-12


if __name__=="__main__":
    check()
    pair()
    print("Verified aggregate decisions, per-seed gain bounds, source hashes and four-prefix example.")
