"""Post hoc sensitivity from saved weights with no model updates.

Rebuilds aggregate landscape and centered quadratic removal from the eight
local training cells. Uses the exact population target on the synthetic law.
"""
import argparse,json
import numpy as np
from pathlib import Path
from verify_balance import panel,logits
from reduce_balance import OPS,PANELS,MODELS,SURF

HERE=Path(__file__).resolve().parent
def excess(q,target):
    p=1/(1+np.exp(-target))
    return 1000*(np.logaddexp(0,q)-np.logaddexp(0,target)-p*(q-target))

def independent_replay(root,output):
    # Descriptive landscape in the original x,y coordinates, averaged over
    # signs, streams and both training recipes. The three rectangles are
    # the actual in-distribution and held magnitude ranges.
    x=np.geomspace(.4,7.,65)
    y=np.geomspace(.10,3.,65)
    xx,yy=np.meshgrid(x,y)
    a,b=xx.ravel(),yy.ravel()
    maps=np.zeros((len(SURF),len(y),len(x)))
    replay={}
    for opt in OPS:
        summary=replay[opt]={}
        chunks=[]
        for block in range(2):
            with np.load(root/f"bind-{opt}-{block}.npz",allow_pickle=False) as f:
                chunks.append({k:f["params_"+k][-1] for k in SURF})
                for j,k in enumerate(SURF):
                    raw=chunks[-1][k]
                    for sx in (-1,1):
                        for sy in (-1,1):
                            for h in (-1,1):
                                coords=np.stack((sx*a,sy*b,np.full_like(a,h)))
                                z=coords[0]*coords[1]+.6*h
                                value=np.zeros_like(z)
                                for state in np.array_split(raw,8):
                                    q=logits(k,state,coords)
                                    value+=excess(q,z).mean(0)/8
                                maps[j]+=value.reshape(xx.shape)/(8*2*2)
        state=np.concatenate([r["quad"] for r in chunks])
        u=state[:,4:28].reshape(-1,8,3)
        c=state[:,28:]
        A=u.transpose(0,2,1)@(u*c[:,:,None])/4
        for j,name in enumerate(PANELS):
            coords,w,z=panel(j,"bind",12)
            a1,a2,h=coords
            q=logits("quad",state,coords)
            # Each intervention removes two centered terms. The intercept
            # keeps the native logit mean fixed at all test points.
            delta=A[:,0,0,None]*(a1**2-13/12)+A[:,1,1,None]*(a2**2-13/12)
            placebo=2*(A[:,0,2,None]*a1*h+A[:,1,2,None]*a2*h)
            if j==0:
                np.testing.assert_allclose(delta@w,0.,atol=1e-12)
                np.testing.assert_allclose(placebo@w,0.,atol=1e-12)
            loss=np.stack([excess(v,z)@w for v in (q,q-delta,q-placebo)])
            expected=json.loads((output/"BALANCE.json").read_text())["trajectories"]["bind"][opt]["512"]["quad"]["panels"][name]["loss"]
            np.testing.assert_allclose(loss[0].mean(),expected,rtol=0,atol=1e-10)
            summary[name]=dict(zip(("raw","remove_squares","remove_cross_history"),loss.mean(1).tolist()))
            summary[name].update(square_gain_se=float((loss[0]-loss[1]).std(ddof=1)/np.sqrt(512)))
    assert np.isfinite(maps).all() and np.min(maps)>0.
    (output/"REMOVAL.json").write_text(json.dumps(replay,indent=2)+"\n")
    np.savez_compressed(output/"LANDSCAPE.npz",x=x,y=y,maps=maps,models=SURF)
    print(replay)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",nargs="?",type=Path,default=HERE)
    p.add_argument("--output",type=Path,default=HERE)
    args=p.parse_args()
    independent_replay(args.root,args.output)
