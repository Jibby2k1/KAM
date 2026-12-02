"""Independent exact matrix and integer-count audit. No model fitting."""
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np
from sympy import ZZ
from sympy.polys.matrices import DomainMatrix

from run import DRAWS,SEED_BOOT,design,digest,directional,setting,write


def fraction(record):
    return Fraction(record["exact_numerator"],record["exact_denominator"])


def reconstruct_matrix(c,side,offset):
    h=c.spec.half
    N=c.spec.vertices
    i=slice(side*h,(side+1)*h)
    j=slice((1-side)*h,(2-side)*h)
    out=[]
    for q in range(N):
        k0=(q+offset)%N
        k1=(k0+1)%N
        u=c.query[side,q,i]
        v=c.key[1-side,k0,j]-c.key[1-side,k1,j]
        out.append([int(a)*int(b) for a in u for b in v])
    d=np.array(out,dtype=np.int64)
    n0=N*4096
    A=100*(d.T@d)+n0*np.eye(h*h,dtype=np.int64)
    return DomainMatrix.from_list(A.tolist(),ZZ),100*n0


def rational_diagonal_check(c,seed_lock,aggregate,seed):
    chosen={}
    by_offset={}
    for side in (0,1):
        dets={}
        for off,rec in seed_lock["all_offset_candidates"][str(side)].items():
            off=int(off)
            A,unit=reconstruct_matrix(c,side,off)
            determinant=int(A.det())
            assert determinant==rec["regularized_integer_determinant"]
            dets[off]=determinant
            if side==0:
                F,den=A.inv_den(method="charpoly")
                z=F.to_list()
                wt=directional.kappa(c.spec.half)
                val=Fraction(sum(int(z[k][k])*int(w) for k,w in enumerate(wt))*unit,
                             int(den)*int(wt.sum()))
                assert val==fraction(rec["exact_external_unit_trace_leverage"])
                by_offset[off]=(val,A,F,int(den),unit)
        chosen[side]=min(dets,key=lambda k:(-dets[k],k))
    weighted=min(by_offset,key=lambda k:(by_offset[k][0],k))
    both=seed_lock["arm_layouts"]
    assert both["weighted"]["selected_offset_pair_starts"]==[weighted,chosen[1]]
    assert both["logdet"]["selected_offset_pair_starts"]==[chosen[0],chosen[1]]
    outer=design.panel(c,"cross")
    standard=directional.target_rows(outer,c)
    shifted=directional.target_rows(outer,c,True)
    results={}
    for tag,p in (("ordinary_realized",standard),("shifted_realized",shifted)):
        h=c.spec.half
        x=p.feature_matrix().reshape(len(p.group),2*h,2*h)[:,:h,h:].reshape(len(p.group),h*h)
        M=x.T@x
        H=DomainMatrix.from_list(M.tolist(),ZZ)
        entries={}
        for arm in both:
            off=both[arm]["selected_offset_pair_starts"][0]
            _,A,Z,den,unit=by_offset[off]
            cross=Z.matmul(H).to_list()
            value=Fraction(sum(int(cross[j][j]) for j in range(len(M)))*unit,den*int(np.trace(M)))
            assert value==fraction(aggregate["per_seed_realized_leverage"][str(seed)][tag][arm])
            entries[arm]=float(value)
        results[tag]=entries
    return shifted


def score_exact_count(panel,coef,gauge):
    d=panel.query.shape[-1]
    q,k0,k1=(v.astype(np.float64)/8. for v in (panel.query,panel.left,panel.right))
    w=coef.reshape(d,d)
    helper=lambda z:np.einsum("ni,ij,nj->n",q,w,z,optimize=False)
    goods=(helper(k0)-helper(k1))*np.sign(panel.targets(gauge))>design.STRICT_THRESHOLD
    return goods.reshape(len(np.unique(panel.group)),-1)


def integer_interval(a,den):
    r=np.random.Generator(np.random.PCG64(SEED_BOOT))
    s=r.integers(0,len(a),(DRAWS,len(a)))
    q=r.integers(0,a.shape[1],(DRAWS,*a.shape),dtype=np.int32)
    vals=[sum(int(a[j][r].sum()) for j,r in zip(sr,qr,strict=True)) for sr,qr in zip(s,q,strict=True)]
    result=(100*np.quantile(vals,[.025,.975])/(den*a.size)).tolist()
    return {"numerator_correct_gain":int(a.sum()),"total_trials":den*a.size,
            "point_pp":float(100*a.sum()/(den*a.size)),"interval_pp":result}


def check(work,expected):
    source=Path(__file__).resolve().parent/"FULL_SOURCE.safe.json"
    output=work/"aggregate.safe.json"
    assert digest(output)==expected
    ag=json.loads(output.read_text())
    assert digest(source)==ag["exact_prelabeled_source_sha256"]
    release=work/"fit-release.json"
    states=work/"fit-state.npz"
    assert digest(release)==ag["fit_release_sha256"] and digest(states)==ag["frozen_model_states_sha256"]
    assert json.loads(release.read_text())["held_inputs_or_labels_opened"] is False
    locks=json.loads(source.read_text())
    spec,seeds=setting(False)
    pair=[]
    complete=[]
    with np.load(states,allow_pickle=False) as fits:
        for seed in seeds:
            c=design.codebook(seed,spec)
            shift=rational_diagonal_check(c,locks["prelabel"][str(seed)],ag,seed)
            signed=[]
            for arm in ("weighted","logdet"):
                both=[]
                for g in design.GAUGES:
                    y=score_exact_count(shift,fits[f"{seed}/{arm}/{g}"],g)
                    m=ag["all_held_metrics_by_seed"][str(seed)][arm][g]["shifted_target"]
                    assert y.mean()==m["strict_both_orders_accuracy"]
                    assert y.all(axis=1).mean()==m["strict_all_candidate_pairs_per_query"]
                    both.append(y)
                signed.append(both)
            first,second=signed
            pair.append(sum(a.sum(axis=1) for a in first)-sum(a.sum(axis=1) for a in second))
            complete.append(sum(a.all(axis=1).astype(int) for a in first)-sum(a.all(axis=1).astype(int) for a in second))
    measures={"pair":integer_interval(np.stack(pair),12),
              "complete_query":integer_interval(np.stack(complete),2)}
    for arm,r in measures.items():
        control=ag["matched_readouts"]["shifted_target"]["weighted_minus_controls"]["logdet"][arm]
        assert abs(control["point_pp"]-r["point_pp"])<1e-12
        assert np.allclose(control["conditional_crossed_95_pp"],r["interval_pp"],atol=1e-12,rtol=0)
    return {"study":"E423-independent-audit-v1","aggregate_sha256":expected,
        "exact_determinant_and_inverse_by_independent_characteristic_polynomial":True,
        "all_prelabeled_and_realized_leverage_values_reproduced":True,
        "frozen_bilinear_score_and_integer_bootstrap_reproduced":measures,
        "new_optimization_performed":False}


if __name__=="__main__":
    write(Path(sys.argv[3]),check(Path(sys.argv[1]),sys.argv[2]))
