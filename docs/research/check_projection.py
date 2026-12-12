"""Controlled projection study. All distributions below are generated."""
from pathlib import Path
import numpy as np
import json
from scipy.optimize import minimize
from scipy.special import rel_entr
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

HERE=Path(__file__).resolve().parent

def kl(q,p):
    return float(rel_entr(q,p).sum())

def project(p,q,s):
    assert np.all(p>0) and np.all(q>0) and s.any() and (~s).any()
    assert abs(p.sum()-1)<1e-12 and abs(q.sum()-1)<1e-12
    lo,hi=0.,1.
    for _ in range(64):
        z=(lo+hi)/2
        if z*p[~s].sum()+np.maximum(z*p[s],q[s]).sum()>1:
            hi=z
        else:
            lo=z
    z=(lo+hi)/2
    v=np.where(s,np.maximum(z*p,q),z*p)
    assert abs(v.sum()-1)<1e-12
    return z,v

def pool(p,q,s):
    # The order is deterministic. Equal ratios may be accepted or skipped.
    idx=np.flatnonzero(s)
    seq=idx[np.argsort(q[idx]/p[idx],kind='stable')]
    a,b=q[~s].sum(),p[~s].sum()
    for i in seq:
        if q[i]*b>=a*p[i]:
            break
        a+=q[i]
        b+=p[i]
    z=a/b
    v=z*p
    v[s]=np.maximum(v[s],q[s])
    return z,v

def independent(p,q,s):
    # Directly optimize convex coefficients on p and remembered one-hot vectors.
    a=np.column_stack([p,np.eye(len(p))[:,s]])
    k=a.shape[1]
    res=minimize(lambda x:kl(q,a@x),np.full(k,1/k),method="SLSQP",
       jac=lambda x:-a.T@(q/(a@x)),bounds=[(1e-12,1.)]+[(0.,1.)]*(k-1),
       constraints=[dict(type="eq",fun=lambda x:x.sum()-1,jac=lambda x:np.ones(k))],
       options=dict(maxiter=500,ftol=1e-13))
    v=a@res.x
    assert res.success and abs(v.sum()-1)<1e-11,res.message
    return v

def check():
    rng=np.random.default_rng(88621)
    sorted_difference=[]
    numerics=[]; errors=[]; eq=[]; sizes=[]; lower=[]
    for _ in range(128):
        d=int(rng.integers(3,10))
        p,q=rng.dirichlet(np.full(d,2.),size=2)
        s=np.zeros(d,bool)
        s[rng.choice(d,int(rng.integers(1,d)),replace=False)]=True
        z,v=project(p,q,s)
        z2,v2=pool(p,q,s)
        sorted_difference.append(float(max(abs(z2-z),np.abs(v2-v).max())))
        candidate=independent(p,q,s)
        numerics.append(abs(kl(q,candidate)-kl(q,v)))
        sizes.append(np.max(np.abs(candidate-v)))
        for _ in range(24):
            x=rng.uniform(.001,1)
            r=np.zeros_like(p)
            r[s]=rng.dirichlet(np.ones(s.sum()))
            w=x*p+(1-x)*r
            residual=kl(q,w)-kl(q,v)-kl(v,w)
            rhs=np.maximum(z*p[s]-q[s],0)@np.log(w[s]/(x*p[s]))
            assert residual>-1e-12
            errors.append(abs(residual-rhs))
            free=1-z
            if free>1e-10 and s.sum()>1:
                # Re-use the optimal memory law with a different mixture weight.
                rstar=(v-z*p)/free
                y=x*p+(1-x)*rstar
                eq.append(abs(kl(q,y)-kl(q,v)-kl(v,y)))
            lower.append(.5*(np.abs(q-w).sum()-np.abs(q-v).sum()))
    assert max(numerics)<1e-9 and max(errors+eq)<1e-12 and min(lower)>-1e-12
    assert max(sorted_difference)<1e-12
    return dict(max_sorted_difference=max(sorted_difference),optimized=len(numerics),max_kl_gap=max(numerics),max_proba_difference=max(sizes),
                pythagorean_checks=len(errors),max_residual=max(errors),equality_checks=len(eq),
                max_equality_error=max(eq),minimum_tv_slack=min(lower))

def demo():
    s=np.array([True,True,False])
    p=np.array([.30,.20,.50])
    q=np.array([.585,.065,.35])
    z,v=project(p,q,s)
    assert abs(z-83/140)<1e-12 and abs(np.abs(v-q).sum()/2-3/56)<1e-12
    gpos=kl(q,v); gneg=-kl(v,q)
    t=-gneg/(gpos-gneg)
    assert 0<t<1 and abs((t*q+(1-t)*v)@np.log(q/v))<1e-12
    return dict(native=p.tolist(),target=q.tolist(),retained=z,closest=v.tolist(),tv=3/56,
                own_law_gain=gpos,mixture_law_gain=gneg,tie_fraction=t)

def show(data):
    ink="#132f43"; gray="#506578"; teal="#027766"; blue="#315da9"; red="#ab4423"
    fig,ax=plt.subplots(1,2,figsize=(13,6.7))
    fig.subplots_adjust(left=.085,bottom=.258,right=.956,top=.715,wspace=.34)
    fig.text(.046,.898,"What does the closest copy gate give up?",size=23,color=ink,weight="bold")
    fig.text(.046,.823,"Constructed three-word example   /   One target forecast, two different possible truths",size=13,color=gray)
    for a in ax:
        a.spines[:].set_visible(False);a.grid(axis="y",color="#dae1e8")
        a.set_axisbelow(True);a.tick_params(colors=gray,length=0,pad=7)
    a,b=ax
    a.set_title("A   The nearest reachable forecast",size=15,color=ink,weight="bold",loc="left",pad=14)
    a.set_xticks(np.arange(3),["Word A","Word B","Outside"])
    for j,(key,name,c) in enumerate([("target","Free reader",teal),("closest","Closest gate",blue)]):
        for i,val in enumerate(data[key]):
            x=i+(j-.5)*.34
            a.bar(x,val*100,width=.31,color=c,label=name if i==0 else None)
            a.text(x,val*100+1.2,f"{100*val:.1f}",color=c,ha="center",size=11,weight="bold")
    a.set_ylabel("Probability (%)",color=gray);a.set_ylim(0,66)
    a.legend(loc="upper center",bbox_to_anchor=(.5,-.146),ncols=2,frameon=False)
    b.set_title("B   Which one predicts better?",size=15,color=ink,weight="bold",loc="left",pad=14)
    plus=1000*data["own_law_gain"];minus=1000*data["mixture_law_gain"]
    tau=data["tie_fraction"]
    b.axhline(0,color=gray,lw=1.4)
    b.plot([0,tau],[minus,0],color=red,lw=3)
    b.plot([tau,1],[0,plus],color=teal,lw=3)
    b.scatter([0,tau,1],[minus,0,plus],color=[red,gray,teal],s=70,zorder=5)
    b.text(.04,minus,f"{minus:+.2f}",color=red,weight="bold",size=12)
    b.text(.96,plus,f"{plus:+.2f}",color=teal,weight="bold",ha="right",size=12)
    b.text(tau-.04,3,f"Tie at {100*tau:.1f}%",color=gray,ha="right",size=11)
    b.set_xticks([0,.25,.5,.75,1],["Gate","25%","50%","75%","Reader"])
    b.set_ylabel("Reader gain (millinats per token)",color=gray)
    b.set_xlabel("Free reader’s share of the true distribution",color=gray,labelpad=14)
    b.margins(y=.15)
    fig.text(.046,.058,"The two predictions stay fixed. Only the distribution that generates the next word changes. No natural evaluation data enter this figure.",color=gray,size=11)
    fig.savefig(HERE/"projection-example.png",dpi=150);plt.close(fig)

if __name__=="__main__":
    d=dict(checks=check(),demo=demo())
    print(json.dumps(d,indent=2))
    (HERE/"projection-example.json").write_text(json.dumps(d,indent=2)+"\n")
    show(d['demo'])
