"""Check recovery of a known prefix-dependent width under ordinary log loss."""
import numpy as np

from fit_width import logistic, predict
from scipy.special import expit


def synth(seed, size, informative):
    rng=np.random.default_rng(seed)
    x=rng.uniform(-2,2,(size,1))
    true_alpha=expit(-.4+2.7*x[:,0]) if informative else np.zeros(size)
    p=(1-true_alpha)*.15+true_alpha*.91
    y=rng.random(size)<p
    pn=np.where(y,.91,.09)
    pw=np.where(y,.15,.85)
    return x,pn,pw,p,true_alpha


def test(informative):
    fit=logistic(synth(584,100000,informative)[:3], .0001, 141)
    x,_,_,truth,alpha=synth(362,50000,informative)
    pred=predict(fit,x)
    error=np.mean(np.abs(pred-alpha))
    probs=(1-pred)*.15+pred*.91
    wide_nll=-np.mean(truth*np.log(.15)+(1-truth)*np.log(.85))
    learned_nll=-np.mean(truth*np.log(probs)+(1-truth)*np.log(1-probs))
    assert fit["converged"] and error<.012
    if informative:
        assert wide_nll-learned_nll>.2
    else:
        assert wide_nll-learned_nll<1e-10
    print("conditional" if informative else "wide-only", f"alpha MAE {error:.5g}; expected held gain {wide_nll-learned_nll:.6g}")


if __name__=="__main__":
    test(True)
    test(False)
