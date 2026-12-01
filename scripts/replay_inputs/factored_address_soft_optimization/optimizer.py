"""Matched address concentration schedules from shared noisy copy answers."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from completion import HELD, KNOWN, design, lag, predictions

HOME = Path(__file__).resolve().parent
WIDTH = 32
D = np.arange(WIDTH, dtype=np.float64)
N = 96
STEPS = 1024
CHECKS = (0,64,384,640,896,1024)
METHODS = ("narrow","wide","warm_to_narrow")
RIDGE = 1e-5
RATE = .12
CENTER = 15.5
TRAIN_DESIGN = design(KNOWN)
TEST_DESIGN = design(HELD)


def sha(data):
    return sha256(data).hexdigest()


def probabilities(params, x, tau):
    mu = CENTER + params @ x.T
    gap = D[None,None,:] - mu[:,:,None]
    logits = -tau*gap**2
    raw = np.exp(logits-logits.max(axis=-1,keepdims=True))
    w = raw/raw.sum(axis=-1,keepdims=True)
    return mu,gap,w


def objective(params, x, f, tau):
    _,gap,w = probabilities(params,x,tau)
    mass = (f*w).sum(axis=-1)
    derivative = (2*tau*w*(f-mass[...,None])*gap).sum(axis=-1)
    g = -(derivative@x)/x.shape[0] + 2*RIDGE*params
    value = -mass.mean(axis=1) + RIDGE*(params**2).sum(axis=1)
    return value,g,mass


def schedule(name):
    if name == "narrow":
        return np.full(STEPS,.5)
    if name == "wide":
        return np.full(STEPS,.004)
    assert name == "warm_to_narrow"
    return np.repeat([.004,.02,.09,.5],[384,256,256,128])


def assess(params, truth, feature):
    center = CENTER + params@feature.T
    guess = np.rint(center).astype(np.int64).clip(0,WIDTH-1)
    _,_,weights = probabilities(params,feature,.5)
    actual = np.broadcast_to(truth,guess.shape)
    mass = np.take_along_axis(weights,actual[...,None],axis=-1)[...,0]
    report={"exact_hard_address":float((guess==actual).mean()),
            "all_addresses_exact":float((guess==actual).all(1).mean()),
            "mean_absolute_hard_address_error":float(np.mean(abs(guess-actual))),
            "mean_target_mass_at_tau_half":float(mass.mean()),
            "mean_out_of_range_before_round":float(((center<0)|(center>31)).mean())}
    return report,guess


def train(start, rates, arm):
    p=start.copy()
    first=np.zeros_like(p)
    second=first.copy()
    keep={}
    path=schedule(arm)
    for step in range(STEPS+1):
        tau=path[min(step,STEPS-1)]
        loss,grad,mass=objective(p,TRAIN_DESIGN,rates,tau)
        if step in CHECKS:
            known,_=assess(p,lag(KNOWN),TRAIN_DESIGN)
            keep[str(step)]={"loss":float(loss.mean()),"mean_answer_mass":float(mass.mean()),
                             "known":known,"mean_gradient_norm":float(np.linalg.norm(grad,axis=1).mean()),
                             "tau":float(tau),"parameter_sha256":sha(p.tobytes())}
        if step==STEPS:
            break
        age=step+1
        first=.9*first+.1*grad
        second=.999*second+.001*grad*grad
        p-=RATE*(first/(1-.9**age))/(np.sqrt(second/(1-.999**age))+1e-8)
    return p,keep


def fixture():
    rng=np.random.default_rng(913)
    q=rng.normal(0,.03,(3,11))
    x=TRAIN_DESIGN[:7]
    f=rng.uniform(size=(3,7,WIDTH))
    worst=0
    for tau in (.004,.02,.09,.5):
        _,grad,_=objective(q,x,f,tau)
        for j in range(11):
            step=np.zeros_like(q)
            step[:,j]=1e-5
            delta=(objective(q+step,x,f,tau)[0]-objective(q-step,x,f,tau)[0])/2e-5
            worst=max(worst,float(np.max(abs(delta-grad[:,j]))))
    assert worst<1e-8 and all(schedule(s).size==1024 for s in METHODS)
    assert len(KNOWN)==24 and len(HELD)==8 and np.linalg.matrix_rank(TRAIN_DESIGN)==11
    return worst


def run(out):
    preflight=fixture()
    rng=np.random.default_rng(8812103)
    context=rng.integers(0,8,(N,24,16,WIDTH),dtype=np.uint8)
    answer=np.take_along_axis(context,lag(KNOWN)[None,:,None,None],axis=-1)[...,0]
    noise=rng.random(answer.shape)<.15
    wrong=rng.integers(1,8,answer.shape,dtype=np.uint8)
    y=np.where(noise,(answer+wrong)%8,answer)
    f=(context==y[...,None]).mean(axis=-2)
    initial=np.random.default_rng(8812209).normal(0,.01,(N,11))
    fitted={a:train(initial,f,a) for a in METHODS}
    assert len({v[1]["0"]["parameter_sha256"] for v in fitted.values()})==1

    test_rng=np.random.default_rng(8812199)
    context_test=test_rng.integers(0,8,(N,8,128,WIDTH),dtype=np.uint8)
    gold=np.take_along_axis(context_test,lag(HELD)[None,:,None,None],axis=-1)[...,0]
    _,baseline=predictions(context,y)
    result={}
    decisions={}
    for a,(params,course) in fitted.items():
        known,_=assess(params,lag(KNOWN),TRAIN_DESIGN)
        test,guess=assess(params,lag(HELD),TEST_DESIGN)
        prediction=np.take_along_axis(context_test,guess[...,None,None],axis=-1)[...,0]
        test["exact_answer"]=float((prediction==gold).mean())
        decisions[a]=(guess==lag(HELD)).all(1).astype(np.int8)
        result[a]={"known":known,"test":test,"learning":course,
                   "weights_sha256":sha(params.tobytes())}
    leg=baseline["compositional_median"]
    read=np.take_along_axis(context_test,leg[...,None,None],axis=-1)[...,0]
    result["rectangle_baseline"]={"exact_address":float((leg==lag(HELD)).mean()),
                                  "all_eight_exact":float((leg==lag(HELD)).all(1).mean()),
                                  "exact_answer":float((read==gold).mean())}
    link=decisions["warm_to_narrow"]-decisions["narrow"]
    samples=np.random.default_rng(883515).integers(0,N,(8192,N))
    ci=np.quantile(link[samples].mean(-1),(.025,.975)).tolist()
    delta=float(link.mean())
    primary={"interval":ci,"delta":delta,"warm_known_floor":result["warm_to_narrow"]["known"]["exact_hard_address"]}
    primary["passes"]=delta>=.20 and ci[0]>0 and primary["warm_known_floor"]>=.75
    payload={"protocol_sha256":sha((HOME/"protocol.json").read_bytes()),"streams":N,
             "gradient_finite_difference_max_error":preflight,"arms":result,"primary":primary,
             "input_digests":{"train_context":sha(context.tobytes()),"train_observed_answer":sha(y.tobytes()),
                              "initial":sha(initial.tobytes()),"test_context":sha(context_test.tobytes())}}
    with out.open("x") as f:
        json.dump(payload,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    print(primary,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--fixture",action="store_true")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.fixture:
        print({"maximum_analytic_gradient_error":fixture()})
    else:
        run(a.output)
