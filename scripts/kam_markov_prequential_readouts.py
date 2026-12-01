#!/usr/bin/env python3
"""Compare matched-observation ridge and gradient updates on fresh Markov episodes."""

import argparse
from hashlib import sha256
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest
from kam.data import markov_switching
from kam.data.markov_switching import count_predictive, draw
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld12-prequential-onehot-readouts-v1"
N = 8
WIDTH = 192
ALPHA = .5
RETAINED = .25
COHORTS = {
    "development": (184037, 512, .5, 45, 110),
    "test": (184081, 1024, .5, 45, 110),
    "ood": (184093, 1024, .1, 72, 150),
}
STEPS = (.03, .06, .12, .25, .50, .75)
DECAYS = (.85, .90, .95, .97, .99, .995)


def episode(split):
    seed,n,alpha,lo,hi = COHORTS[split]
    return draw(seed,n,WIDTH,N,alpha,tuple(range(lo,hi+1)),RETAINED)


def identity(data):
    return {"episode_hashes":data.identities(),
            "symbols_sha256":sha256(data.symbols.astype("<i8").tobytes()).hexdigest()}


def predict(tokens, arm, setting=None):
    batch, width = tokens.shape
    rows = np.arange(batch)
    out = np.empty((batch,width,N))
    if arm == "discounted-ridge":
        counts = np.zeros((batch,N,N))
    else:
        W = np.full((batch,N,N), 1./N)
    if arm == "dense-rls":
        inverse = np.broadcast_to(np.eye(N)/(ALPHA*N),(batch,N,N)).copy()
    if arm == "diagonal-rls":
        mass = np.full((batch,N), ALPHA*N)
    eye = np.eye(N)
    for t, current in enumerate(tokens.T):
        if arm == "discounted-ridge":
            record = counts[rows,current]+ALPHA
            out[:,t] = record/record.sum(axis=-1,keepdims=True)
        else:
            out[:,t] = W[rows,current]
        if t+1 == width:
            break
        successor = tokens[:,t+1]
        if arm == "discounted-ridge":
            counts *= setting
            counts[rows,current,successor] += 1
            continue
        err = eye[successor]-W[rows,current]
        if arm == "dense-rls":
            column = inverse[rows,:,current].copy()
            gain = column/(1.+column[rows,current,None])
            W += gain[:,:,None]*err[:,None,:]
            inverse -= gain[:,:,None]*column[:,None,:]
        elif arm == "diagonal-rls":
            mass[rows,current] += 1
            W[rows,current] += err/mass[rows,current,None]
        else:
            assert arm == "constant-step"
            # For a unit one-hot feature, the NLMS denominator is exactly one.
            W[rows,current] += setting*err
    state_arrays = {"dense-rls":2*N*N,"diagonal-rls":N*N+N,
                    "constant-step":N*N,"discounted-ridge":N*N}
    return out, 8*state_arrays[arm]


def risks(data, p):
    assert np.isfinite(p).all() and p.min() > 0.
    assert np.allclose(p.sum(-1),1.,rtol=0.,atol=1e-13)
    true = data.active_probabilities()
    q = np.log(p)
    exact = -(true*q).sum(-1)
    sample = -np.take_along_axis(q,data.symbols[:,1:,None],axis=-1).squeeze(-1)
    changed = np.flatnonzero(data.switch_step>=0)
    keep = np.flatnonzero(data.switch_step<0)
    after = data.switch_step[changed,None]+np.arange(16)
    return {"post_switch_16_expected": exact[changed[:,None],after].mean(1),
            "steady_retained_expected": exact[keep,-64:].mean(1),
            "all_expected":exact.mean(1),"all_sampled":sample.mean(1)}


def freeze(work):
    data = {split:episode(split) for split in COHORTS}
    pins = {split:identity(panel) for split,panel in data.items()}
    all_ids = [x for spec in pins.values() for x in spec["episode_hashes"]]
    assert len(all_ids) == len(set(all_ids))
    dev = data["development"]
    x = dev.symbols[:,:-1]
    selection = {}
    for arm,grid in (("constant-step",STEPS),("discounted-ridge",DECAYS)):
        settings = {}
        for val in grid:
            p,_ = predict(x,arm,val)
            score = risks(dev,p)
            settings[val] = float(.5*(score["post_switch_16_expected"].mean()+
                                      score["steady_retained_expected"].mean()))
        selection[arm] = {"risks":settings,"chosen":min(grid,key=settings.__getitem__)}
    work.mkdir(parents=True,exist_ok=True)
    write_json(work/"ld-prequential-readouts-manifest.json",{
        "protocol":PROTOCOL,"source_sha256":digest(Path(__file__)),
        "generator_sha256":digest(Path(markov_switching.__file__)),
        "specification":COHORTS,"cohorts":pins,"selection":selection,
        "analysis":"paired episode bootstrap 10000; practical expected NLL gain 0.01 with retained loss <= 0.01",
        "ridge_penalty":ALPHA*N,"visible_source_state_before_predict_then_update":True,
    })


def bootstrap(diff,rng):
    n = len(diff)
    sampled = [diff[rng.integers(n,size=(500,n))].mean(axis=1) for _ in range(20)]
    return {"delta":float(diff.mean()),"ci95":np.quantile(np.concatenate(sampled),[.025,.975]).tolist()}


def evaluate(work,output):
    manifest = work/"ld-prequential-readouts-manifest.json"
    lock = read(manifest)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == digest(Path(__file__))
    assert lock["generator_sha256"] == digest(Path(markov_switching.__file__))
    arms = ["dense-rls","diagonal-rls","constant-step","discounted-ridge"]
    random = np.random.default_rng(184117)
    results = {}
    for split in ("test","ood"):
        data = episode(split)
        p = identity(data)
        assert list(p["episode_hashes"]) == lock["cohorts"][split]["episode_hashes"]
        assert p["symbols_sha256"] == lock["cohorts"][split]["symbols_sha256"]
        x = data.symbols[:,:-1]
        sample = x[:64].copy()
        sample[:,60:] = (sample[:,60:]+1)%N
        timings = {arm:[] for arm in arms}
        scores, pred, sizes = {}, {}, {}
        for _ in range(5):
            for arm in random.permutation(arms):
                val = lock["selection"].get(arm,{}).get("chosen")
                start = perf_counter()
                pred[arm],sizes[arm] = predict(x,arm,val)
                timings[arm].append(perf_counter()-start)
        expected = count_predictive(x,N,ALPHA)
        discounted = count_predictive(x,N,ALPHA,discount=lock["selection"]["discounted-ridge"]["chosen"])
        errors = {arm: float(np.max(np.abs(pred[arm]-expected))) for arm in arms[:2]}
        errors["discount_reference"] = float(np.max(np.abs(pred["discounted-ridge"]-discounted)))
        assert max(errors.values()) < 2e-14
        for arm in arms:
            altered,_ = predict(sample,arm,lock["selection"].get(arm,{}).get("chosen"))
            assert np.array_equal(altered[:,:60],pred[arm][:64,:60])
            scores[arm] = risks(data,pred[arm])
        ref = scores["diagonal-rls"]
        estimates = {arm: {name:float(values.mean()) for name,values in risk.items()}
                     for arm,risk in scores.items()}
        outcomes = {}
        for arm in arms[2:]:
            pairs = {name:bootstrap(scores[arm][name]-old,random) for name,old in ref.items()}
            after,retained = pairs["post_switch_16_expected"],pairs["steady_retained_expected"]
            outcomes[arm] = {"paired_minus_diagonal_rls":pairs,
                             "gate":after["delta"]<=-.01 and after["ci95"][1]<0. and retained["ci95"][1]<=.01}
        results[split] = {"episodes":len(data.symbols),"unchanged":int((data.switch_step<0).sum()),
                          "means":estimates,"probability_parity_errors":errors,"comparisons":outcomes,
                          "median_seconds":{arm:median(values) for arm,values in timings.items()},
                          "method_state_bytes_per_episode":sizes}
    write_json(output,{"protocol":PROTOCOL,"manifest_sha256":digest(manifest),
                       "numpy_version":np.__version__,"platform":platform.platform(),
                       "all_suffix_counterfactuals_passed":True,"results":results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","evaluate"))
    parser.add_argument("work",type=Path)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze(args.work)
    else:
        evaluate(args.work,args.output)
