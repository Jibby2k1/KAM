"""Select a width blend using train and development captures only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

from width_geometry import FEATURES, endpoints, geometry

SEEDS = (141, 362, 584)
L2 = (0., 1e-4, 1e-3, .01, .1)
FRACTIONS = (.25, .5, 1.)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, records):
    path.write_text(json.dumps(records, sort_keys=True, indent=2)+"\n")


def checked(path, digest):
    assert sha(path) == digest, path.name
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def registry(work):
    raw = work/"sources.json"
    lock_path = work/"CAPTURE_LOCK.json"
    fit_path = work/"SCORE_LOCK.json"
    lock = json.loads(lock_path.read_text())
    rules = json.loads(fit_path.read_text())
    assert lock["sources"] == sha(raw) and rules["capture_lock"] == sha(lock_path)
    assert lock["features"] == sha(Path(__file__).with_name("width_geometry.py"))
    assert lock["contract"] == sha(work/"PROTOCOL.md")
    assert rules["fit"] == sha(Path(__file__))
    assert rules["score"] == sha(Path(__file__).with_name("score_width.py"))
    return json.loads(raw.read_text())["domains"]


def load(work, model, doc, row):
    receipt_path = work/f"receipt-{model}-{doc}.json"
    receipt = json.loads(receipt_path.read_text())
    assert receipt["lock"] == sha(work/"CAPTURE_LOCK.json") and receipt["tape"] == row["sha256"]
    tape = checked(work/f"tape-{doc}.npz", row["sha256"])
    capture = checked(work/f"prefix-{model}-{doc}.npz", receipt["prefix"])
    shape = (row["targets"],)
    assert tape["x"].shape == shape+(128,) and tape["bank"].shape == shape+(2, 24, 4)
    features, state = geometry(tape["x"], tape["bank"], capture["observed_logp"].astype(float),
                               capture["record_logp"].astype(float), capture["peak_logp"].astype(float))
    outcomes = checked(work/f"labels-{model}-{doc}.npz", receipt["labels"])
    assert outcomes["target_logp"].shape == shape and len(features) == receipt["targets"]
    np.testing.assert_array_equal(tape["y"], outcomes["y"])
    local = outcomes["target_logp"].astype(float)
    p_n, p_w = endpoints(outcomes["y"], tape["bank"], state, local)
    assert np.all(p_n>0) and np.all(p_w>0)
    new_hit = ((tape["bank"][:, 1, 12:, 0]==outcomes["y"][:, None]) &
               (tape["bank"][:, 1, 12:, 3]>0)).any(1)
    old_hit = ((tape["bank"][:, 1, :12, 0]==outcomes["y"][:, None]) &
               (tape["bank"][:, 1, :12, 3]>0)).any(1)
    return dict(x=features, pn=p_n, pw=p_w, local=local, new_hit=new_hit & ~old_hit,
                old_hit=old_hit, genre=row["genre"], capture=sha(receipt_path))


def combine(data, samples, features):
    return tuple(np.concatenate([features[k][v] if field=="x" else data[k][field][v]
                                 for k, v in samples.items()]) for field in ("x", "pn", "pw"))


def gain(a, p_n, p_w):
    return np.log((1-a)*p_w+a*p_n)-np.log(p_w)


def predict(fit, x):
    z = (x-np.array(fit["mean"]))/np.array(fit["scale"])
    theta = np.array(fit["theta"])
    return expit(theta[0]+z@theta[1:])


def logistic(train, penalty, seed):
    x, pn, pw = train
    center, scale = x.mean(0), x.std(0)
    scale[scale<1e-8] = 1.
    z = np.column_stack([np.ones(len(x)), (x-center)/scale])
    delta = pn-pw
    def objective(theta):
        a = expit(z@theta)
        p = (1-a)*pw+a*pn
        loss = -np.log(p).mean() + .5*penalty*np.dot(theta[1:],theta[1:])
        jac = -(z.T @ (delta/p*a*(1-a)))/len(p)
        jac[1:] += penalty*theta[1:]
        return loss, jac
    theta = np.random.default_rng(seed).normal(0, .05, z.shape[1])
    theta[0] -= .5
    opt = minimize(objective, theta, jac=True, method="L-BFGS-B",
                   bounds=[(-12., 12.)]*len(theta), options=dict(maxiter=220, ftol=1e-12))
    converged = bool(opt.success or np.linalg.norm(opt.jac, ord=np.inf)<1e-5)
    return dict(theta=opt.x.tolist(), mean=center.tolist(), scale=scale.tolist(),
                converged=converged, iterations=int(opt.nit))


def held_risk(dev, predictors, cutoffs=None):
    a = np.concatenate([predictors[k] for k in dev])
    g = np.concatenate([gain(predictors[k], d["pn"], d["pw"]) for k,d in dev.items()])
    if cutoffs is None:
        cutoffs = np.quantile(a, (.0,.25,.5,.75,.9,.99)).tolist()
    report = []
    for q in cutoffs:
        keep = a>=q
        report.append(dict(cutoff=q, coverage=float(keep.mean()),
                           selective_gain=float(g[keep].mean()) if keep.any() else None,
                           total_gain=float(np.where(keep, g, 0.).mean())))
    return report


def dev_gain(dev, alpha):
    rows = []
    for genre in ("books","press"):
        v = [gain(alpha[k], d["pn"], d["pw"]) for k,d in dev.items() if d["genre"]==genre]
        rows.append(np.concatenate(v).mean())
    return float(np.mean(rows))


def swap_groups(train, xs, seed):
    rng = np.random.default_rng(seed)
    result = {}
    for genre in ("books","press"):
        keys = [k for k,v in train.items() if v["genre"]==genre]
        picks = np.roll(rng.permutation(keys), 1)
        order = np.roll(picks, 1)
        result.update({k: xs[other] for k,other in zip(picks,order)})
    assert all(result[k] is not xs[k] and result[k].shape==xs[k].shape for k in train)
    return result


def sample(train, fraction, seed):
    rng = np.random.default_rng(seed)
    return {k: np.sort(rng.permutation(len(v["pn"]))[:int(fraction*len(v["pn"]))])
            for k,v in train.items()}


def fit_model(train, dev):
    xs = {k:v["x"] for k,v in train.items()}
    dev_const = lambda a: dev_gain(dev, {k:a for k in dev})
    opt = minimize_scalar(lambda a: -dev_const(a), bounds=(0.,1.), method="bounded",
                          options=dict(xatol=1e-10))
    const = max((0., 1., float(opt.x)), key=dev_const)
    grid = []
    models = {}
    for penalty in L2:
        fits = {s:logistic(combine(train,sample(train,1.,s),xs),penalty,s) for s in SEEDS}
        pred = {k:np.mean([predict(fit,d["x"]) for fit in fits.values()],axis=0) for k,d in dev.items()}
        grid.append((dev_gain(dev,pred),penalty))
        models[penalty] = fits
    best, penalty = max(grid, key=lambda a:(a[0],a[1]))
    snapshots = []
    for portion in FRACTIONS:
        fits = models[penalty] if portion==1. else {
            s:logistic(combine(train,sample(train,portion,s),xs),penalty,s) for s in SEEDS}
        pred = {k:np.mean([predict(fit,d["x"]) for fit in fits.values()],axis=0) for k,d in dev.items()}
        snapshots.append(dict(fraction=portion, fits=fits, risk=held_risk(dev,pred), dev_gain=dev_gain(dev,pred)))
    sham = {s:logistic(combine(train,sample(train,1.,s),swap_groups(train,xs,s)),penalty,s) for s in SEEDS}
    return dict(fits=models[penalty], sham=sham, dev_gain=best, grid=grid,
                penalty=penalty, constant=const, snapshots=snapshots, features=FEATURES)


def run(work,out):
    specs = registry(work)
    report = {}
    for model in ("distil","neo"):
        train = {k:load(work,model,k,v) for k,v in specs.items() if v["role"]=="train"}
        dev = {k:load(work,model,k,v) for k,v in specs.items() if v["role"]=="dev"}
        fits = fit_model(train,dev)
        fits["used_capture_receipts"] = {k:v["capture"] for k,v in {**train,**dev}.items()}
        assert all(specs[k]["role"]!="held" for k in fits["used_capture_receipts"])
        report[model] = fits
    write(out, dict(models=report, lock=sha(work/"SCORE_LOCK.json")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.work,args.out)
