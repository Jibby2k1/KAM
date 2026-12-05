"""Measure whether documented forecast-family geometry improves held density scores."""
import argparse
from collections import Counter, defaultdict
from datetime import timedelta
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/"nhc_revisions"))
from qualify import load
from pack import local, advisory

FAMILIES = {
    "GEFS": tuple(f"AP{i:02d}" for i in range(1, 31)),
    "ECMWF": tuple(f"EE{i:02d}" for i in range(1, 51)),
    "UKMET": tuple(f"UE{i:02d}" for i in range(1, 45)),
}
ROLES = {"fit": {2019,2020,2021,2022}, "dev": {2023}, "held": {2024,2025}}
PAIRS = tuple(combinations(sorted(FAMILIES), 2))
MEMBERS = 4
TIME = timedelta(hours=24)
EYE = np.eye(2)
GOF_80 = -2*np.log(.20)


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def hashes(root):
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob("[ab]*.dat.gz"))}


def key(*parts):
    return sha256(":".join(map(str, parts)).encode()).digest()


def gather(a_path, include_truth):
    storm = a_path.name[1:9]
    all_members = {code for values in FAMILIES.values() for code in values}
    a, _ = load(a_path, all_members | {"OFCL","OFCO"}, {0,24})
    b = (load(a_path.with_name("b"+a_path.name[1:]), {"BEST"}, {0}, tropical_only=True)[0]
         if include_truth else {})
    codes_to_group = {code:group for group,codes in FAMILIES.items() for code in codes}
    forecasts = defaultdict(lambda: defaultdict(list))
    for (cycle, code, tau), p in a.items():
        if tau==24 and cycle.hour in (0,12) and code in codes_to_group:
            forecasts[cycle][codes_to_group[code]].append((code,p))
    for cycle, by_family in sorted(forecasts.items()):
        center = advisory(a,cycle)
        truth = b.get((cycle+TIME,"BEST",0))
        if center is None or (include_truth and truth is None):
            continue
        groups = {}
        for group,members in by_family.items():
            ordered = sorted(members,key=lambda row:key(storm,cycle,group,row[0]))
            coords = list(dict.fromkeys(loc for _,loc in ordered))
            if len(coords)>=MEMBERS:
                groups[group] = np.stack([local(c,center)*100 for c in coords[:MEMBERS]])
        if len(groups)==len(FAMILIES):
            yield storm, cycle.isoformat(), groups, (local(truth,center)*100 if include_truth else None)


def collect(root, role, include_truth):
    years = ROLES[role]
    for p in sorted(root.glob("a*.dat.gz")):
        if int(p.name[5:9]) in years:
            yield from gather(p, include_truth)


def audit(root):
    reports = {}
    for role in ROLES:
        rows = list(collect(root,role,False))
        storms = {item[0] for item in rows}
        reports[role] = dict(cycles=len(rows), storms=len(storms),
                             basins=Counter(s[:2] for s in storms))
    return reports


def cov_parts(left,right):
    groups = np.stack((left,right))
    combined = np.concatenate((left,right))
    group_means = groups.mean(1)
    mean = group_means.mean(0)
    centered = groups-group_means[:,None,:]
    delta = group_means-mean
    within = np.einsum("gmi,gmj->ij",centered,centered)/len(combined)
    between = delta.T@delta/len(group_means)
    deviations = combined-mean
    np.testing.assert_allclose(within+between, (deviations.T@deviations)/len(combined), rtol=1e-12, atol=1e-9)
    return mean, within, between


def prepare(items,pair):
    parts = []
    for s,cycle,groups,truth in items:
        left,right = (groups[g] for g in pair)
        mean,w,b = cov_parts(left,right)
        combined = np.concatenate((left,right))
        ix = sorted(range(len(combined)), key=lambda k:key("label-permutation",s,cycle,pair,k))
        _,sw,sb = cov_parts(combined[ix[:MEMBERS]],combined[ix[MEMBERS:]])
        np.testing.assert_allclose(w+b,sw+sb,rtol=1e-12,atol=1e-9)
        parts.append((s,truth-mean,w,b,sw,sb))
    storms,e,w,b,sw,sb = map(np.asarray,zip(*parts))
    _,inv,count = np.unique(storms,return_inverse=True,return_counts=True)
    weights=1/(len(count)*count[inv])
    return storms,e,w,b,sw,sb,weights


def evaluate(params, kind, data, exchange=False):
    _,e,w,b,sw,sb,_ = data
    if exchange:
        w,b=sw,sb
    total = w+b
    coef = np.exp(params)
    cov = np.broadcast_to(coef[0]*EYE,total.shape).copy()
    if kind=="joint":
        cov += coef[1]*w+coef[2]*b
    elif kind=="pooled":
        cov += coef[1]*total
    elif kind=="pooled_context":
        spread = np.trace(total,axis1=1,axis2=2)/2
        cov += (coef[1]+coef[2]*spread[:,None,None]/2500)*total
    xx,yy,xy = cov[:,0,0],cov[:,1,1],cov[:,0,1]
    det = xx*yy-xy*xy
    d2 = (yy*e[:,0]**2+xx*e[:,1]**2-2*xy*e[:,0]*e[:,1])/det
    return np.log(2*np.pi)+.5*(np.log(det)+d2), (d2<=GOF_80).astype(float)


KINDS = {"isotropic":1,"pooled":2,"pooled_context":3,"joint":3}


def fit(root):
    fit_rows, dev_rows = list(collect(root,"fit",True)), list(collect(root,"dev",True))
    report={}; setting=sha256(Path(__file__).read_bytes()).hexdigest()
    for pair in PAIRS:
        data,dev = prepare(fit_rows,pair),prepare(dev_rows,pair)
        scores = {}
        for kind,n in KINDS.items():
            def objective(t):
                return float(evaluate(t,kind,data)[0] @ data[-1])
            x0 = np.array([np.log(2500.),0.,-2.][:n])
            best = minimize(objective,x0,method="L-BFGS-B",
                            bounds=[(np.log(16.),np.log(1e5))]+[(-8.,5.)]*(n-1),
                            options=dict(ftol=1e-13,gtol=1e-7,maxiter=300))
            if not best.success:
                raise RuntimeError(best.message)
            scores[kind] = dict(params=best.x.tolist(), fit_nll=best.fun,
                                dev_nll=float(evaluate(best.x,kind,dev)[0] @ dev[-1]))
        scores["selected_control"] = min((m for m in KINDS if m!="joint"),key=lambda k:scores[k]["dev_nll"])
        report["+".join(pair)] = scores
    return dict(setting=setting,source=hashes(root),models=report,
                fit_cases=len(fit_rows),dev_cases=len(dev_rows))


def cluster(values, storms):
    names=np.unique(storms)
    stats=np.array([values[storms==name].mean() for name in names])
    rng=np.random.default_rng(159773)
    subsets = [stats[np.char.startswith(names,b)] for b in ("al","ep")]
    subs = [a[rng.integers(len(a),size=(20000,len(a)))].sum(1) for a in subsets if len(a)]
    ci=np.quantile(sum(subs)/len(names),[.025,.975]).tolist()
    return dict(mean=float(stats.mean()), ci=ci, storms=len(names),
                basins={b:float(a.mean()) for b,a in zip(("al","ep"),subsets) if len(a)})


def held(root, receipt):
    assert receipt["setting"] == sha256(Path(__file__).read_bytes()).hexdigest()
    assert receipt["source"] == hashes(root)
    rows=list(collect(root,"held",True))
    spool=defaultdict(list)
    folds={}
    for fit_pair in PAIRS:
        model=receipt["models"]["+".join(fit_pair)]
        control=model["selected_control"]
        details=[]
        for pair in PAIRS:
            if pair==fit_pair:
                continue
            d=prepare(rows,pair)
            j,jc=evaluate(model["joint"]["params"],"joint",d)
            ex,_=evaluate(model["joint"]["params"],"joint",d,True)
            b,bc=evaluate(model[control]["params"],control,d)
            np.testing.assert_allclose(b,evaluate(model[control]["params"],control,d,True)[0],atol=1e-10)
            spool["storms"].append(d[0])
            for name,value in [("gain",b-j),("exchange",ex-j),("joint_nll",j),
                               ("control_nll",b),("joint_cover",jc),("control_cover",bc)]:
                spool[name].append(value)
            details.append(dict(held_pair=list(pair),control=control,gain=cluster(b-j,d[0]),
                                exchange=cluster(ex-j,d[0])))
        folds["+".join(fit_pair)]=details
    scores={}
    storms=np.concatenate(spool.pop("storms"))
    for n,values in spool.items():
        scores[n]=cluster(np.concatenate(values),storms)
    primary=scores["gain"]
    return dict(scores=scores,folds=folds,held_cases=len(rows),
                qualifies=primary["mean"]>.02 and primary["ci"][0]>0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("audit","fit","held"))
    cli.add_argument("archive",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--receipt",type=Path)
    args=cli.parse_args()
    if args.phase=="audit":
        value=audit(args.archive)
    elif args.phase=="fit":
        value=fit(args.archive)
    else:
        assert args.receipt
        value=held(args.archive,json.loads(args.receipt.read_text()))
    write(args.output,value)
