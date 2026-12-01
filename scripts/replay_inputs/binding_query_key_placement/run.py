"""Hold the target function fixed while moving independent cues between query and key."""
from argparse import ArgumentParser
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


LANES = ("query", "split", "key")
ARMS = {"affine": (False, False), "silu_query": (True, False),
        "silu_key": (False, True), "silu_both": (True, True)}
SIGNS = np.array(list(itertools.product((-1, 1), repeat=2)))
IDENTITIES = np.array([-1, 1])


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fixed_axes(seed, width):
    generator = np.random.default_rng(seed + 523)
    return [np.linalg.qr(generator.normal(size=(width, width)))[0] for _ in range(2)]


def coefficients(seed, block, groups, noise, width):
    generator = np.random.default_rng(seed * 100 + block)
    return [generator.normal(scale=noise / np.sqrt(width-3), size=(groups, width-3))
            for _ in range(2)]


def panel(axes, features, lane):
    query_axes, key_axes = axes
    q_noise, k_noise = features
    width = query_axes.shape[0]
    count = len(q_noise)
    base_query = query_axes[:,2] + q_noise @ query_axes[:,3:].T
    base_key = k_noise @ key_axes[:,3:].T
    q = np.broadcast_to(base_query[:,None,:], (count, 4, width)).copy()
    k = np.broadcast_to(base_key[:,None,None,:], (count, 4, 2, width)).copy()
    u,v = SIGNS.T
    if lane in ("query", "split"):
        q += u[None,:,None] * query_axes[:,0]
    if lane == "query":
        q += v[None,:,None] * query_axes[:,1]
        k += IDENTITIES[None,None,:,None] * key_axes[:,0]
    else:
        k += v[None,:,None,None] * IDENTITIES[None,None,:,None] * key_axes[:,0]
    if lane == "key":
        k += u[None,:,None,None] * key_axes[:,1]
    y = u * v
    if lane == "query":
        ideal = ((q @ query_axes[:,0]) * (q @ query_axes[:,1]))[:,:,None] * (k @ key_axes[:,0])
    elif lane == "split":
        ideal = (q @ query_axes[:,0])[:,:,None] * (k @ key_axes[:,0])
    else:
        ideal = (q @ query_axes[:,2])[:,:,None] * (k @ key_axes[:,1]) * (k @ key_axes[:,0])
    assert np.max(np.abs((ideal[:,:,1]-ideal[:,:,0])*y - 2)) < 1e-10
    return tuple(torch.from_numpy(x) for x in (q,k,np.broadcast_to(y,(count,4)).copy()))


class Reader(nn.Module):
    def __init__(self, width, hidden, nonlinear, cosine, seed):
        super().__init__()
        self.nonlinear = nonlinear
        self.cosine = cosine
        self.width = width
        torch.manual_seed(seed)
        self.ins = nn.ModuleList(nn.Linear(width, hidden) for _ in range(2))
        self.outs = nn.ModuleList(nn.Linear(hidden, width) for _ in range(2))
        for module in self.outs:
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)

    def transform(self, z, branch):
        hidden = self.ins[branch](z)
        if self.nonlinear[branch]:
            hidden = 2*F.silu(hidden)
        y = z + self.outs[branch](hidden)
        return F.normalize(y, dim=-1) if self.cosine else y

    def forward(self, q, k):
        q = self.transform(q, 0)
        k = self.transform(k, 1)
        scale = 5.0 if self.cosine else 1/math.sqrt(self.width)
        return scale * (q.unsqueeze(-2)*k).sum(-1)


@torch.no_grad()
def check_metrics(model, views):
    q,k,y = views
    values = model(q,k)
    swapped = model(q,k.flip(-2))
    assert torch.max(torch.abs(values-swapped.flip(-1))).item() < 1e-10
    margins = y * (values[...,1]-values[...,0])
    contrast = margins.mean(-1)
    return {
        "nll": F.softplus(-margins).mean().item(),
        "views_correct": int((margins>1e-9).sum()),
        "strict_quartets": int((margins>1e-9).all(-1).sum()),
        "groups": len(q),
        "contrast_mean": contrast.mean().item(),
        "contrast_max_abs": contrast.abs().max().item(),
        "bit_correct_per_group": (margins>1e-9).all(-1).int().tolist(),
    }


def state_digest(state):
    h = sha256()
    for key,value in state.items():
        h.update(key.encode())
        h.update(value.detach().numpy().tobytes())
    return h.hexdigest()


def fit(plan, seed, lane, name, cosine, fit_views, dev_views, init_pin):
    model = Reader(plan["feature_width"],plan["head_width"],ARMS[name],cosine,seed+211)
    assert state_digest(model.state_dict()) == init_pin
    opt = torch.optim.AdamW(model.parameters(), lr=plan["learning_rate"],
                            weight_decay=plan["weight_decay"], foreach=False)
    generator = torch.Generator().manual_seed(seed + 1409)
    train_time = 0.0
    interim = []
    best,best_key = None,None
    for epoch in range(1,plan["epochs"]+1):
        perm = torch.randperm(plan["fit_groups"],generator=generator)
        start=perf_counter()
        for indices in perm.split(plan["quartets_per_batch"]):
            q,k,y = (value[indices] for value in fit_views)
            scores = model(q,k)
            margin = y * (scores[...,1]-scores[...,0])
            loss = F.softplus(-margin).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        train_time += perf_counter()-start
        if epoch in plan["epochs_for_selection"]:
            dev=check_metrics(model,dev_views)
            dev.pop("bit_correct_per_group")
            interim.append({"epoch":epoch,"development":dev})
            key=(-dev["strict_quartets"], dev["nll"], epoch)
            if best_key is None or key < best_key:
                best_key=key
                best={key:value.detach().clone() for key,value in model.state_dict().items()}
    model.load_state_dict(best)
    on_fit=check_metrics(model,fit_views)
    on_fit.pop("bit_correct_per_group")
    fit_record=dict(seed=seed,lane=lane,head=name,cosine=cosine,
                    state_sha256=state_digest(best),selected_epoch=best_key[2],
                    parameters=sum(parameter.numel() for parameter in model.parameters()),
                    trajectory=interim,fit=on_fit)
    return model,fit_record,train_time


def phase_fit(plan, paths):
    models=[]
    records=[]
    timing=[]
    width=plan["feature_width"]
    for seed in plan["seeds"]:
        axes=fixed_axes(seed,width)
        fitting=coefficients(seed,1,plan["fit_groups"],plan["fit_noise"],width)
        development=coefficients(seed,2,plan["dev_groups"],plan["dev_noise"],width)
        assert not any(np.array_equal(a,b[:len(a)]) for a,b in zip(development,fitting))
        init_pin=state_digest(Reader(width,plan["head_width"],ARMS["affine"],False,seed+211).state_dict())
        for lane in LANES:
            fit_views,dev_views=panel(axes,fitting,lane),panel(axes,development,lane)
            for cosine in (False,True):
                for head in ARMS:
                    model,record,train_time=fit(plan, seed,lane,head,cosine,fit_views,dev_views,init_pin)
                    records.append(record)
                    models.append(model)
                    timing.append(train_time)
    with paths["seal"].open("x") as file:
        file.write(json.dumps(records,sort_keys=True,indent=2)+"\n")
    assert all(record["state_sha256"]==state_digest(model.state_dict())
               for record,model in zip(records,models))
    return models,records,timing


def phase_score(plan, models, paths):
    records=json.loads(paths["seal"].read_bytes())
    width=plan["feature_width"]
    all_test=[]
    for record,model in zip(records,models):
        seed=record["seed"]
        assert state_digest(model.state_dict())==record["state_sha256"]
        axes=fixed_axes(seed,width)
        scope={name:record[name] for name in ("seed","lane","head","cosine")}
        for noise in plan["test_noise"]:
            # Both difficulty settings use the same held-out nuisance coordinates.
            sample=coefficients(seed,3,plan["sealed_groups"],noise,width)
            views=panel(axes,sample,record["lane"])
            metrics=check_metrics(model,views)
            if not record["cosine"]:
                lane,head=record["lane"],record["head"]
                ceiling=(lane=="query" and head in ("affine","silu_key")
                         or lane=="key" and head in ("affine","silu_query"))
                if ceiling:
                    assert metrics["strict_quartets"]==0
                    assert metrics["contrast_max_abs"]<1e-9
            all_test.append(dict(**scope,noise=noise,metrics=metrics))
    return all_test


def summarize(plan, results):
    groups=[]
    for lane,arm,cos,noise in itertools.product(LANES,ARMS,(False,True),plan["test_noise"]):
        rows=[row for row in results if (row["lane"],row["head"],row["cosine"],row["noise"])==(lane,arm,cos,noise)]
        groups.append(dict(lane=lane,head=arm,cosine=cos,noise=noise,
                           strict_by_seed=[row["metrics"]["strict_quartets"] / plan["sealed_groups"] for row in rows],
                           median_nll=median(row["metrics"]["nll"] for row in rows)))
    primary=[]
    for lane,head,med,individual in (("split","affine",.95,.95),("query","silu_query",.90,.80),("key","silu_key",.90,.80)):
        vals=next(row["strict_by_seed"] for row in groups if row["lane"]==lane and row["head"]==head
                  and not row["cosine"] and row["noise"]==plan["test_noise"][0])
        primary.append(dict(lane=lane,head=head,passed=median(vals)>=med and sum(x>=individual for x in vals)>=5))
    return groups,primary


def main(out, seal):
    work=Path(__file__).resolve().parent
    protocol=work/"protocol.json"
    lock=work/"lock.json"
    pins=json.loads(lock.read_bytes())
    assert pins["plan_sha256"]==digest(protocol) and pins["code_sha256"]==digest(Path(__file__))
    plan=json.loads(protocol.read_bytes())
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    models,records,timings=phase_fit(plan,{"seal":seal})
    results=phase_score(plan,models,{"seal":seal})
    groups,primary=summarize(plan,results)
    payload=dict(lock_sha256=digest(lock),selection_sha256=digest(seal),
                 test_groups=groups,primary=primary,per_run_test=results,training_times_s=timings)
    with out.open("x") as handle:
        handle.write(json.dumps(payload,indent=2,sort_keys=True)+"\n")
    print(json.dumps(dict(primary=primary,results=groups),sort_keys=True))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("selection",type=Path)
    args=parser.parse_args()
    main(args.output,args.selection)
