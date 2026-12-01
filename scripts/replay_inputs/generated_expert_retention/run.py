#!/usr/bin/env python3
"""Causal generated replay for retained values and learned routes."""

import argparse
import copy
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.func import functional_call
from torch.nn import functional as nnf


PLAN_SHA = "aefce00d8e7e02d665d49ab7f7aab7952d2b2703fe9eae234b451f9e999fd307"
TRAJECTORIES = ("all_learn", "values_only", "routes_only", "zero_current_gradient")


def digest(data):
    return sha256(data).hexdigest()


def sha(path):
    return digest(path.read_bytes())


def write(path, result):
    with path.open("x") as output:
        output.write(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")


def make_generator(config, seed, stream):
    return np.random.default_rng(np.random.SeedSequence([config["entropy_prefix"], seed, config["stream_ids"][stream]]))


def array_digest(*arrays):
    out = sha256()
    for array in arrays:
        value = np.asarray(array, dtype=array.dtype.newbyteorder("<"), order="C")
        out.update(json.dumps([value.shape, value.dtype.str], separators=(",", ":")).encode())
        out.update(value.tobytes())
    return out.hexdigest()


def make_panels(plan, seed):
    config = plan["generator"]
    topics, classes, width, supports, top_k = (config[key] for key in ("topics", "classes", "query_width", "supports", "top_k"))
    n = config["batch_size"]
    world = make_generator(config, seed, "world")
    old_labels = world.permutation(classes).astype(np.int64)
    new_labels = np.roll(old_labels, int(world.integers(1, classes)))
    assert np.all(old_labels != new_labels)
    init = make_generator(config, seed, "initial_parameters")
    keys = init.normal(0, .16, (supports, width))
    keys[np.arange(supports), (np.arange(supports) // top_k) % topics] += 1.4
    keys[:, topics] += np.where(np.arange(supports) < supports//2, .35, -.35)
    values = init.normal(0, .03, (supports, classes))
    commitments = {"world": array_digest(old_labels, new_labels), "initial_parameters": array_digest(keys, values)}
    panels = {}
    for stream in ("old_train", "new_train", "old_test", "new_test"):
        old, train = stream.startswith("old"), stream.endswith("train")
        draws = config["old_updates" if old else "new_updates"] if train else 1
        batch = n if train else config["test_rows_per_regime"]
        assert batch % topics == 0
        rng = make_generator(config, seed, stream)
        task = np.stack([rng.permutation(np.tile(np.arange(topics, dtype=np.int64), batch//topics)) for _ in range(draws)])
        query = np.zeros((draws, batch, width), dtype=np.float64)
        query[..., :topics] = np.eye(topics)[task]
        query[..., topics] = 1.0 if old else .25
        query[...,topics+1:] = rng.normal(0, .25, (draws,batch,width-topics-1))
        answers = (old_labels if old else new_labels)[task]
        if not train:
            query, answers = query[0], answers[0]
        commitments[stream] = array_digest(query, answers)
        panels[stream] = torch.from_numpy(query), torch.from_numpy(answers)
    return (torch.from_numpy(keys), torch.from_numpy(values)), panels, commitments


def package_types(repo, plan):
    for name, expected in plan["source_sha256"].items():
        assert sha(repo / name) == expected
    sys.path.insert(0, str(repo))
    from kam.memory import experts, interface, routers

    for item in (experts, interface, routers):
        assert Path(item.__file__).resolve().is_relative_to(repo)
    return experts.VectorExperts, routers.ExactTopKRouter, interface.RouteResult


class Bank(nn.Module):
    def __init__(self, init, mode, plan, types):
        super().__init__()
        vector, router, _ = types
        keys, values = init
        self.keys = nn.Parameter(keys.detach().clone())
        self.expert = vector(*values.shape).double()
        with torch.no_grad():
            self.expert.values.copy_(values)
        self.width = plan["generator"]["top_k"] if mode == "native" else values.shape[0]
        self.temp = plan["routing_temperature"]
        self.router = router(top_k=self.width, metric="dot", temperature=self.temp, validate_generated_indices=True)

    def forward(self, x):
        r = self.router(x, self.keys)
        return self.expert(x, r), r


def optimizer(model, plan, *, fixed=False):
    opt = plan["optimizer"]
    assert opt["name"] == "AdamW"
    groups = [{"params": [model.expert.values], "lr": opt["value_lr"]}]
    if not fixed:
        groups.insert(0, {"params": [model.keys], "lr": opt["key_lr"]})
    return torch.optim.AdamW(groups, betas=tuple(opt["betas"]), eps=opt["eps"],
                             weight_decay=opt["weight_decay"], foreach=opt["foreach"])


def loss(logits, target):
    return nnf.cross_entropy(logits, target)


def scores(logits, labels):
    return {"nll": float(loss(logits, labels)), "accuracy": float((logits.argmax(dim=1) == labels).double().mean())}


@torch.no_grad()
def measure(model, panels):
    return {tag: scores(model(panel[0])[0], panel[1]) for tag,panel in panels.items() if tag.endswith("_test")}


def train_old(model, opt, panels):
    for x, y in zip(*panels["old_train"], strict=True):
        opt.zero_grad(set_to_none=True)
        loss(model(x)[0], y).backward()
        opt.step()


def continue_fit(old, old_opt, mode, init, kind, panels, plan, types):
    model = Bank(init, mode, plan, types)
    model.load_state_dict(old.state_dict())
    opt = optimizer(model, plan)
    opt.load_state_dict(copy.deepcopy(old_opt.state_dict()))
    assert measure(model, panels) == measure(old, panels)
    model.keys.requires_grad_(kind != "values_only")
    model.expert.values.requires_grad_(kind != "routes_only")
    path = {"0": measure(model, panels)}
    visits = torch.zeros(model.expert.values.shape[0], dtype=torch.long)
    budget = 0
    for step, (x,y) in enumerate(zip(*panels["new_train"], strict=True), 1):
        opt.zero_grad(set_to_none=True)
        if kind == "zero_current_gradient":
            for p in model.parameters():
                p.grad = torch.zeros_like(p)
        else:
            logits, route = model(x)
            visits += torch.bincount(route.indices.flatten(), minlength=len(visits))
            loss(logits,y).backward()
        budget += len(y)
        opt.step()
        if step in plan["new_measure_steps"]:
            path[str(step)] = measure(model, panels)
    assert set(path) == {str(step) for step in plan["new_measure_steps"]}
    if kind == "values_only":
        assert torch.equal(model.keys, old.keys)
    if kind == "routes_only":
        assert torch.equal(model.expert.values, old.expert.values)
    assert sum(visits.tolist()) == (0 if kind == "zero_current_gradient" else budget*model.width)
    return model, path, visits, budget


def transform(expert, vectors, x, route):
    return functional_call(expert, {"values": vectors}, (x, route))


@torch.no_grad()
def crossed(old, final, visits, panels, types):
    _, _, Route = types
    x, y = panels["old_test"]
    r0, r1 = old.router(x, old.keys), final.router(x, final.keys)
    V0, V1 = old.expert.values, final.expert.values
    a = [[transform(final.expert, v, x, r) for v in (V0,V1)] for r in (r0,r1)]
    assert torch.equal(a[0][0], old(x)[0]) and torch.equal(a[1][1], final(x)[0])
    nll = [[float(loss(logits,y)) for logits in row] for row in a]
    L00,L01 = nll[0]
    L10,L11 = nll[1]
    v = ((L01-L00) + (L11-L10))/2
    r = ((L10-L00) + (L11-L01))/2
    net = L11 - L00
    assert abs(r+v-net) < 1e-12
    new_scores_on_old_ids = (x @ final.keys.T).gather(-1,r0.indices)
    fixed = Route(r0.indices, torch.softmax(new_scores_on_old_ids/final.temp, dim=-1), new_scores_on_old_ids, V0.shape[0])
    fixed.validate(tokens=len(x), top_k=old.width)
    fixed_loss = float(loss(transform(final.expert,V1,x,fixed),y))
    scores0 = (x @ old.keys.T).gather(-1, r0.indices)
    reference_r = Route(r0.indices, torch.softmax(scores0/old.temp, dim=-1), scores0, V0.shape[0])
    assert torch.equal(transform(old.expert,V0,x,reference_r), a[0][0])
    mass0, mass1 = (torch.zeros((len(x),len(V0)), dtype=x.dtype).scatter(1,route.indices,route.weights) for route in (r0,r1))
    membership_change = (r0.indices.sort(-1).values != r1.indices.sort(-1).values).any(dim=-1)
    reordered = (r0.indices != r1.indices).any(dim=-1)
    move = torch.linalg.vector_norm(V1-V0, dim=-1)
    old_used = torch.bincount(r0.indices.flatten(), minlength=len(V0)) > 0
    new_used = visits > 0
    shares = {"old_used": int(old_used.sum()), "new_train_used": int(new_used.sum()), "intersection": int((old_used & new_used).sum()),
              "new_train_rows_never_visited": int((~new_used).sum()), "old_used_new_unvisited_rows": int((old_used & ~new_used).sum()),
              "maximum_value_movement_unvisited_by_new_train": float(move[~new_used].max()) if (~new_used).any() else None,
              "mean_value_l2_movement": float(move.mean()), "mean_key_l2_movement": float(torch.linalg.vector_norm(final.keys-old.keys,dim=-1).mean())}
    if old.width == len(V0):
        assert not membership_change.any()
        assert abs(L11-fixed_loss) <= 1e-12
        assert torch.allclose(old(x)[0], torch.softmax(x @ old.keys.T / old.temp, dim=-1) @ V0, atol=1e-12, rtol=0)
    return {"nll_swap_grid": nll, "forgetting_nll": net, "value_shapley_nats": v, "routing_shapley_nats": r,
            "value_minus_route_nats": v-r, "interaction_nats": L11-L10-L01+L00,
            "old_route_fixed_values_effect_nats": L01-L00, "old_values_fixed_route_effect_nats": L10-L00,
            "old_ids_new_score_nll": fixed_loss, "membership_path_nats_at_final_values": L11-fixed_loss,
            "within_membership_reweight_path_nats_at_final_values": fixed_loss-L01,
            "support_membership_change_fraction": float(membership_change.double().mean()),
            "order_only_change_fraction": float((reordered & ~membership_change).double().mean()),
            "routing_mass_overlap": float(torch.minimum(mass0,mass1).sum(dim=-1).mean()), "row_diagnostic": shares}


def mode_result(init, mode, panels, plan, types):
    model = Bank(init, mode, plan, types)
    old_opt = optimizer(model, plan)
    train_old(model, old_opt, panels)
    outcomes, models = {}, {}
    for arm in TRAJECTORIES:
        m,path,visits,exposure = continue_fit(model, old_opt, mode, init, arm, panels, plan, types)
        assert exposure == plan["generator"]["new_updates"] * plan["generator"]["batch_size"]
        models[arm] = m
        outcomes[arm] = {"path":path,"new_supervised_exposure": exposure if arm != "zero_current_gradient" else 0,
                         "matched_new_batch_positions": exposure,
                         "optimizer_steps": plan["generator"]["new_updates"], "old_final_nll": path[str(plan["generator"]["new_updates"])]["old_test"]["nll"]}
        if arm == "all_learn":
            swaps = crossed(model, m, visits, panels, types)
    baseline = outcomes["all_learn"]["path"]["0"]["old_test"]["nll"]
    for coordinates in outcomes.values():
        coordinates["forgetting_nll"] = coordinates["old_final_nll"]-baseline
    assert abs(outcomes["all_learn"]["forgetting_nll"]-swaps["forgetting_nll"]) < 1e-12
    return {"checkpoints":outcomes, "endpoint_swap":swaps, "active_values_per_example": model.width,
            "trained_parameter_count": sum(p.numel() for p in model.parameters())}


def fixed_route(x, offset, plan, types):
    _, _, Route = types
    cfg = plan["generator"]
    k, topics = cfg["top_k"], cfg["topics"]
    indices = x[:,:topics].argmax(dim=-1, keepdim=True)*k + torch.arange(k) + offset
    coeffs = x.new_tensor([.4,.3,.2,.1]).expand(len(x),-1)
    route = Route(indices,coeffs,coeffs.log(),cfg["supports"])
    route.validate(tokens=len(x),top_k=k)
    return route


def run_fixed(init, panels, plan, types):
    model = Bank(init,"native",plan,types)
    opt = optimizer(model,plan,fixed=True)
    for x,y in zip(*panels["old_train"],strict=True):
        opt.zero_grad(set_to_none=True)
        loss(model.expert(x,fixed_route(x,0,plan,types)),y).backward()
        opt.step()
    oldx,oldy = panels["old_test"]
    newx,newy = panels["new_test"]
    old_address = fixed_route(oldx,0,plan,types)
    split = model.expert.values.shape[0]//2
    with torch.no_grad():
        intact = model.expert(oldx,old_address)
        model.expert.values[split:].copy_(model.expert.values[:split])
        assert torch.equal(intact,model.expert(oldx,old_address))
    old_rows = model.expert.values[:split].detach().clone()
    other = copy.deepcopy(model)
    opt_s,opt_i = (optimizer(m,plan,fixed=True) for m in (model,other))
    path = {}
    exact_steps = 0
    max_target_gap = 0.0

    @torch.no_grad()
    def fixed_eval(age):
        shared_old, isolated_old = (m.expert(oldx,old_address) for m in (model,other))
        shared_new = model.expert(newx,fixed_route(newx,0,plan,types))
        isolated_new = other.expert(newx,fixed_route(newx,split,plan,types))
        assert torch.equal(isolated_old,intact) and torch.equal(shared_new,isolated_new)
        path[str(age)] = {"shared_old":scores(shared_old,oldy),"disjoint_old":scores(isolated_old,oldy),
                          "shared_new":scores(shared_new,newy),"disjoint_new":scores(isolated_new,newy)}

    fixed_eval(0)
    for step,(x,y) in enumerate(zip(*panels["new_train"],strict=True),1):
        for optimizer_i in (opt_s,opt_i):
            optimizer_i.zero_grad(set_to_none=True)
        a = model.expert(x,fixed_route(x,0,plan,types))
        b = other.expert(x,fixed_route(x,split,plan,types))
        max_target_gap = max(max_target_gap, float((a.detach()-b.detach()).abs().max()))
        assert torch.equal(a,b)
        loss(a,y).backward()
        loss(b,y).backward()
        assert torch.equal(model.expert.values.grad[:split], other.expert.values.grad[split:])
        opt_s.step()
        opt_i.step()
        assert torch.equal(model.expert.values[:split],other.expert.values[split:])
        assert torch.equal(other.expert.values[:split],old_rows)
        assert torch.equal(model.expert.values[split:],old_rows)
        for role in ("exp_avg","exp_avg_sq"):
            assert torch.equal(opt_s.state[model.expert.values][role][:split], opt_i.state[other.expert.values][role][split:])
        exact_steps += 1
        if step in plan["new_measure_steps"]:
            fixed_eval(step)
    at_end = path[str(plan["generator"]["new_updates"])]
    return {"path":path, "paired_shared_minus_disjoint_old_nll": at_end["shared_old"]["nll"]-at_end["disjoint_old"]["nll"],
            "exact_new_update_steps": exact_steps, "maximum_training_logit_difference":max_target_gap,
            "disjoint_old_logits_bitwise_unchanged": True, "new_active_values_per_example":plan["generator"]["top_k"]}


def aggregate(plan, results):
    matrix = np.random.default_rng(plan["bootstrap_seed"]).integers(0,len(results),(plan["bootstrap_draws"],len(results)))
    endpoint = str(plan["generator"]["new_updates"])

    def contrast(xs):
        x = np.asarray(xs,dtype=np.float64)
        lo, hi = np.quantile(x[matrix].mean(axis=-1),[.025,.975])
        return {"mean":float(x.mean()), "interval_95_paired_seed":[float(lo),float(hi)],
                "positive_paired_seeds":int((x > 0).sum()), "negative_paired_seeds":int((x < 0).sum()), "paired_seed_values":x.tolist()}

    a = [run["native"]["endpoint_swap"] for run in results]
    d = [run["dense"]["endpoint_swap"] for run in results]
    keys = [name for name in a[0] if isinstance(a[0][name], float)]
    scores_by_kind = {mode: {name:contrast([row[name] for row in rows]) for name in keys} for mode,rows in (("native",a),("dense",d))}
    scores_by_kind["dense_minus_native_forgetting"] = contrast([y["forgetting_nll"]-x["forgetting_nll"] for x,y in zip(a,d,strict=True)])
    trajectories = {mode: {kind: contrast([seed[mode]["checkpoints"][kind]["forgetting_nll"] for seed in results]) for kind in TRAJECTORIES}
                    for mode in ("native","dense")}
    controls = contrast([seed["fixed_support"]["paired_shared_minus_disjoint_old_nll"] for seed in results])
    old_gate, new_gate, fixed_gate = [],[],[]
    for seed in results:
        for arm in ("native","dense"):
            trained = seed[arm]["checkpoints"]["all_learn"]["path"]
            p = trained["0"]["old_test"]
            n = trained[endpoint]["new_test"]
            old_gate.append(p["accuracy"] >= .95 and p["nll"] <= .25)
            new_gate.append(n["accuracy"] >= .95 and n["nll"] <= .50)
        fixed = seed["fixed_support"]["path"]
        fixed_gate.append(fixed["0"]["shared_old"]["nll"] <= .25 and fixed[endpoint]["shared_new"]["nll"] <= .50)
    gate = controls["positive_paired_seeds"] == len(results) and controls["mean"] >= .20 and controls["interval_95_paired_seed"][0] > 0
    acquisition = all(old_gate+new_gate+fixed_gate)
    retrieval = scores_by_kind["native"]["forgetting_nll"]
    difference = scores_by_kind["native"]["value_minus_route_nats"]
    dominance = ("value" if difference["mean"] >= .10 and difference["interval_95_paired_seed"][0] > 0 and difference["positive_paired_seeds"] >= 5 else
                 "routing" if difference["mean"] <= -.10 and difference["interval_95_paired_seed"][1] < 0 and difference["negative_paired_seeds"] >= 5 else "undetermined")
    if not (acquisition and gate and retrieval["interval_95_paired_seed"][0] > 0):
        dominance = "undetermined"
    return {"endpoint_swaps":scores_by_kind,"training_trajectories_forgetting_nats":trajectories,"fixed_support_control":controls,
            "registered_gates":{"acquisition_gate":acquisition,"old_acquisition_checks_passed":sum(old_gate),
              "new_acquisition_checks_passed":sum(new_gate),"fixed_acquisition_checks_passed":sum(fixed_gate),
              "fixed_support_positive_control":gate,"native_dominant_component":dominance}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run"))
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("active assertions are required")
    runner = Path(__file__).resolve()
    plan_file = runner.parent / "protocol.json"
    assert sha(plan_file) == PLAN_SHA
    plan = json.loads(plan_file.read_bytes())
    types = package_types(args.repo.resolve(),plan)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
    prepared = [make_panels(plan,seed) for seed in plan["seed"]]
    samples = {str(seed): item[2] for seed,item in zip(plan["seed"],prepared,strict=True)}
    fingerprints = {v for bundle in samples.values() for k,v in bundle.items() if k != "world"}
    assert len(fingerprints) == 5*len(samples)
    lock = {"protocol_sha256":PLAN_SHA,"runner_sha256":sha(runner),"inputs":samples,"python":platform.python_version(),
            "torch":str(torch.__version__),"numpy":np.__version__,"intra_threads":torch.get_num_threads(),"interop_threads":torch.get_num_interop_threads()}
    args.work.mkdir(parents=True,exist_ok=True)
    manifest = args.work / "manifest.json"
    if args.action == "freeze":
        write(manifest,lock)
        return
    assert lock == json.loads(manifest.read_bytes())
    report = []
    start = perf_counter()
    for seed,(initial,panels,_) in zip(plan["seed"],prepared,strict=True):
        item = {"seed":seed}
        for mode in ("native","dense"):
            item[mode] = mode_result(initial,mode,panels,plan,types)
        item["fixed_support"] = run_fixed(initial,panels,plan,types)
        report.append(item)
    analyzed = aggregate(plan,report)
    write(args.work / "summary.json", {"protocol":plan["protocol"],"manifest_sha256":sha(manifest),"per_seed":report,
          "aggregate":analyzed,"platform":platform.platform(),"elapsed_seconds":perf_counter()-start})


if __name__ == "__main__":
    main()
