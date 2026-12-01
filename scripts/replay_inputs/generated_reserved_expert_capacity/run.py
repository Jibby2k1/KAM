#!/usr/bin/env python3
"""Compare protected expert values and inherited AdamW state at fixed capacity."""

import argparse
import copy
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


PROTOCOL_SHA = "07dcd573ff0b63c2cf4f392ccd6024894192e180d698b23e25f2a2bdb4b5b14a"
MATCHED = ("reserved_exact", "reserved_grad_mask", "reserved_grad_mask_no_old_decay")
ACQUISITION = ("reserved_exact", "reserved_full_read_exact", "open_full_read")
SPLITS = ("seen", "unseen_cross", "near_cancel")


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, record):
    with path.open("x") as stream:
        stream.write(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")


def fingerprint(*arrays):
    out = sha256()
    for array in arrays:
        native = np.asarray(array, dtype=array.dtype.newbyteorder("<"), order="C")
        out.update(json.dumps((native.shape, native.dtype.str), separators=(",", ":")).encode())
        out.update(native.tobytes())
    return out.hexdigest()


def world(config, seed):
    def rng(stream):
        return np.random.default_rng(np.random.SeedSequence([config["entropy"], seed, config["stream_id"][stream]]))

    topics, classes, supports, width, half, k = (config[n] for n in (
        "topics", "classes", "supports", "query_width", "reserved_rows_per_regime", "top_k"))
    gen = rng("world")
    labels = gen.permutation(classes).astype(np.int64)
    remapped = np.roll(labels, int(gen.integers(1, classes)))
    assert np.all(labels != remapped)
    init = rng("init")
    keys = init.normal(0, .13, (supports, width))
    keys[np.arange(supports), (np.arange(supports) // k) % topics] += 1.2
    keys[:, topics:topics+2] += np.where(np.arange(supports) < half, -.20, .20)[:,None]
    values = init.normal(0, .03, (supports, classes))
    pins = {"world": fingerprint(labels, remapped), "init": fingerprint(keys, values)}

    n = config["selector_rows_per_regime"]
    gen = rng("selector_calibration")
    task = gen.permutation(np.repeat(np.arange(2, dtype=np.int64), n))
    cues = gen.uniform(.35, .95, (2*n,2)) * (2*task[:,None] - 1)
    pins["selector_calibration"] = fingerprint(cues, task)
    selector = torch.from_numpy(cues), torch.from_numpy(task)
    panels = {}
    for phase_name, target, phase in (("old", labels, 0), ("new", remapped, 1)):
        for split in ("fit", *SPLITS):
            stream = f"{phase_name}_{split}"
            gen = rng(stream)
            train = split == "fit"
            rows = config["batch_size" if train else "heldout_rows_per_cell"]
            batches = config[f"{phase_name}_updates"] if train else 1
            chosen = np.stack([gen.permutation(np.tile(np.arange(topics, dtype=np.int64), rows//topics)) for _ in range(batches)])
            if split in {"fit","seen"}:
                cue = gen.uniform(.35, .95, (batches, rows, 2))
            else:
                orientation = np.stack([gen.permutation(np.tile(np.arange(2), rows//2)) for _ in range(batches)])
                major = gen.uniform(1.05, 1.25, (batches,rows))
                minor = gen.uniform(.25,.50,(batches,rows)) if split == "unseen_cross" else major-gen.uniform(.015,.075,(batches,rows))
                cue = np.stack((np.where(orientation == 0,major,-minor), np.where(orientation == 1,major,-minor)),axis=-1)
                assert (cue[...,0] * cue[...,1] < 0).all()
            cue *= 2*phase - 1
            assert (cue.sum(-1) * (2*phase - 1) > 0).all()
            nuisance = gen.normal(0, .20, (batches, rows, width-topics-2))
            x = np.concatenate((np.eye(topics)[chosen], cue, nuisance), axis=-1)
            y = target[chosen]
            assert x.shape == (batches,rows,width)
            if not train:
                x,y = x[0],y[0]
            pins[stream] = fingerprint(x,y)
            panels[stream] = torch.from_numpy(x), torch.from_numpy(y)
    return (torch.from_numpy(keys),torch.from_numpy(values)), selector, panels, pins


def source(repo, plan):
    for name, sha in plan["source_sha256"].items():
        assert hash_file(repo / name) == sha
    sys.path.insert(0, str(repo))
    from kam.memory import experts, routers

    assert Path(experts.__file__).resolve().is_relative_to(repo) and Path(routers.__file__).resolve().is_relative_to(repo)
    return experts.VectorExperts.forward, routers._make_route


def selector_fit(selector_rows, panels, plan):
    selector = nn.Linear(2,2,dtype=torch.float64)
    with torch.no_grad():
        selector.weight.zero_()
        selector.bias.zero_()
    opt = torch.optim.SGD(selector.parameters(), lr=plan["selector"]["learning_rate"])
    for _ in range(plan["selector"]["updates"]):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(selector(selector_rows[0]), selector_rows[1]).backward()
        opt.step()
    selector.requires_grad_(False)
    start = plan["generator"]["topics"]
    for tag,phase in (("old_fit",0),("new_fit",1)):
        assert (selector(panels[tag][0][...,start:start+2]).argmax(-1) == phase).all()
    return selector


class Bank(nn.Module):
    def __init__(self, initial, name, plan, backend):
        super().__init__()
        self.keys,self.values = (nn.ParameterList(nn.Parameter(part.detach().clone()) for part in tensor.chunk(2)) for tensor in initial)
        params = plan["generator"]
        self.half = params["reserved_rows_per_regime"]
        self.supports = params["supports"]
        self.topic = params["topics"]
        self.read_width = {"reserved_full_read_exact":self.half,"open_full_read":self.supports}.get(name, params["top_k"])
        self.restricted = name != "open_full_read"
        self.temperature = plan["routing_temperature"]
        self.read,self.route = backend

    def forward(self, x, selector, *, oracle_owner=None):
        scores = x @ torch.cat(list(self.keys)).T
        if self.restricted:
            owner = selector(x[:,self.topic:self.topic+2]).argmax(-1) if oracle_owner is None else oracle_owner
            owned = (torch.arange(self.supports)//self.half).unsqueeze(0) == owner.unsqueeze(1)
            scores = scores.masked_fill(~owned,-torch.inf)
        route = self.route(scores,self.read_width,self.temperature,self.supports)
        assert torch.isfinite(route.scores).all()
        experts = SimpleNamespace(values=torch.cat(list(self.values)))
        return self.read(experts, x, route), route


def adamw(bank, plan):
    cfg = plan["optimizer"]
    groups = [{"params":[param],"lr":cfg[rate],"group_name":f"{name}_{i}"} for name, blocks,rate in
              (("key",bank.keys,"key_lr"),("value",bank.values,"value_lr")) for i,param in enumerate(blocks)]
    assert cfg["name"] == "AdamW"
    return torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"], betas=tuple(cfg["betas"]), eps=cfg["eps"], foreach=cfg["foreach"])


def snapshot(opt, param):
    return param.detach().clone(), {k:v.detach().clone() for k,v in opt.state.get(param,{}).items()}


def equal_snapshot(a, b):
    return torch.equal(a[0],b[0]) and a[1].keys() == b[1].keys() and all(torch.equal(a[1][key],b[1][key]) for key in a[1])


def block_square_norm(state):
    return float(torch.linalg.vector_norm(state["exp_avg"]))


class Usage:
    def __init__(self, supports):
        self.count = torch.zeros(supports,dtype=torch.int64)
        self.mass = torch.zeros(supports,dtype=torch.float64)
        self.samples = 0

    @torch.no_grad()
    def add(self, route):
        i = route.indices.flatten()
        self.count.add_(torch.bincount(i,minlength=len(self.count)))
        self.mass.scatter_add_(0,i,route.weights.flatten())
        self.samples += len(route.indices)

    def report(self):
        used = self.count > 0
        return {"samples":self.samples,"ever_selected_rows":int(used.sum()),"never_selected_rows":int((~used).sum()),
                "rows_above_one_percent_avg_mass":int((self.mass/self.samples >= .01).sum()),
                "first_half_selected_rows":int(used[:len(used)//2].sum()),"second_half_selected_rows":int(used[len(used)//2:].sum())}


def suppress(param, *, advance):
    assert param.grad is not None and torch.count_nonzero(param.grad) == 0
    if not advance:
        param.grad = None


def backward_phase(bank, opt, x, y, selector, usage):
    opt.zero_grad(set_to_none=True)
    logits, route = bank(x,selector)
    F.cross_entropy(logits,y).backward()
    usage.add(route)
    return logits.detach()


def old_fit(initial, panels, name, selector, plan, backend):
    bank = Bank(initial,name,plan,backend)
    opt = adamw(bank,plan)
    usage = Usage(bank.supports)
    for x,y in zip(*panels["old_fit"],strict=True):
        backward_phase(bank,opt,x,y,selector,usage)
        if bank.restricted:
            for block in (bank.keys,bank.values):
                suppress(block[1],advance=False)
        opt.step()
    if bank.restricted:
        assert torch.equal(bank.keys[1], initial[0][bank.half:]) and torch.equal(bank.values[1],initial[1][bank.half:])
        assert all(param not in opt.state for param in (bank.keys[1],bank.values[1]))
        assert usage.report()["second_half_selected_rows"] == 0
    return bank,opt,usage


def clone(bank, opt, plan):
    duplicate = copy.deepcopy(bank)
    new_opt = adamw(duplicate,plan)
    new_opt.load_state_dict(copy.deepcopy(opt.state_dict()))
    assert all(equal_snapshot(snapshot(opt,a),snapshot(new_opt,b)) for a,b in zip(bank.parameters(),duplicate.parameters(),strict=True))
    return duplicate,new_opt


@torch.no_grad()
def measure(bank, selector, panels):
    data = {}
    for domain, owner in (("old",0),("new",1)):
        for layout in SPLITS:
            tag = f"{domain}_{layout}"
            x,y = panels[tag]
            route_set = {"learned":None, "oracle": torch.full_like(y,owner)} if bank.restricted else {"learned":None}
            data[tag] = {}
            for name, owner_tensor in route_set.items():
                logits, routes = bank(x,selector,oracle_owner=owner_tensor)
                owner_mass = (routes.weights*((routes.indices//bank.half)==owner)).sum(-1)
                data[tag][name] = {"nll":float(F.cross_entropy(logits,y)),"accuracy":float((logits.argmax(-1)==y).double().mean()),
                                   "mass_on_owner_half":float(owner_mass.mean())}
    return data


@torch.no_grad()
def selector_metrics(selector, panels, config):
    offset = config["topics"]
    report = {}
    for phase,name in ((0,"old"),(1,"new")):
        for split in SPLITS:
            x,y = panels[f"{name}_{split}"]
            guess = selector(x[:,offset:offset+2]).argmax(-1)
            report[f"{name}_{split}"] = {"truth":phase,"chosen_0":int((guess==0).sum()),"chosen_1":int((guess==1).sum()),
                                         "owner_accuracy":float((guess==phase).double().mean()),"n":len(y)}
    return report


def receipt(model, opt, old_bank, old_opt, old_usage, new_usage, path, name):
    old_key, new_key = snapshot(old_opt,old_bank.keys[0]), snapshot(opt,model.keys[0])
    old_value,new_value = snapshot(old_opt,old_bank.values[0]), snapshot(opt,model.values[0])
    expavg_motion = float(torch.linalg.vector_norm(new_value[1]["exp_avg"]-old_value[1]["exp_avg"]))
    ever = (old_usage.count+new_usage.count)>0
    initial = {"active_read_width":model.read_width,"stored_bank_parameters":sum(p.numel() for p in model.parameters()),
               "total_value_rows":model.supports,"shared_selector_parameters":6,"learning_path":path,
               "old_bank_usage":old_usage.report(),"new_bank_usage":new_usage.report(),"distinct_union_rows":int(ever.sum()),"unused_union_rows":int((~ever).sum()),
               "old_key_and_adam_state_bitwise_equal":equal_snapshot(old_key,new_key),
               "old_value_and_adam_state_bitwise_equal":equal_snapshot(old_value,new_value),
               "old_value_relative_l2_motion":float(torch.linalg.vector_norm(new_value[0]-old_value[0])/torch.linalg.vector_norm(old_value[0])),
               "old_value_euclidean_first_moment_change":expavg_motion,
               "old_value_initial_first_moment_l2":block_square_norm(old_value[1]),
               "old_value_adam_step_before_after":[int(old_value[1]["step"]),int(new_value[1]["step"])],
               "initial_B_rows_cold": model.restricted}
    if model.restricted:
        assert initial["old_key_and_adam_state_bitwise_equal"]
        assert initial["old_value_and_adam_state_bitwise_equal"] == name.endswith("exact")
        assert initial["new_bank_usage"]["first_half_selected_rows"] == 0
    return initial


def train_group(initial, panels, names, selector, plan, backend):
    base,base_opt,old_usage = old_fit(initial,panels,names[0],selector,plan,backend)
    forks = {name:clone(base,base_opt,plan) for name in names}
    if "reserved_grad_mask_no_old_decay" in forks:
        opt = forks["reserved_grad_mask_no_old_decay"][1]
        for group in opt.param_groups:
            if group["group_name"] == "value_0":
                group["weight_decay"] = plan["optimizer"]["decay_sensitivity"]
    usage = {name:Usage(base.supports) for name in names}
    trace = {name:{"0":measure(model,selector,panels)} for name,(model,_) in forks.items()}
    protected = {name: snapshot(base_opt,base.values[0]) for name in names if name.endswith("exact")}
    xprobe,yprobe = panels["old_seen"]
    old_owner = torch.zeros_like(yprobe)
    intact = base(xprobe,selector,oracle_owner=old_owner)[0].detach() if base.restricted else None
    observed = 0
    for step,(x,y) in enumerate(zip(*panels["new_fit"],strict=True),1):
        logits = []
        for name,(bank,opt) in forks.items():
            logits.append(backward_phase(bank,opt,x,y,selector,usage[name]))
            if bank.restricted:
                suppress(bank.keys[0],advance=False)
                suppress(bank.values[0],advance=(name in MATCHED[1:]))
        if len(forks)>1:
            assert all(torch.equal(logits[0],other) for other in logits[1:])
            lead = forks[names[0]][0]
            for matched_name in names[1:]:
                alt = forks[matched_name][0]
                assert all(torch.equal(a.grad,b.grad) for a,b in ((lead.values[1],alt.values[1]),(lead.keys[1],alt.keys[1])))
        for _,opt in forks.values():
            opt.step()
        if len(forks)>1:
            lead,lead_opt = forks[names[0]]
            for matched_name in names[1:]:
                bank,opt = forks[matched_name]
                assert all(equal_snapshot(snapshot(lead_opt,a),snapshot(opt,b)) for a,b in ((lead.keys[1],bank.keys[1]),(lead.values[1],bank.values[1])))
            observed += 1
        for name in protected:
            bank,opt = forks[name]
            assert equal_snapshot(protected[name],snapshot(opt,bank.values[0]))
        if step in plan["measure_new_ages"]:
            for name,(bank,opt) in forks.items():
                trace[name][str(step)] = measure(bank,selector,panels)
                if name in protected:
                    with torch.no_grad():
                        assert torch.equal(intact,bank(xprobe,selector,oracle_owner=old_owner)[0])
    return ({name:receipt(bank,opt,base,base_opt,old_usage,usage[name],trace[name],name) for name,(bank,opt) in forks.items()}, observed)


def aggregate(rows,plan):
    resamples = np.random.default_rng(plan["bootstrap_seed"]).integers(0,len(rows),(plan["bootstrap_draws"],len(rows)))
    phase_end = str(plan["generator"]["new_updates"])

    def interval(values):
        values = np.asarray(values,dtype=np.float64)
        lo,hi = np.quantile(values[resamples].mean(axis=-1),[.025,.975])
        return {"mean":float(values.mean()),"interval95":[float(lo),float(hi)],"per_seed":values.tolist(),"positive_seeds":int((values>0).sum())}

    def metric(seed,name,stage,tag,route,key):
        return seed["arms"][name]["learning_path"][stage][tag][route][key]

    arms = tuple(plan["arms"])
    metrics = {}
    seen_old = {}
    acq_flags = []
    for name in arms:
        comparison = "learned" if name == "open_full_read" else "oracle"
        seen_old[name] = [metric(row,name,phase_end,"old_seen",comparison,"nll")-metric(row,name,"0","old_seen",comparison,"nll") for row in rows]
        learned_vs_oracle = {}
        if comparison != "learned":
            for domain in ("old","new"):
                for layout in SPLITS:
                    tag = f"{domain}_{layout}"
                    learned_vs_oracle[tag] = {key:interval([metric(s,name,phase_end,tag,"learned",key)-metric(s,name,phase_end,tag,"oracle",key) for s in rows])
                                              for key in ("accuracy","nll")}
        if name in ACQUISITION:
            for row in rows:
                for age,tag in (("0","old_seen"),(phase_end,"new_seen")):
                    acq_flags.append(metric(row,name,age,tag,"learned","accuracy") >= .95 and metric(row,name,age,tag,"learned","nll") <= .30)
        metrics[name] = {"old_seen_nll_change":interval(seen_old[name]),"learned_minus_oracle":learned_vs_oracle,
                         "learned_heldout_at_end": {tag:{key:interval([metric(s,name,phase_end,tag,"learned",key) for s in rows])
                            for key in ("accuracy","nll","mass_on_owner_half")} for tag in rows[0]["selector"]},
                         "unused_union_rows":interval([s["arms"][name]["unused_union_rows"] for s in rows])}
    exact_tag,mask_tag,no_decay_tag = MATCHED
    primary = interval(np.asarray(seen_old[mask_tag])-seen_old[exact_tag])
    no_decay = interval(np.asarray(seen_old[no_decay_tag])-seen_old[exact_tag])
    extra_decay = interval(np.asarray(seen_old[mask_tag])-seen_old[no_decay_tag])
    selector = {layout:interval([sum(row["selector"][f"{domain}_{layout}"]["owner_accuracy"] for domain in ("old","new"))/2 for row in rows])
                for layout in SPLITS}
    unseen = selector["unseen_cross"]
    endpoint_penalty = max(-metrics[name]["learned_minus_oracle"][f"{domain}_unseen_cross"]["accuracy"]["mean"]
                           for name in ("reserved_exact","reserved_full_read_exact") for domain in ("old","new"))
    acq = all(acq_flags)
    return {"metrics_by_arm":metrics,"paired_gradient_mask_minus_exact_old_loss":primary,
            "paired_no_old_decay_mask_minus_exact_old_loss":no_decay,"paired_full_decay_minus_no_old_decay_old_loss":extra_decay,
            "selector_owner_accuracy":selector,"maximum_mean_unseen_selector_accuracy_penalty":endpoint_penalty,
            "gates":{"practical_exact_freeze_retention":primary["positive_seeds"]==len(rows) and primary["mean"]>=.0005 and primary["interval95"][0]>0,
              "seen_acquisition":acq,"seen_acquisition_checks_passed":sum(acq_flags),"seen_acquisition_total":len(acq_flags),
              "unseen_selector":unseen["mean"]>=.98 and unseen["interval95"][0]>=.97 and min(unseen["per_seed"])>=.95 and endpoint_penalty<=.02}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run"))
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("verification requires active assertions")
    runner = Path(__file__).resolve()
    protocol = runner.parent / "protocol.json"
    assert hash_file(protocol)==PROTOCOL_SHA
    plan = json.loads(protocol.read_bytes())
    backend = source(args.repo.resolve(),plan)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    prepared = [world(plan["generator"],seed) for seed in plan["seed"]]
    pins = {str(seed):row[-1] for seed,row in zip(plan["seed"],prepared,strict=True)}
    assert len({v for seed in pins.values() for k,v in seed.items() if k!="world"})==10*len(pins)
    lock = {"protocol_sha256":PROTOCOL_SHA,"runner_sha256":hash_file(runner),"inputs":pins,"python":platform.python_version(),
            "torch":str(torch.__version__),"numpy":np.__version__,"intra_threads":torch.get_num_threads(),"interop_threads":torch.get_num_interop_threads()}
    args.work.mkdir(parents=True,exist_ok=True)
    manifest = args.work / "manifest.json"
    if args.action == "freeze":
        save(manifest,lock)
        return
    assert json.loads(manifest.read_bytes())==lock
    results = []
    start = perf_counter()
    for seed,(init,examples,panels,_) in zip(plan["seed"],prepared,strict=True):
        selector = selector_fit(examples,panels,plan)
        branches,paired_steps = train_group(init,panels,MATCHED,selector,plan,backend)
        assert paired_steps==plan["generator"]["new_updates"]
        for arm in ACQUISITION[1:]:
            add,_ = train_group(init,panels,(arm,),selector,plan,backend)
            branches.update(add)
        assert set(branches)==set(plan["arms"])
        assert {record["stored_bank_parameters"] for record in branches.values()} == {512}
        results.append({"seed":seed,"selector":selector_metrics(selector,panels,plan["generator"]),"arms":branches,
                        "new_fit_value_key_gradient_and_adam_bitwise_parity_steps":paired_steps})
    save(args.work / "summary.json", {"protocol":plan["protocol"],"manifest_sha256":hash_file(manifest),"per_seed":results,
         "aggregate":aggregate(results,plan),"elapsed_seconds":perf_counter()-start,"platform":platform.platform()})


if __name__ == "__main__":
    main()
