"""Matched terminal-digit permutation evidence on generated delayed-copy panels."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import importlib.util
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time, time

import numpy as np

from fixture import classify, encode

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x") as out:
        json.dump(value, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_inputs(parent, prior):
    locked = read(HERE / "execution-lock.json")
    for folder, key in ((HERE, "source"), (parent, "E123"), (prior, "E126")):
        require(all(digest(folder / f) == v for f, v in locked[key].items()), f"{key} bytes differ")
    return read(HERE / "design.json")


def upstream(parent, geometry):
    spec = importlib.util.spec_from_file_location("frozen_rotary_copy", parent / "rotary_copy.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    old_cfg, old, original = runner.sources(geometry)
    require(old.runtime()["torch_threads"] == old.runtime()["interop_threads"] == 1,
            "CPU thread cap differs")
    return runner, old_cfg, old, original


def make(up, seed):
    runner, _, old, original = up
    net = runner.make_model(old, original, seed, "rotary")
    runner.set_offset(net, "rotary", 0)
    return net


def grid(plan):
    spec = plan["tokens"]
    lags = np.arange(spec["minimum_lag"], spec["maximum_lag"] + 1)
    novel = np.flatnonzero(np.isin(lags, spec["withheld"]))
    known = np.setdiff1d(np.arange(len(lags)), novel)
    return lags, known, novel


def rng_pair(plan, seed, stream):
    return np.random.default_rng(np.random.SeedSequence([plan["training"]["rng_domain"], seed, stream, 45]))


def make_body(plan, n, rng):
    t = plan["tokens"]
    body = rng.integers(0, t["symbol_classes"], size=(n, t["body_width"]), dtype=np.uint8)
    body[:, 0] = t["marker"]
    return body


def case_data(plan, n, seed, stream, known):
    rng = rng_pair(plan, seed, stream)
    delays = np.resize(known, n).astype(np.uint8)
    rng.shuffle(delays)
    body = make_body(plan, n, rng)
    answers = body[np.arange(n), 47 - delays.astype(np.int64)]
    return {"body": body, "delays": delays, "answers": answers}


def prior_body_sets(parent, prior):
    p123, p126 = parent / "locked-v1", prior / "locked-v1"
    earlier = read(p123 / "manifest.json")
    seen = set()
    for archive, pin in earlier["arrays"].items():
        target = p123 / archive
        require(digest(target) == pin["archive_sha256"], "E123 data differ")
        with np.load(target, allow_pickle=False) as pack:
            x = pack["x"]
        seen.update(map(bytes, x[:, :45]))
        if x.shape[1] == 80:
            cropped = x[:, -48:-3].copy()
            cropped[:, 0] = 65
            seen.update(map(bytes, cropped))
    receipt = read(p126 / "input-seal.json")
    for phase, pin in receipt["arrays"].items():
        p = p126 / f"{phase}.npy"
        require(digest(p) == pin["file_sha256"], "E126 body differs")
        seen.update(map(bytes, np.load(p, allow_pickle=False)[:, :45]))
    return seen


def causal_fixture(up, plan):
    runner, old_plan, old, _ = up
    torch = old.torch
    arms = plan["arms"]
    t = plan["training"]
    body = make_body(plan, 4, rng_pair(plan, 1861147, 216491))
    lag = np.full(len(body), 17)
    stock_mask = torch.ones((48,48), dtype=torch.bool).triu(1)
    init, checks = {}, {}
    for seed in t["seeds"]:
        init[str(seed)] = {arm: old.init_hash(make(up, seed)) for arm in arms}
        require(len(set(init[str(seed)].values())) == 1, "Layout initialization differs")
    for arm, layout in arms.items():
        encoded = encode(body, lag, layout, plan["tokens"])
        altered = encoded.copy()
        altered[:, -3:] = altered[:, -3:][:, ::-1]
        net = make(up, t["seeds"][0]).eval()
        handles, calls = [], []
        require(sum(p.numel() for p in net.parameters()) == 63248, "Parameter count differs")
        def check_mask(block, args):
            require(torch.equal(args[1], stock_mask), "Packed causal mask differs")
            calls.append(1)
        for block in net.blocks:
            handles.append(block.register_forward_pre_hook(check_mask))
        with torch.inference_mode():
            a,b = [net(torch.from_numpy(x).long()) for x in (encoded, altered)]
        for handle in handles:
            handle.remove()
        error = float((a[:, :45] - b[:, :45]).abs().max())
        require(error <= 1e-6 and len(calls) == 2 * len(net.blocks), "Masked causal path fixture differs")
        checks[arm] = {"prefix_max_abs_error": error, "mask_calls": len(calls), "parameters": 63248}
    return {"initialization": init, "causal": checks, "runtime": old.runtime(),
            "post_silu_relative_formula": runner.formula_fixture(old, old_plan)}


def freeze(par, prior, work, up, plan):
    require(not work.exists(), "Input lock already exists")
    lags, ki, ni = grid(plan)
    tr, ph = plan["training"], plan["panels"]
    t = plan["tokens"]
    known, novel = lags[ki], lags[ni]
    earlier = prior_body_sets(par, prior)
    fitted = set()
    data = {f"train-{seed}": case_data(plan, tr["steps"] * tr["batch"], seed, tr["fit_stream"], known)
            for seed in tr["seeds"]}
    dev = ph["dev"]
    data["dev"] = case_data(plan, len(known) * dev["examples_per_known_code"], dev["seed"], dev["stream"], known)
    for phase in ("calibration", "confirmation"):
        cfg = ph[phase]
        data[phase] = {"body": make_body(plan, cfg["bodies"], rng_pair(plan, cfg["seed"], cfg["stream"]))}
    receipts = {}
    work.mkdir(mode=0o700)
    for stage, rows in data.items():
        body = rows["body"]
        require(body.shape[1] == 45 and np.all(body[:,0] == t["marker"]) and np.all(body[:,1:] < 8),
                "Body symbols differ")
        on_disk = work / f"{stage}.npz"
        with on_disk.open("xb") as out:
            np.savez(out, **rows)
        bset = set(map(bytes, body))
        require(len(bset) == len(body) and not (bset & fitted or bset & earlier), "Split bodies overlap")
        fitted.update(bset)
        row_receipt = {"sha256": digest(on_disk), "body_sha256": sha256(body.tobytes()).hexdigest(),
                       "examples": len(body), "whole_body_overlap": 0}
        if "delays" in rows:
            delay = rows["delays"]
            d,n = np.unique(delay, return_counts=True)
            require(np.array_equal(d, known) and np.ptp(n) <= 1, "Known-code balance differs")
            row_receipt["counts"] = dict(zip(map(int,d),map(int,n),strict=True))
            for layout in plan["arms"].values():
                x = encode(body, delay.astype(np.int64), layout, t)
                require(np.array_equal(x[:,:45],body) and
                        np.array_equal(x[np.arange(len(delay)),47-delay.astype(np.int64)],rows["answers"]),
                        "Paired layout changed target label")
        receipts[stage] = row_receipt
    rivals = {str(lag): dict(zip(("high", "low"), classify(int(lag), known.tolist(), plan), strict=True))
              for lag in novel}
    evidence = causal_fixture(up, plan)
    write(work / "manifest.json", {"execution_sha256": digest(HERE/"execution-lock.json"),
          "arrays": receipts, "known_lags": known.tolist(), "novel_lags": novel.tolist(), "rival_pools": rivals,
          "previous_body_reservations": len(earlier), "split_unique_bodies": len(fitted), "preflight": evidence,
          "checkpoint_rule": tr["steps"], "fitting_started": False})
    print("Frozen 5 shared training arrays, development and two unopened scoring banks.", flush=True)


def manifest(work, up):
    m = read(work / "manifest.json")
    require(m["execution_sha256"] == digest(HERE/"execution-lock.json") and
            m["preflight"]["runtime"] == up[2].runtime(), "Input or runtime seal differs")
    return m


def open_data(work, manifest, name):
    path = work / f"{name}.npz"
    require(digest(path) == manifest["arrays"][name]["sha256"], "Data archive differs")
    with np.load(path, allow_pickle=False) as rows:
        return {k: rows[k] for k in rows.files}


def fit(work, plan, up, seed, arm):
    seal = manifest(work, up)
    old = up[2]
    torch = old.torch
    tr, layout = plan["training"], plan["arms"][arm]
    train = f"train-{seed}"
    fit_inputs = open_data(work, seal, train)
    dev = open_data(work, seal, "dev")
    def encode_tokens(rows):
        return encode(rows["body"], rows["delays"].astype(np.int64), layout, plan["tokens"])
    x = torch.from_numpy(encode_tokens(fit_inputs)).long().reshape(tr["steps"],tr["batch"],48)
    y = torch.from_numpy(fit_inputs["answers"]).long().reshape(tr["steps"],tr["batch"])
    dev_rows = encode_tokens(dev), dev["answers"], dev["delays"]
    net = make(up,seed).train()
    init = old.init_hash(net)
    require(init == seal["preflight"]["initialization"][str(seed)][arm], "Initial tensor bytes differ")
    optim = torch.optim.AdamW(net.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"],
                              foreach=False, fused=False)
    targets = work / "fits"
    targets.mkdir(exist_ok=True)
    target = targets / f"{arm}-{seed}"
    require(not target.exists(), "Fit already closed")
    man = digest(work / "manifest.json")
    trace = {}
    wall, cpu, io = 0., 0., 0.
    started = time()
    with TemporaryDirectory(dir=targets, prefix=".fit-") as d:
        local = Path(d)
        for step in range(tr["steps"] + 1):
            if step in tr["checkpoints"]:
                t0 = perf_counter()
                pt = local / f"{step}.pt"
                torch.save({"model": net.state_dict(),"optimizer": optim.state_dict(),"step": step,
                            "manifest_sha256": man}, pt)
                net.eval()
                v = up[0].evaluation(net,"rotary",0,dev_rows,torch)
                net.train()
                trace[str(step)] = {"sha256": digest(pt), "dev_accuracy": float(v["right"].mean()),
                                    "dev_nll": float(v["nll"].mean()),
                                    "training_wall_seconds": wall, "training_cpu_seconds": cpu}
                io += perf_counter() - t0
            if step < tr["steps"]:
                w0,c0 = perf_counter(), process_time()
                require(np.isfinite(old.update(net,optim,x[step],y[step])), "Nonfinite training")
                wall += perf_counter() - w0
                cpu += process_time() - c0
        write(local / "receipt.json", {"seed": seed, "arm": arm, "layout": layout, "initial_sha256": init,
              "manifest_sha256": man, "train_sha256": seal["arrays"][train]["sha256"], "trace": trace,
              "opened": [train,"dev"], "start": started, "end": time(), "dev_io_seconds": io})
        local.rename(target)
    print("Sealed", arm, seed, flush=True)


def fit_keys(plan):
    return [(seed,arm) for seed,arm in product(plan["training"]["seeds"],plan["arms"])]


def check_fits(work, seal, plan):
    admitted = {}
    for seed,arm in fit_keys(plan):
        key = f"{arm}-{seed}"
        dir = work / "fits" / key
        path = dir / "receipt.json"
        x = read(path)
        train = f"train-{seed}"
        require(x["seed"] == seed and x["arm"] == arm and x["layout"] == plan["arms"][arm] and
                x["initial_sha256"] == seal["preflight"]["initialization"][str(seed)][arm] and
                x["manifest_sha256"] == digest(work/"manifest.json") and
                x["train_sha256"] == seal["arrays"][train]["sha256"] and x["opened"] == [train,"dev"],
                "Fit receipt differs")
        require(set(x["trace"]) == set(map(str,plan["training"]["checkpoints"])) and
                all(digest(dir / f"{age}.pt") == p["sha256"] for age,p in x["trace"].items()),
                "Optimizer checkpoint does not match")
        admitted[key] = digest(path)
    require(len(admitted) == 20, "Wrong number of sealed fits")
    return admitted


def wave(ns, plan):
    early, log = time(), ns.run_log
    log.mkdir()
    locked = {"workers": ns.workers, "start": early, "host_load": os.getloadavg()}
    keys = [(seed,arm) for seed,arm in fit_keys(plan)
            if not (ns.work/"fits"/f"{arm}-{seed}"/"receipt.json").exists()]
    require(keys, "No queued jobs")
    locked["jobs"] = keys
    write(log/"start.json",locked)
    def local(entry):
        seed,arm = entry
        k = f"{arm}-{seed}"
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "fit",
                   "--parent", str(ns.parent), "--prior", str(ns.prior), "--geometry", str(ns.geometry),
                   "--work", str(ns.work), "--seed", str(seed), "--arm", arm]
        t = time()
        with (log / f"{k}.log").open("x") as stream:
            value = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
        print(k, value.returncode, flush=True)
        return {"seed": seed, "arm": arm, "exit": value.returncode, "start": t, "end": time()}
    with ThreadPoolExecutor(max_workers=ns.workers) as pool:
        done = list(pool.map(local, keys))
    write(log / "finish.json", {"jobs": done, "wall_seconds": time()-early, "workers": ns.workers,
          "host_load": os.getloadavg()})
    require(all(x["exit"] == 0 for x in done), "Fit wave had a failure")


def score_bank(work, seal, plan, up, phase):
    body = open_data(work,seal,phase)["body"]
    old = up[2]
    torch = old.torch
    lags, _, _ = grid(plan)
    history = body[:,47-lags]
    batch = plan["panels"]["batch"]
    result = {}
    t0,c0 = perf_counter(),process_time()
    require(len(body) == 512 and len(body) % batch == 0, "Unexpected batch count")
    for seed,arm in fit_keys(plan):
        key = f"{arm}-{seed}"
        checkpoint = torch.load(work/"fits"/key/"1024.pt",map_location="cpu",weights_only=True)
        require(checkpoint["step"] == plan["training"]["steps"] and
                checkpoint["manifest_sha256"] == digest(work/"manifest.json"), "Checkpoint file is detached")
        net = make(up,seed).eval()
        net.load_state_dict(checkpoint["model"])
        start = old.init_hash(net)
        probabilities = []
        for lag in lags:
            x = encode(body,np.full(len(body),lag),plan["arms"][arm],plan["tokens"])
            require(np.array_equal(x[:,:45],body), "Query rendering changed historical tokens")
            ids = torch.from_numpy(x).long()
            with torch.inference_mode():
                values = [net(z)[:,-1,:8].softmax(-1).cpu().numpy() for z in ids.split(batch)]
            probabilities.append(np.concatenate(values,axis=0))
        p = np.stack(probabilities)
        require(np.isfinite(p).all() and p.shape == (32,len(body),8) and start == old.init_hash(net),
                "Fixed-forward model integrity failed")
        coupling = p[np.arange(32)[:,None,None],np.arange(len(body))[None,:,None],history[None,:,:]]
        result[key] = (coupling.astype(np.float64)-.125, p.argmax(axis=2)==history.T)
        print(phase,key,flush=True)
    timing = {"wall_seconds":perfcounter_delta(t0),"process_cpu_seconds":process_time()-c0,
              "scoring_calls":len(result)*len(lags)*len(body)//batch,
              "token_visits":len(result)*len(lags)*len(body)*48,
              "host_load":os.getloadavg(),"compute_threads":torch.get_num_threads(),
              "interop_threads":torch.get_num_interop_threads()}
    require(timing["scoring_calls"] == 5120 and timing["token_visits"] == 15728640, "Scoring work differs")
    return result,timing


def perfcounter_delta(t0):
    return perf_counter() - t0


def mean_profiles(scores):
    return {key:c.mean(axis=1).tolist() for key,(c,_) in scores.items()}


def select(profiles, seal,plan):
    lags, _, ni = grid(plan)
    chosen = {}
    for model,content in profiles.items():
        means = np.asarray(content)
        require(means.shape == (32,32) and np.isfinite(means).all(),"Bad profile")
        items = {}
        for i,d in enumerate(lags):
            opt = lambda group: int(min(group,key=lambda k:(-means[i,k-4],k)))
            x = {"wrong":opt([k for k in lags if d!=k])}
            if i in ni:
                x.update({label:opt(pool) for label,pool in seal["rival_pools"][str(d)].items()})
            items[str(d)] = x
        chosen[model] = items
    return chosen


def observations(score, rivals, plan):
    lags,ki,ni = grid(plan)
    by_seed = {}
    for model,(x,right) in score.items():
        received = x[np.arange(32),:,np.arange(32)]
        wrongs = np.asarray([rivals[model][str(d)]["wrong"]-4 for d in lags])
        wrong = x[np.arange(32),:,wrongs]
        high,low = (x[ni,:,np.asarray([rivals[model][str(lags[i])][role]-4 for i in ni])]
                    for role in ("high","low"))
        full_hi,full_lo = [], []
        for i in ni:
            candidates = klags = ki
            full_hi.append(x[i][:,candidates[(klags//8)==(i//8)]].mean(axis=1))
            full_lo.append(x[i][:,candidates[(klags%8)==(i%8)]].mean(axis=1))
        values = {"known_accuracy":right[ki],"novel_accuracy":right[ni],"known_requested":received[ki],
                  "known_wrong":wrong[ki],"known_requested_minus_wrong":received[ki]-wrong[ki],
                  "novel_requested":received[ni],"novel_wrong":wrong[ni],
                  "same_high":high,"same_low":low,"low_minus_high":low-high,
                  "full_class_low_minus_high":np.asarray(full_lo)-np.asarray(full_hi)}
        by_seed[model] = {k:v.mean(axis=0) for k,v in values.items()}
    return by_seed


def infer_analysis(scored,rival,plan):
    options = plan["decision"]
    seeds = plan["training"]["seeds"]
    results = observations(scored,rival,plan)
    draws = options["paired_draws"]
    rng = np.random.default_rng(options["paired_seed"])
    si = rng.integers(len(seeds),size=(draws,len(seeds)))
    bi = rng.integers(512,size=(draws,512))
    def interval(a):
        require(a.shape == (len(seeds),512),"Lost seed/body pairing")
        per_seed = a.mean(1)
        simulated = np.concatenate([a[s[:,:,None],b[:,None,:]].mean((1,2))
                    for s,b in zip(np.array_split(si,64),np.array_split(bi,64),strict=True)])
        return {"mean":float(a.mean()),"per_seed":per_seed.tolist(),
                "paired_95pct":np.quantile(simulated,[.025,.975]).tolist(),
                "positive_seeds":int((per_seed>0).sum())}
    def values(arm,name):
        return np.stack([results[f"{arm}-{s}"][name] for s in seeds])
    def positive(entry,seed_gate=True):
        return (entry["mean"]>=options["minimum_gap"] and entry["paired_95pct"][0]>0
                and (not seed_gate or entry["positive_seeds"]>=options["minimum_positive_seeds"]))
    def equivalent(entry):
        lo,hi = entry["paired_95pct"]
        return lo>=-options["equivalence_radius"] and hi<=options["equivalence_radius"]
    nms = next(iter(results.values()))
    arms = {a:{k:interval(values(a,k)) for k in nms} for a in plan["arms"]}
    known = {a:(m["known_accuracy"]["mean"]>=options["minimum_known_accuracy"] and
                positive(m["known_requested_minus_wrong"],False)) for a,m in arms.items()}
    dl,dh,nl,nh = [values(arm,"low_minus_high") for arm in
                       ("direct_high_low","direct_low_high","neutral_high_low","neutral_low_high")]
    paired = {"direct_later_low":interval(dl),"direct_later_high":interval(-dh),
              "neutral_later_low":interval(nl),"neutral_later_high":interval(-nh),
              "direct_low_identity":interval((dl+dh)/2),"neutral_low_identity":interval((nl+nh)/2),
              "direct_order":interval((dl-dh)/2),"neutral_order":interval((nl-nh)/2),
              "readout_order_interaction":interval((dl-dh-nl+nh)/2)}
    terminals = {}
    for mode in ("direct","neutral"):
        gates = (known[f"{mode}_high_low"],known[f"{mode}_low_high"])
        terminals[f"{mode}_order_switch"] = all(gates) and all(
            positive(paired[f"{mode}_later_{direction}"]) for direction in ("low","high"))
    ready = all(known.values())
    d,n = terminals["direct_order_switch"],terminals["neutral_order_switch"]
    terminals.update({"four_arm_competence":ready,"readout_position":ready and d and
                      equivalent(paired["neutral_order"]) and positive(paired["readout_order_interaction"]),
                      "recency_neutral":ready and d and n,"low_digit_identity":ready and
                      all(positive(m["low_minus_high"]) for m in arms.values())})
    hits = [rule for rule in ("readout_position","recency_neutral","low_digit_identity") if terminals[rule]]
    return {"arms":arms,"known_competence":known,"registered":terminals,
            "status":hits if hits else ["unresolved"],"contrasts":paired}


def distances(scored, choices, seal,plan):
    lags,_,ni = grid(plan)
    out = {}
    bands = {"1_to_7":(1,7),"8_to_15":(8,15),"16_to_31":(16,31)}
    for arm in plan["arms"]:
        distance = {"pool":{"high":{},"low":{}},"selected":{"high":{},"low":{}}}
        for cat,(lo,hi) in bands.items():
            for role in ("high","low"):
                pool,selected = [], []
                for seed in plan["training"]["seeds"]:
                    key = f"{arm}-{seed}"
                    c,_ = scored[key]
                    for i in ni:
                        d = int(lags[i])
                        for r in seal["rival_pools"][str(d)][role]:
                            if lo <= abs(r-d) <= hi:
                                pool.append(float(c[i,:,r-4].mean()))
                        r = choices[key][str(d)][role]
                        if lo <= abs(r-d) <= hi:
                            selected.append(float(c[i,:,r-4].mean()))
                for name,values in (("pool",pool),("selected",selected)):
                    distance[name][role][cat] = {"seed_code_cells":len(values),
                                                 "mean_coupling":float(np.mean(values)) if values else None}
        out[arm] = distance
    return out


def stage(work,seal,plan,up,phase):
    admitted = check_fits(work,seal,plan)
    cal = work / "calibration"
    out = work / phase
    require(not out.exists(),"Scoring output already exists")
    if phase == "calibration":
        require(not (work/"confirmation").exists(),"Confirmation already exists")
    else:
        prev = read(cal/"selection.json")
        require(prev["fit_admission"]==admitted and prev["confirmation_scored"]==False and
                prev["manifest_sha256"]==digest(work/"manifest.json") and
                prev["calibration_input_sha256"]==seal["arrays"]["calibration"]["sha256"] and
                prev["rivals_sha256"]==digest(cal/"rivals.json") and
                prev["profiles_sha256"]==digest(cal/"lag-means.json"), "Calibration boundary failed")
        rivals = read(cal/"rivals.json")
        require(rivals==select(read(cal/"lag-means.json"),seal,plan),"Calibration rival assignment differs")
    scored,timing = score_bank(work,seal,plan,up,phase)
    profiles = mean_profiles(scored)
    with TemporaryDirectory(dir=work,prefix=f".{phase}-") as p:
        local=Path(p)
        write(local/"lag-means.json",profiles)
        locked={"fit_admission":admitted,"profiles_sha256":digest(local/"lag-means.json"),
                "manifest_sha256":digest(work/"manifest.json"),"timing":timing}
        if phase == "calibration":
            write(local/"rivals.json",select(profiles,seal,plan))
            locked.update({"rivals_sha256":digest(local/"rivals.json"),"confirmation_scored":False,
                           "calibration_input_sha256":seal["arrays"]["calibration"]["sha256"]})
            write(local/"selection.json",locked)
        else:
            detail=infer_analysis(scored,rivals,plan)
            detail["distance_descriptive"]=distances(scored,rivals,seal,plan)
            locked.update({"selection_sha256":digest(cal/"selection.json"),
                           "confirmation_input_sha256":seal["arrays"]["confirmation"]["sha256"],
                           "result":detail})
            write(local/"result.json",locked)
        local.rename(out)
    print("Sealed",phase,flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","fit","wave","calibration","confirmation"))
    for name in ("parent","prior","geometry","work"):
        p.add_argument(f"--{name}",type=Path,required=True)
    p.add_argument("--seed",type=int)
    p.add_argument("--arm")
    p.add_argument("--workers",type=int,choices=(2,3))
    p.add_argument("--run-log",type=Path)
    ns=p.parse_args()
    plan=load_inputs(ns.parent,ns.prior)
    if ns.phase == "wave":
        require(ns.run_log is not None and ns.workers is not None,"Wave needs explicit worker count and log")
        wave(ns,plan)
        return
    up=upstream(ns.parent,ns.geometry)
    if ns.phase == "freeze":
        freeze(ns.parent,ns.prior,ns.work,up,plan)
    elif ns.phase=="fit":
        require((ns.seed,ns.arm) in fit_keys(plan),"Unregistered fit identity")
        fit(ns.work,plan,up,ns.seed,ns.arm)
    else:
        stage(ns.work,manifest(ns.work,up),plan,up,ns.phase)


if __name__=="__main__":
    main()
