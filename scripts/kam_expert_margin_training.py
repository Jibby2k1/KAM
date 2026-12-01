#!/usr/bin/env python3
"""Tune and test a normalized route-boundary penalty in paired K1 graph training."""

import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F

from kam.memory.routers import _make_route, pairwise_scores
import profile_kam_expert_backward as expert

PROTOCOL = "kam-ld00-normalized-route-margin-training-v1"
ROOT = expert.ROOT
OPERATORS = ("advanced", "index_select")
RECIPE = {
    "zero": (0., 0.),
    "gap03-weight05": (.03, .05),
    "gap03-weight20": (.03, .20),
    "gap06-weight05": (.06, .05),
    "gap06-weight20": (.06, .20),
}
PHASES = {
    "screen": {"seeds": (1019101, 1019111), "split": 6821, "probe_seed": 1019299, "probe_split": 6823,
               "n": 192, "ages": (512,)},
    "calibrate": {"seeds": (1019121, 1019147), "split": 6827, "probe_seed": 1019309, "probe_split": 6829,
                  "n": 256, "ages": (1024,)},
    "test": {"seeds": (1019159, 1019171, 1019183, 1019197, 1019219), "split": 6833,
             "probe_seed": 1019327, "probe_split": 6839, "n": 512, "ages": (512, 896, 1024)},
}
TASKS = expert.prior.TASKS
WIDTH, BATCH, OPTIONS = expert.prior.WIDTH, expert.prior.STEP_BATCH, expert.prior.OPTIONS
TEST_WIDTH = 80
WARMUP, TOP, EPS = expert.prior.WARMUP, 4, 1e-6
PRIMARY, SHIFTED = "80-association", "80-crowded-association"
NLL_LIMIT, ACC_LIMIT, OCCUPANCY_FRACTION = .01, .01, .75
FLIP_REDUCTION, POSITIVE_SEEDS = .25, 4
START_SCORE_POSITIONS = 8


def source_pins():
    return expert.source_hashes() | {
        "scripts/kam_expert_margin_training.py": expert.prior.file_hash(Path(__file__)),
        "slurm/expert_margin_training.sbatch": expert.prior.file_hash(ROOT / "slurm/expert_margin_training.sbatch"),
    }


def fingerprint(x, y):
    return expert.prior.bundle_hash(x, y)


def training(phase, seed):
    config = PHASES[phase]
    steps = config["ages"][-1]
    chunks = expert.prior.generate(seed, config["split"], steps*BATCH//len(TASKS), WIDTH)
    inputs = tuple(np.stack([row[i].reshape(steps, BATCH//len(TASKS), *row[i].shape[1:])
                             for row in chunks], axis=1).reshape(steps, BATCH, *chunks[0][i].shape[1:]) for i in (0,1))
    return inputs, {t: fingerprint(*row) for t, row in zip(TASKS, chunks, strict=True)}


def crowded_association(seed, n):
    rng = np.random.default_rng(seed)
    x = rng.integers(56, 64, (n, TEST_WIDTH), dtype=np.uint8)
    x[:, 0] = 66
    records = 16
    keys = (24+rng.random((n, records)).argsort(1)).astype(np.uint8)
    values = rng.integers(OPTIONS, size=(n, records), dtype=np.uint8)
    locations = 1+2*rng.random((n, (TEST_WIDTH-2)//2)).argsort(1)[:, :records]
    rows = np.arange(n)
    x[rows[:, None], locations] = keys
    x[rows[:, None], locations+1] = values
    record = rng.integers(records, size=n)
    x[:, -1] = keys[rows, record]
    y = values[rows, record]
    decoded = [row[np.flatnonzero(row[:-1]==row[-1]).item()+1] for row in x]
    assert np.array_equal(y, decoded)
    return x, y


def panels(phase):
    cfg = PHASES[phase]
    out = {}
    for width in (WIDTH, TEST_WIDTH):
        chunks = expert.prior.generate(cfg["probe_seed"], cfg["probe_split"], cfg["n"], width)
        out.update({f"{width}-{task}": data for task, data in zip(TASKS, chunks, strict=True)})
    if phase == "test":
        out[SHIFTED] = crowded_association(1019359, cfg["n"])
    return out


def boundary(scores):
    top = scores.topk(TOP+1, dim=-1).values
    gap = top[..., TOP-1]-top[..., TOP]
    spread = (top[..., 0]-scores.amin(dim=-1)).clamp_min(EPS)
    return gap, gap/spread


def margin_hinge(scores, floor):
    return (floor-boundary(scores)[1]).relu().square().mean()


@contextmanager
def observe_routes(net, observer):
    saved = []
    for layer, bank in enumerate(net.memory_layers):
        router = bank.router
        assert router.top_k == TOP and router.tie_breaking == "legacy"
        saved.append((router, router.forward))

        def forward(self, query, keys, support_ids=None, layer=layer):
            assert keys.shape[0] == expert.BANK and support_ids is None
            scores = pairwise_scores(query, keys, self.metric)
            route = _make_route(scores, TOP, self.temperature, len(keys), check_index_range=False)
            observer(layer, scores, route)
            return route

        router.forward = MethodType(forward, router)
    try:
        yield
    finally:
        for router, forward in saved:
            router.forward = forward


@contextmanager
def training_loss(net, recipe):
    floor, strength = RECIPE[recipe]
    penalties = []

    def task_loss(tokens, labels):
        penalties.clear()
        logit = net(tokens)[:, -1, :OPTIONS]
        loss = F.cross_entropy(logit, labels)
        if strength:
            loss = loss + strength*torch.stack(penalties).mean()
        return loss

    def retain(_layer, scores, _route):
        penalties.append(margin_hinge(scores, floor))

    with observe_routes(net, retain) if strength else nullcontext():
        yield task_loss


def freeze(work):
    train = {p: {str(s): training(p, s)[1] for s in cfg["seeds"]} for p, cfg in PHASES.items()}
    held = {p: {k: fingerprint(*r) for k, r in panels(p).items()} for p in PHASES}
    signatures = [h for p in train.values() for s in p.values() for h in s.values()]
    signatures.extend(h for p in held.values() for h in p.values())
    assert len(set(signatures)) == len(signatures)
    work.mkdir(parents=True, exist_ok=True)
    expert.prior.write_json(work/"manifest.json", {
        "protocol": PROTOCOL, "sources": source_pins(), "phases": PHASES,
        "train_data_sha256": train, "probe_data_sha256": held, "recipes": RECIPE, "operators": OPERATORS,
        "width": WIDTH, "batch": BATCH, "k": TOP, "bank_size": expert.BANK, "common_FP32_precision": "highest",
        "intervention": "ordinary hard exact top four over all 32 keys in both arms; training-only squared hinge on pretemperature boundary gap divided by row score spread",
        "screen": "first 512 updates on two seeds and first source; rank four positive recipes and retain two",
        "calibration": "independent seed pairs and second source, restart all recipes and fit 1024 updates; choose one shortlist recipe",
        "selection": "rank by maximum positive excess over quality and occupancy guardrails, then by larger pooled route disagreement reduction, then smaller mean penalty wall time and recipe ID. If none meets dev quality, still select for a prospective diagnostic and record dev miss.",
        "test": "five independently initialized paired seed paths, third source and an independently constructed crowded-association source. Evaluate exactly one selected recipe and the zero baseline.",
        "primary": {"panel": PRIMARY, "update": 1024, "pooled_relative_membership_reduction_minimum": FLIP_REDUCTION,
                    "minimum_seeds_with_positive_absolute_reduction": POSITIVE_SEEDS,
                    "guard_nll_increase_nats": NLL_LIMIT, "guard_accuracy_drop": ACC_LIMIT,
                    "minimum_effective_occupancy_ratio": OCCUPANCY_FRACTION,
                    "guard_scope": "each operator, across phase seeds, on width-80 association; quality guard also on crowded association at test"},
        "numerical_scope": "paired log-probabilities and raw full-support score vectors at equally spaced token positions; report fixed-score certificate and held-out log-probability drift separately",
        "runtime_scope": "synchronized CUDA graph wall and event intervals including staging copies, excluding capture, held-out evaluation and checkpoint writes; GPU names and versions recorded per fit",
        "checkpoint_scope": "fresh full state and optimizer per phase/seed/operator/recipe; each checkpoint retained in its own path",
    })


def load(work):
    path = work/"manifest.json"
    lock = expert.read(path)
    assert lock["protocol"] == PROTOCOL and lock["sources"] == source_pins()
    return path, lock


def previous(work, filename, manifest_hash):
    path = work/filename
    receipt = expert.read(path)
    assert receipt["protocol"] == PROTOCOL and receipt["manifest_sha256"] == manifest_hash
    return receipt, expert.prior.file_hash(path)


def allowed(work, phase, manifest_hash):
    if phase == "screen":
        return tuple(RECIPE), None
    shortlist, proof = previous(work, "screen-selection.json", manifest_hash)
    positive = tuple(shortlist["shortlist"])
    assert len(set(positive))==2 and all(r in RECIPE and r != "zero" for r in positive)
    if phase == "calibrate":
        return ("zero", *positive), proof
    selection, selected_hash = previous(work, "calibrate-selection.json", manifest_hash)
    assert selection["screen_selection_sha256"]==proof and selection["selected_recipe"] in positive
    return ("zero", selection["selected_recipe"]), selected_hash


def directory(work, phase, seed, operator, recipe):
    return work/"paths"/phase/str(seed)/operator/recipe


def checkpoint(net, opt, path, meta):
    temporary = path.with_suffix(".pending")
    torch.save({"model": net.state_dict(), "optimizer": opt.state_dict(), **meta}, temporary)
    temporary.replace(path)
    return expert.prior.file_hash(path)


@torch.inference_mode()
def evaluate(net, rows, output):
    device = next(net.parameters()).device
    arrays = {}
    for case, (x, y) in rows.items():
        measured = case in (PRIMARY, SHIFTED)
        routes, weights, gaps, normalized, selected_scores = [], [], [], [], []
        logp = []

        def retain(_layer, scores, route):
            batch, width = tokens.shape
            shape = (batch, width, TOP)
            routes.append(route.indices.sort(-1).values.reshape(shape).cpu().numpy().astype(np.uint8))
            weights.append(torch.zeros_like(scores).scatter(1,route.indices, route.weights).reshape(batch, width, -1)
                           .sum(1).cpu().numpy())
            gap, normal = boundary(scores)
            gaps.append(gap.reshape(batch, width).cpu().numpy())
            normalized.append(normal.reshape(batch, width).cpu().numpy())
            positions = np.linspace(0, width-1, START_SCORE_POSITIONS, dtype=int).tolist()
            selected_scores.append(scores.reshape(batch, width, -1)[:, positions].cpu().numpy())

        with observe_routes(net, retain) if measured else nullcontext():
            for tokens in torch.as_tensor(x, device=device, dtype=torch.long).split(BATCH):
                logp.append(net(tokens)[:, -1, :OPTIONS].log_softmax(-1).cpu().numpy())
        arrays[f"p:{case}"] = np.concatenate(logp)
        arrays[f"y:{case}"] = y
        if measured:
            layers = len(net.memory_layers)
            for key, items in (("routes", routes), ("mass", weights), ("gaps", gaps),
                               ("normalized", normalized), ("scores", selected_scores)):
                arrays[f"{key}:{case}"] = np.stack([np.concatenate(items[i::layers]) for i in range(layers)])
    np.savez_compressed(output, **arrays)


def fit(work, phase, seed, operator, recipe):
    manifest, lock = load(work)
    signature = expert.prior.file_hash(manifest)
    candidates, selection_hash = allowed(work, phase, signature)
    if recipe not in candidates or seed not in PHASES[phase]["seeds"]:
        raise ValueError("This seed/recipe cell is outside the locked phase.")
    assert torch.cuda.get_device_name()=="NVIDIA L4"
    torch.set_float32_matmul_precision("highest")
    streams, pins = training(phase, seed)
    assert pins==lock["train_data_sha256"][phase][str(seed)]
    x, y = (torch.as_tensor(a, device="cuda", dtype=torch.long) for a in streams)
    rows = panels(phase)
    assert {k:fingerprint(*v) for k,v in rows.items()}==lock["probe_data_sha256"][phase]
    out = directory(work, phase, seed, operator, recipe)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"manifest_sha256": signature, "selection_sha256": selection_hash, "phase": phase, "seed": seed,
            "operator": operator, "recipe": recipe}
    if (out/"fit.json").exists():
        found = expert.read(out/"fit.json")
        assert all(found[k]==v for k,v in meta.items())
        assert all(expert.prior.file_hash(out/f"age-{age}.npz")==v for age,v in found["probes"].items())
        assert all(expert.prior.file_hash(out/f"age-{age}.pt")==v for age,v in found["checkpoints"].items())
        return
    net = expert.make(seed, operator, "cuda")
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01, fused=True, capturable=True)
    age = WARMUP
    timings, checkpoints, probes = {}, {}, {}
    with training_loss(net, recipe) as loss:
        def advance(tokens, labels):
            opt.zero_grad(set_to_none=True)
            loss(tokens, labels).backward()
            opt.step()

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(WARMUP):
                advance(x[i], y[i])
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        t0 = perf_counter()
        token_stage, label_stage = x[age].clone(), y[age].clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            advance(token_stage, label_stage)
        torch.cuda.synchronize()
        setup = perf_counter()-t0
        assert {int(q["step"]) for q in opt.state.values()} == {age}
    for target in PHASES[phase]["ages"]:
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        started = perf_counter()
        for update in range(age, target):
            token_stage.copy_(x[update])
            label_stage.copy_(y[update])
            graph.replay()
        end.record()
        end.synchronize()
        wall = perf_counter()-started
        assert {int(q["step"]) for q in opt.state.values()} == {target}
        timings[str(target)] = {"start_age": age, "updates": target-age, "wall_seconds": wall,
                                "stream_ms": begin.elapsed_time(end)}
        checkpoints[str(target)] = checkpoint(net, opt, out/f"age-{target}.pt", {**meta, "age":target})
        checkpoint_probe = out/f"age-{target}.npz"
        evaluate(net, rows, checkpoint_probe)
        probes[str(target)] = expert.prior.file_hash(checkpoint_probe)
        age = target
    expert.prior.write_json(out/"fit.json", {"protocol": PROTOCOL, **meta, "checkpoint_seed":seed,
        "checkpoints":checkpoints, "probes":probes, "timings":timings, "capture_seconds":setup,
        "gpu":torch.cuda.get_device_name(), "torch":str(torch.__version__), "cuda":str(torch.version.cuda),
        "allow_tf32":torch.backends.cuda.matmul.allow_tf32})


def read_fit(work, phase, seed, operator, recipe, age, signature, selection_hash):
    out = directory(work, phase, seed, operator, recipe)
    receipt = out/"fit.json"
    row = expert.read(receipt)
    expected = (PROTOCOL, signature, selection_hash, phase, seed, operator, recipe, "NVIDIA L4", False)
    seen = tuple(row[k] for k in ("protocol", "manifest_sha256", "selection_sha256", "phase", "seed", "operator",
                                 "recipe", "gpu", "allow_tf32"))
    assert seen == expected, (receipt, seen)
    probe = out/f"age-{age}.npz"
    stamp = expert.prior.file_hash(probe)
    assert stamp == row["probes"][str(age)]
    with np.load(probe, allow_pickle=False) as panel:
        arrays = dict(panel.items())
    counts = sum(v["updates"] for a,v in row["timings"].items() if int(a)<=age)
    assert counts == age-WARMUP
    wall = sum(v["wall_seconds"] for a,v in row["timings"].items() if int(a)<=age)*1000/counts
    stream = sum(v["stream_ms"] for a,v in row["timings"].items() if int(a)<=age)/counts
    return arrays, {"wall_ms_per_update":wall, "stream_ms_per_update":stream,
                    "capture_seconds":row["capture_seconds"], "fit_sha256":expert.prior.file_hash(receipt),
                    "probe_sha256":stamp, "checkpoint_sha256":row["checkpoints"][str(age)]}


def quality(arrays, case):
    logp, y = (arrays[f"{key}:{case}"] for key in ("p", "y"))
    return {"nll":float(-logp[np.arange(len(y)),y].mean()), "accuracy":float((logp.argmax(-1)==y).mean())}


def occupancy(arrays, case):
    mass = arrays[f"mass:{case}"].sum(1, dtype=np.float64)
    probability = mass/mass.sum(-1,keepdims=True)
    safe = np.where(probability>0, probability, 1.)
    return np.exp(-(probability*np.log(safe)).sum(-1))/mass.shape[-1]


def compare(advanced, alternate, case):
    a, b = (z[f"p:{case}"] for z in (advanced,alternate))
    assert np.array_equal(advanced[f"y:{case}"], alternate[f"y:{case}"])
    drift = b.astype(np.float64)-a
    row = {"logp_max_absolute_error":float(np.abs(drift).max()), "logp_rms":float(np.sqrt(np.mean(drift**2))),
           "argmax_disagreements":int((a.argmax(-1)!=b.argmax(-1)).sum()),
           "primary_quality":{op:quality(z,case) for op,z in zip(OPERATORS,(advanced,alternate),strict=True)}}
    if case not in (PRIMARY,SHIFTED):
        return row
    left, right = (z[f"routes:{case}"] for z in (advanced,alternate))
    changed = (left!=right).any(-1)
    left_scores, right_scores = (z[f"scores:{case}"].astype(np.float64) for z in (advanced,alternate))
    ranked = np.sort(left_scores, axis=-1)
    exact_gap = ranked[..., -TOP]-ranked[..., -(TOP+1)]
    span = np.ptp(right_scores-left_scores,axis=-1)
    positions = np.linspace(0, left.shape[-2]-1, START_SCORE_POSITIONS,dtype=int)
    certificate = exact_gap>span
    assert not (certificate&changed[...,positions]).any()
    row.update({"membership_changes":int(changed.sum()), "route_count":int(changed.size),
                "membership_changes_by_layer":changed.sum((1,2)).tolist(),
                "effective_slot_fraction":{op:occupancy(z,case).tolist()
                                           for op,z in zip(OPERATORS,(advanced,alternate),strict=True)},
                "normalized_boundary_gap_quantiles":{op:np.quantile(z[f"normalized:{case}"],[.1,.5,.9]).tolist()
                                                   for op,z in zip(OPERATORS,(advanced,alternate),strict=True)},
                "probe_score_span_quantiles":np.quantile(span,[.1,.5,.9]).tolist(),
                "sampled_gap_gt_score_span_fraction":float(certificate.mean()),
                "sampled_score_position_count":int(certificate.size),
                "sampled_crossing_count":int(changed[...,positions].sum())})
    return row


def collect(work, phase, age):
    path, lock = load(work)
    signature = expert.prior.file_hash(path)
    recipes, selection = allowed(work,phase,signature)
    outcomes = {r:{} for r in recipes}
    for seed in PHASES[phase]["seeds"]:
        for recipe in recipes:
            paths = [read_fit(work,phase,seed,operator,recipe,age,signature,selection) for operator in OPERATORS]
            arrays = [z[0] for z in paths]
            outcome = {case:compare(*arrays,case) for case in lock["probe_data_sha256"][phase]}
            outcome["resources"] = dict(zip(OPERATORS,[z[1] for z in paths],strict=True))
            outcomes[recipe][str(seed)] = outcome
    return outcomes, signature, selection


def compare_recipe(candidate, zero):
    seeds = tuple(zero)
    cases = (PRIMARY,SHIFTED) if SHIFTED in zero[seeds[0]] else (PRIMARY,)
    guard_rows = {}
    for case in cases:
        guard_rows[case] = {}
        for operator in OPERATORS:
            nll, accuracy, occupancy_ratio = [], [], []
            for seed in seeds:
                old, new = zero[seed][case], candidate[seed][case]
                quality_old = old["primary_quality"][operator]
                quality_new = new["primary_quality"][operator]
                nll.append(quality_new["nll"]-quality_old["nll"])
                accuracy.append(quality_new["accuracy"]-quality_old["accuracy"])
                occupancy_ratio.append(np.array(new["effective_slot_fraction"][operator]) /
                                       np.array(old["effective_slot_fraction"][operator]))
            guard_rows[case][operator] = {"mean_delta_nll":float(np.mean(nll)),
                                         "mean_delta_accuracy":float(np.mean(accuracy)),
                                         "minimum_layer_mean_occupancy_ratio":float(np.mean(occupancy_ratio,axis=0).min())}
    guard_excess = [max(v["mean_delta_nll"]-NLL_LIMIT, -v["mean_delta_accuracy"]-ACC_LIMIT,
                   OCCUPANCY_FRACTION-v["minimum_layer_mean_occupancy_ratio"])
                   for arms in guard_rows.values() for v in arms.values()]
    excess = max(0.,*guard_excess)
    differences = {}
    deltas = []
    n_changed = sum(zero[s][PRIMARY]["membership_changes"] for s in seeds)
    for case in cases:
        for seed in seeds:
            old, new = zero[seed][case],candidate[seed][case]
            assert old["route_count"]==new["route_count"]
            if case==PRIMARY:
                deltas.append(old["membership_changes"]-new["membership_changes"])
            differences.setdefault(case,{})[seed] = {
                "zero_membership_changes":old["membership_changes"], "penalty_membership_changes":new["membership_changes"],
                "route_count":old["route_count"],
                "absolute_change_in_disagreement_rate":(new["membership_changes"]-old["membership_changes"])/old["route_count"],
            }
    improvement = sum(deltas)/n_changed if n_changed else None
    return {"pooled_relative_reduction":improvement, "positive_absolute_seed_count":sum(d>0 for d in deltas),
            "quality_guard_max_excess":excess, "quality_guard_pass":excess==0., "quality_guard_results":guard_rows,
            "per_seed_membership_differences":differences,
            "mean_wall_ms_per_update":float(np.mean([candidate[s]["resources"][op]["wall_ms_per_update"]
                                                   for s in seeds for op in OPERATORS])),
            "zero_mean_wall_ms_per_update":float(np.mean([zero[s]["resources"][op]["wall_ms_per_update"]
                                                        for s in seeds for op in OPERATORS]))}


def select(work, phase):
    if phase=="test":
        raise ValueError("Selection is restricted to development phases.")
    results, signature, previous_selection = collect(work,phase,PHASES[phase]["ages"][-1])
    candidates = {name:compare_recipe(data,results["zero"]) for name,data in results.items() if name!="zero"}

    def rank(name):
        r = candidates[name]
        reduction = r["pooled_relative_reduction"]
        return (r["quality_guard_max_excess"], -(reduction if reduction is not None else -float("inf")),
                r["mean_wall_ms_per_update"], name)

    ranked = sorted(candidates,key=rank)
    choice = {"shortlist":ranked[:2]} if phase=="screen" else {"selected_recipe":ranked[0]}
    expert.prior.write_json(work/f"{phase}-selection.json", {"protocol":PROTOCOL, "manifest_sha256":signature,
        "screen_selection_sha256":previous_selection, "phase":phase, **choice,
        "registered_quality_pass_on_dev":candidates[ranked[0]]["quality_guard_pass"],
        "candidate_rank":ranked, "candidates":candidates, "raw_measurements":results})


def summary(work, output):
    phases = {}
    for age in PHASES["test"]["ages"]:
        rows, manifest, selection_hash = collect(work,"test",age)
        selected = next(name for name in rows if name!="zero")
        phases[str(age)] = {"matched":compare_recipe(rows[selected],rows["zero"]), "raw_measurements":rows}
    primary = phases[str(PHASES["test"]["ages"][-1])]["matched"]
    reduction = primary["pooled_relative_reduction"]
    passes = reduction is not None and reduction>=FLIP_REDUCTION and primary["positive_absolute_seed_count"]>=POSITIVE_SEEDS
    expert.prior.write_json(output, {"protocol":PROTOCOL, "manifest_sha256":manifest, "selection_sha256":selection_hash,
        "selected_recipe":selected, "checkpoints":phases, "membership_gate_passed":passes,
        "quality_gate_passed":primary["quality_guard_pass"],
        "joint_gate_passed":passes and primary["quality_guard_pass"]})


def smoke(work):
    manifest, plan = load(work)
    torch.set_float32_matmul_precision("highest")
    cpu_errors = {}
    train = expert.prior.generate(PHASES["screen"]["seeds"][0],6821,2,WIDTH)
    x, y = (torch.as_tensor(np.concatenate([c[j] for c in train]),dtype=torch.long) for j in (0,1))
    for operator in OPERATORS:
        seed = PHASES["screen"]["seeds"][0]
        baseline, zero, enabled = (expert.make(seed,operator,"cpu") for _ in range(3))
        optimizer_states = []
        for model, zero_path in ((baseline,False),(zero,True)):
            opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
            with training_loss(model,"zero") if zero_path else nullcontext() as loss_fn:
                for _ in range(WARMUP):
                    opt.zero_grad(set_to_none=True)
                    loss = loss_fn(x,y) if zero_path else F.cross_entropy(model(x)[:,-1,:OPTIONS],y)
                    loss.backward()
                    opt.step()
            optimizer_states.append(list(opt.state.values()))
        assert all(torch.equal(left[key],right[key]) for left,right in zip(*optimizer_states,strict=True)
                   for key in left)
        assert all(torch.equal(a,b) for a,b in zip(baseline.state_dict().values(),zero.state_dict().values(),strict=True))
        assert torch.equal(baseline(x),zero(x))
        positive_terms = []
        queries = torch.randn(17,expert.D,generator=torch.Generator().manual_seed(1019449))
        queries[-1].zero_()
        before = [bank.router(queries,bank.keys) for bank in enabled.memory_layers]
        with observe_routes(enabled, lambda _,s,r:positive_terms.append(margin_hinge(s,.99))):
            watched = [bank.router(queries,bank.keys) for bank in enabled.memory_layers]
        assert all(torch.equal(a.indices,b.indices) and torch.equal(a.weights,b.weights)
                   for a,b in zip(before,watched,strict=True))
        penalty = torch.stack(positive_terms).mean()
        grad = torch.autograd.grad(penalty,[bank.keys for bank in enabled.memory_layers])
        assert float(penalty.detach())>0. and all(torch.isfinite(g).all() and g.norm()>0 for g in grad)
        samples = {PRIMARY:tuple(a[:4] for a in panels("screen")[PRIMARY]),SHIFTED:crowded_association(1019417,4)}
        with TemporaryDirectory(dir=work) as scratch:
            output = Path(scratch)/"small-probe.npz"
            evaluate(zero,samples,output)
            with np.load(output,allow_pickle=False) as probe:
                stats = compare(probe,probe,PRIMARY)
                assert stats["membership_changes"]==0 and stats["logp_max_absolute_error"]==0.
                assert compare(probe,probe,SHIFTED)["membership_changes"]==0
        cpu_errors[operator] = {"zero_penalty_model_optimizer_and_logits_bitwise":True,
                                "instrumented_top_four_indices_and_weights_bitwise_including_tie":True,
                                "positive_hinge_bank_key_gradient_l2":[float(g.norm()) for g in grad],
                                "matched_probe_archive_roundtrip":True}
    scores = torch.tensor([[3.,2.,1.,.55,.51,-.2]],dtype=torch.float64,requires_grad=True)
    margin = margin_hinge(scores,.1)
    grad = torch.autograd.grad(margin,scores)[0]
    assert grad[0,3]<0 and grad[0,4]>0
    assert torch.allclose(boundary(scores)[1],boundary(3*scores+14)[1],atol=1e-14,rtol=0.)
    assert {p:{k:fingerprint(*r) for k,r in panels(p).items()} for p in PHASES}==plan["probe_data_sha256"]
    expert.prior.write_json(work/"cpu-fixture.json", {"protocol":PROTOCOL, "manifest_sha256":expert.prior.file_hash(manifest),
        "torch":str(torch.__version__), "operators":cpu_errors, "synthetic_boundary_gradient":grad.tolist(),
        "common_shift_and_scale_invariance":True, "separate_panel_generation_and_pins_checked":True})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","smoke","fit","select","summary","jobs"))
    cli.add_argument("work",type=Path)
    cli.add_argument("--phase",choices=PHASES)
    cli.add_argument("--seed",type=int)
    cli.add_argument("--operator",choices=OPERATORS)
    cli.add_argument("--recipe",choices=RECIPE)
    cli.add_argument("--output",type=Path)
    cli.add_argument("--task",type=int)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.action=="freeze":
        freeze(args.work)
    elif args.action=="smoke":
        smoke(args.work)
    elif args.action=="fit":
        fit(args.work,args.phase,args.seed,args.operator,args.recipe)
    elif args.action=="select":
        select(args.work,args.phase)
    elif args.action=="summary":
        summary(args.work,args.output)
    else:
        mf,_ = load(args.work)
        options,_ = allowed(args.work,args.phase,expert.prior.file_hash(mf))
        seeds = PHASES[args.phase]["seeds"]
        if args.task is None or not 0<=args.task<len(seeds):
            raise ValueError("Task index is outside this phase's seed list.")
        rows = [(op,recipe) for recipe in options for op in OPERATORS]
        offset = args.task%len(rows)
        for operator,recipe in rows[offset:]+rows[:offset]:
            print(seeds[args.task],operator,recipe)
