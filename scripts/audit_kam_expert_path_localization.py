#!/usr/bin/env python3
"""Locate rounding, route changes and accumulated drift in the vector bank."""

import argparse
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
import tarfile
from time import perf_counter
from types import MethodType

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from kam.memory.interface import RouteResult
from kam.memory.routers import pairwise_scores
import profile_kam_expert_backward as fit

PROTOCOL = "kam-ld00-expert-path-localization-v1"
SEED = 917611
NATIVE = ("advanced", "advanced_repeat", "index_select", "scatter_mm")
AGES = (3, 4, 8, 32, 128, 512, 896, 1024)
ONE_STEP_AGES = (3, 32, 512, 896)
FORK_AGES, FORK_TICKS = (3, 896), (1, 4, 16, 32)
FOCUS_WIDTH, FOCUS_TASK = "80", "association"
FOCUS = fit.prior.TASKS.index(FOCUS_TASK)
FORWARD_BACKWARD = (
    ("advanced", "advanced"), ("index_select", "index_select"), ("scatter_mm", "scatter_mm"),
    ("index_select", "advanced"), ("advanced", "index_select"),
    ("scatter_mm", "advanced"), ("advanced", "scatter_mm"),
)
FORK_VARIANTS = tuple(
    (forward, backward, policy)
    for forward, backward in FORWARD_BACKWARD[1:]
    for policy in (("free", "forced") if forward == backward else ("free",))
)
SRC = ("scripts/audit_kam_expert_path_localization.py", "slurm/expert_path_localization.sbatch")


class ForwardBackward(torch.autograd.Function):
    """Take the exact nominated forward tensor and the other expression's adjoint."""

    @staticmethod
    def forward(ctx, visible, adjoint):
        return visible

    @staticmethod
    def backward(ctx, cotangent):
        return None, cotangent


def expression(bank, query, routes, forward, backward):
    if forward == backward:
        return fit.bank_read(bank, query, routes, forward)
    with torch.no_grad():
        visible = fit.bank_read(bank, query, routes, forward)
    adjoint = fit.bank_read(bank, query, routes, backward)
    return ForwardBackward.apply(visible, adjoint)


def set_expression(net, forward, backward):
    for layer in net.memory_layers:
        def read(bank, query, routes):
            return expression(bank, query, routes, forward, backward)
        layer.experts.forward = MethodType(read, layer.experts)


def explicit_adjoints(ids, values, weights, cotangents):
    # Small CPU FP32 dyadic inputs make every term representable.
    out, dv, dw = torch.zeros_like(cotangents), torch.zeros_like(values), torch.zeros_like(weights)
    for row in range(ids.shape[0]):
        for rank in range(ids.shape[1]):
            support = int(ids[row,rank])
            out[row] += weights[row,rank]*values[support]
            dv[support] += weights[row,rank]*cotangents[row]
            dw[row,rank] = torch.dot(cotangents[row], values[support])
    return out, dv, dw


def fixture_result(ids, values, weights, cotangents, forward, backward):
    bank = fit.VectorExperts(values.size(0), values.size(1))
    bank.values = torch.nn.Parameter(values.clone())
    weights = weights.detach().clone().requires_grad_(True)
    route = RouteResult(ids, weights, weights, values.size(0))
    out = expression(bank, None, route, forward, backward)
    return out, *torch.autograd.grad(out, (bank.values, weights), cotangents)


def fixture(work, lock, training, device):
    torch.set_float32_matmul_precision("highest")
    rng = torch.Generator().manual_seed(1061327)
    ids = torch.randint(0, 8, (24,4), generator=rng)
    ids[:12, :2] = 0
    values = torch.randint(-12, 13, (8,12), generator=rng).float()/64
    cotangent = torch.randint(-12, 13, (24,12), generator=rng).float()/64
    weights = torch.tensor([.5,.125,.25,.125]).expand(24,4)
    exact = explicit_adjoints(ids, values, weights, cotangent)
    dyadic = {}
    for f,b in FORWARD_BACKWARD:
        got = fixture_result(*(t.to(device) for t in (ids, values, weights, cotangent)), f, b)
        matches = [torch.equal(x.cpu(), y) for x,y in zip(got, exact, strict=True)]
        assert all(matches)
        dyadic[f"{f}/{b}"] = matches
    floating = {}
    for layout, ids, val, wt, cot in fit.fixture_inputs(fit.prior.STEP_BATCH*fit.prior.WIDTH, device, torch.float32):
        targets = {o: fixture_result(ids,val,wt,cot,o,o) for o in fit.OPERATORS}
        truth = fixture_result(ids,val.double(),wt.double(),cot.double(),"advanced","advanced")
        assert torch.equal(targets["advanced"][0], targets["index_select"][0])
        checks = {}
        for f,b in FORWARD_BACKWARD:
            got = fixture_result(ids,val,wt,cot,f,b)
            expected = (targets[f][0], *targets[b][1:])
            same = [fit.discrepancy(q,e) for q,e in zip(got, expected, strict=True)]
            exact_forward = torch.equal(got[0], expected[0])
            assert exact_forward and all(x["relative_l2"] <= 2e-4 for x in same)
            checks[f"{f}/{b}"] = {
                "exact_nominated_forward": exact_forward, "vs_nominated_adjoints": same[1:],
                "vs_float64_advanced": [fit.discrepancy(q,e) for q,e in zip(got, truth, strict=True)],
            }
        floating[layout] = checks
    fit.prior.write_json(work/f"fixture-{device}.json", {
        "protocol": PROTOCOL, "manifest_sha256": fit.prior.file_hash(lock), "device": device,
        "torch": str(torch.__version__), "dyadic_exact_forward_and_adjoints": dyadic,
        "floating_layouts": floating,
        "float_fields": ["forward","value_gradient","route_weight_gradient"],
        "actual_model_cpu": model_fixture(training) if device == "cpu" else None,
    })


def freeze(work, collected):
    work.mkdir(parents=True,exist_ok=True)
    fit_path = collected/"ld-expert-backward-manifest.json"
    training = collected/"ld-mixed-train-launch-manifest.json"
    fit_lock = fit.read(fit_path)
    assert fit_lock["protocol"] == fit.PROTOCOL and SEED in fit_lock["seeds"]
    assert fit_lock["training_manifest_sha256"] == fit.prior.file_hash(training)
    assert fit_lock["quality_hashes"] == fit.quality_data()[0]
    assert all(fit.prior.file_hash(fit.ROOT/name)==h for name,h in fit_lock["sources"].items())
    raw = json.loads(gzip.decompress((collected/"ld-expert-backward-outcomes.json.gz").read_bytes()))
    for name, src in (("source-fit-manifest.json", fit_path), ("source-training-manifest.json", training)):
        (work/name).write_bytes(src.read_bytes())
    archive = collected/"ld-expert-backward-logprobs.tar.gz"
    prior = {}
    with tarfile.open(archive, "r:gz") as stream:
        for arm in NATIVE:
            key = f"expert-backward-{SEED}-highest-{arm}"
            body = stream.extractfile(f"{key}.npz").read()
            digest = fit.prior.file_hash(work/"source-fit-manifest.json")
            row = json.loads(raw[key])
            assert row["manifest_sha256"] == digest
            path = work/f"prior-{arm}.npz"
            path.write_bytes(body)
            assert fit.prior.file_hash(path) == row["logprob_sha256"]
            prior[arm] = row["logprob_sha256"]
    fit.prior.write_json(work/"manifest.json", {
        "protocol": PROTOCOL, "sources": {name:fit.prior.file_hash(fit.ROOT/name) for name in SRC},
        "seed": SEED, "native_trajectories": NATIVE, "float32_matmul_precision": "highest",
        "source_fit_manifest_sha256": fit.prior.file_hash(fit_path),
        "source_training_manifest_sha256": fit.prior.file_hash(training),
        "archived_final_logprob_sha256": prior, "quality_hashes": fit_lock["quality_hashes"],
        "ages": AGES, "one_step_ages": ONE_STEP_AGES, "branches": FORWARD_BACKWARD,
        "fork_ages": FORK_AGES, "fork_checkpoints": FORK_TICKS, "fork_variants": FORK_VARIANTS,
        "fork_probe_episodes": 128,
        "heldout_focus": [FOCUS_WIDTH, FOCUS_TASK],
        "old_fidelity_cutoff": fit.FIT_TOLERANCE["max_logprob_error"],
        "scope": "fresh graph histories and restored eager causal probes use the original matched data at highest precision",
    })


def preflight(work):
    path, old, training = (work/n for n in ("manifest.json","source-fit-manifest.json","source-training-manifest.json"))
    lock = fit.read(path)
    assert lock["protocol"] == PROTOCOL
    assert fit.prior.file_hash(old)==lock["source_fit_manifest_sha256"]
    assert fit.prior.file_hash(training)==lock["source_training_manifest_sha256"]
    assert all(fit.prior.file_hash(fit.ROOT/name)==h for part in (lock,fit.read(old)) for name,h in part["sources"].items())
    return path, lock, fit.read(training)


def optimizer(net):
    return torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01, fused=True, capturable=True)


def graph_fit(work, arm):
    path, lock, training = preflight(work)
    assert torch.cuda.get_device_name() == "NVIDIA L4"
    torch.set_float32_matmul_precision("highest")
    (x,y), _ = fit.prior.data_for(SEED,training,"cuda")
    net = fit.make(SEED,arm,"cuda")
    opt = optimizer(net)

    def step(tokens, targets):
        opt.zero_grad(set_to_none=True)
        cross_entropy(net(tokens)[:, -1, :fit.prior.OPTIONS], targets).backward()
        opt.step()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for tick in range(fit.prior.WARMUP):
            step(x[tick],y[tick])
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    token_buffer, label_buffer = x[fit.prior.WARMUP].clone(), y[fit.prior.WARMUP].clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step(token_buffer,label_buffer)
    torch.cuda.synchronize()

    checkpoints = {}
    def save(age):
        torch.cuda.synchronize()
        assert {int(row["step"]) for row in opt.state.values()} == {age}
        target = work/f"{arm}-{age}.pt"
        staged = target.with_suffix(".pending")
        torch.save({"model":net.state_dict(), "optimizer":opt.state_dict(), "arm":arm, "age":age,
                    "manifest_sha256":fit.prior.file_hash(path)},staged)
        staged.replace(target)
        checkpoints[str(age)] = fit.prior.file_hash(target)

    save(fit.prior.WARMUP)
    began = perf_counter()
    for tick in range(fit.prior.WARMUP, fit.prior.STEPS):
        token_buffer.copy_(x[tick])
        label_buffer.copy_(y[tick])
        graph.replay()
        if tick+1 in AGES:
            save(tick+1)
    seconds = perf_counter()-began
    pins, panels = fit.quality_data("cuda")
    assert pins == lock["quality_hashes"]
    final_scores, logp = fit.heldout(net,panels)
    archived = work/f"prior-{arm}.npz"
    assert fit.prior.file_hash(archived)==lock["archived_final_logprob_sha256"][arm]
    with np.load(archived) as saved:
        archive_drift = {w:prob_delta(torch.from_numpy(z),torch.from_numpy(saved[w])) for w,z in logp.items()}
    np.savez_compressed(work/f"new-{arm}.npz", **logp)
    fit.prior.write_json(work/f"graph-{arm}.json", {
        "protocol": PROTOCOL, "manifest_sha256": fit.prior.file_hash(path), "arm":arm,
        "checkpoint_sha256":checkpoints, "instrumented_wall_seconds":seconds,
        "archived_logprob_comparison":archive_drift, "quality":final_scores,
        "new_logprob_sha256":fit.prior.file_hash(work/f"new-{arm}.npz"),
        "gpu":torch.cuda.get_device_name(), "torch":str(torch.__version__), "cuda":str(torch.version.cuda),
        "allow_tf32":torch.backends.cuda.matmul.allow_tf32,
    })


def prob_delta(candidate, reference):
    d = candidate-reference
    assert torch.isfinite(d).all()
    i = torch.unravel_index(d.abs().argmax(),d.shape)
    return {
        "max_abs":float(d.abs().max()), "rms":float(d.square().mean().sqrt()),
        "max_position":[int(q) for q in i], "exact":torch.equal(candidate, reference),
        "label_disagreements":int((candidate.argmax(-1)!=reference.argmax(-1)).sum()),
        "rows":int(candidate[...,0].numel()),
    }


def receipt_source(work, path, arm):
    row = fit.read(work/f"graph-{arm}.json")
    assert row["protocol"]==PROTOCOL and row["arm"]==arm and row["manifest_sha256"]==fit.prior.file_hash(path)
    return row


def load(work, path, arm, age, need_optimizer=False):
    raw = receipt_source(work,path,arm)
    artifact = work/f"{arm}-{age}.pt"
    assert fit.prior.file_hash(artifact)==raw["checkpoint_sha256"][str(age)]
    state = torch.load(artifact, map_location="cuda", weights_only=True)
    assert (state["arm"],state["age"],state["manifest_sha256"])==(arm,age,fit.prior.file_hash(path))
    net = fit.make(SEED,arm,"cuda")
    net.load_state_dict(state["model"])
    opt = None
    if need_optimizer:
        opt = optimizer(net)
        opt.load_state_dict(state["optimizer"])
        assert {int(row["step"]) for row in opt.state.values()} == {age}
    return net,opt


@contextmanager
def routing(net, reference=None, policy="free", record=True):
    saved, trace = [], []
    assert reference is None or len(reference) == len(net.memory_layers)
    for i,layer in enumerate(net.memory_layers):
        router = layer.router
        original = router.forward
        teacher = None if reference is None else reference[i][0]
        def forward(self, q, keys, support_ids=None, original=original, teacher=teacher):
            free = original(q,keys,support_ids)
            route = free
            if teacher is not None:
                assert teacher.shape == free.indices.shape
                if policy == "order":
                    same = (free.indices.sort(-1).values==teacher.sort(-1).values).all(-1,keepdim=True)
                    use = torch.where(same,teacher,free.indices)
                else:
                    assert policy=="force"
                    use = teacher
                scores = pairwise_scores(q,keys,self.metric).gather(-1,use)
                weights = (scores/max(float(self.temperature),1e-8)).softmax(-1)
                route = RouteResult(use,weights,scores,keys.shape[0])
            if record:
                with torch.no_grad():
                    ranks = pairwise_scores(q.detach(),keys.detach(),self.metric).topk(int(self.top_k)+1).values
                    trace.append((route.indices.detach(),ranks[:,-2]-ranks[:,-1]))
            return route
        saved.append((router,original))
        router.forward = MethodType(forward,router)
    try:
        yield trace
    finally:
        for router, original in saved:
            router.forward = original


def route_deltas(alternate, baseline):
    decomp = []
    for (other,_), (ref,gap) in zip(alternate,baseline,strict=True):
        different = (other!=ref).any(-1)
        changed = (other.sort(-1).values!=ref.sort(-1).values).any(-1)
        order = different & ~changed
        decomp.append({
            "tokens":ref.shape[0],"order_only":int(order.sum()),"membership_changed":int(changed.sum()),
            "baseline_minimum_gap":float(gap.min()),
            "baseline_median_gap_with_membership_change":float(gap[changed].median()) if changed.any() else None,
            "baseline_median_gap_without_membership_change":float(gap[~changed].median()) if (~changed).any() else None,
        })
    return decomp


@torch.inference_mode()
def evaluate(net, tokens, reference=None, policy="free", record=True):
    scores, tapes = [], []
    for i,batch in enumerate(tokens.split(64)):
        teacher = None if reference is None else reference[i]
        with routing(net,teacher,policy,record) as routes:
            scores.append(net(batch)[:, -1, :fit.prior.OPTIONS].float().log_softmax(-1))
        tapes.append(routes)
    return torch.cat(scores),tapes


def named_values(net, gradients=False):
    return {name:(p.grad if gradients else p).detach().clone() for name,p in net.named_parameters()}


def grouped_delta(candidate, reference):
    assert candidate.keys()==reference.keys()
    categories = {"value_parameters": [], "routing_keys": [], "gate_parameters": [], "backbone": []}
    for k,v in candidate.items():
        if ".experts.values" in k or ".global_value" in k:
            name = "value_parameters"
        elif k.startswith("memory_layers.") and k.endswith(".keys"):
            name = "routing_keys"
        elif ".gate." in k:
            name = "gate_parameters"
        else:
            name = "backbone"
        categories[name].append((v.reshape(-1),reference[k].reshape(-1)))
    return {k:fit.discrepancy(torch.cat([a for a,_ in pairs]),torch.cat([b for _,b in pairs]))
            for k,pairs in categories.items() if pairs}



def model_fixture(training):
    """Keep actual checkpoint inputs and router integration in the CPU gate."""
    (x,y), _ = fit.prior.data_for(SEED,training,"cpu")
    nets = {arm: fit.make(SEED,arm,"cpu") for arm in NATIVE}
    opt = {arm:torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01,foreach=False,fused=False)
           for arm,net in nets.items()}
    initial, route = evaluate(nets["advanced"],x[0])
    order,_ = evaluate(nets["advanced"],x[0],route,"order",False)
    forced,_ = evaluate(nets["advanced"],x[0],route,"force",False)
    assert torch.equal(initial,order) and torch.equal(initial,forced)
    ticks = []
    for t in range(4):
        logits = {a:train_once(net,opt[a],x[t],y[t],record=False)[0] for a,net in nets.items()}
        assert torch.equal(logits["advanced"],logits["advanced_repeat"])
        ticks.append({a:fit.discrepancy(z,logits["advanced"]) for a,z in logits.items()})
    quality = {a:evaluate(net,x[4],record=False)[0] for a,net in nets.items()}
    assert torch.equal(quality["advanced"],quality["advanced_repeat"])
    return {
        "forcing_reference_routes_preserves_logits": True,
        "advanced_repeat_exact_after_four_updates": True,
        "train_query_logit_discrepancies": ticks,
        "independent_next_batch_after_four_steps": {
            a:prob_delta(p,quality["advanced"]) for a,p in quality.items()
        },
    }

def snapshots(work,path,tokens):
    fields = {}
    for age in AGES:
        ref,_ = load(work,path,"advanced",age)
        base,tape = evaluate(ref,tokens)
        state = named_values(ref)
        comparisons = {}
        for arm in NATIVE[1:]:
            other,_ = load(work,path,arm,age)
            live,selected = evaluate(other,tokens)
            alt_operator = "advanced" if arm=="advanced_repeat" else arm
            set_expression(ref,alt_operator,alt_operator)
            same_weights,_ = evaluate(ref,tokens,record=False)
            set_expression(other,"advanced","advanced")
            advanced_alt,_ = evaluate(other,tokens,record=False)
            ordered,_ = evaluate(other,tokens,tape,"order",False)
            forced,_ = evaluate(other,tokens,tape,"force",False)
            comparisons[arm] = {
                "parameter_delta":grouped_delta(named_values(other),state),
                "native_vs_advanced":prob_delta(live,base),
                "alternative_operator_at_reference_weights":prob_delta(same_weights,base),
                "weight_delta_under_common_operator":prob_delta(advanced_alt,base),
                "reorder_unchanged_sets_vs_free_common_operator":prob_delta(ordered,advanced_alt),
                "forced_order_and_membership_vs_free_common_operator":prob_delta(forced,advanced_alt),
                "residual_against_advanced_after_forcing_full_routes":prob_delta(forced,base),
                "each_batch_and_layer_route_changes": [route_deltas(w,z) for w,z in zip(selected,tape,strict=True)],
            }
        fields[str(age)] = comparisons
    return fields


def train_once(net,opt,tokens,labels,reference=None,record=True):
    opt.zero_grad(set_to_none=True)
    with routing(net,reference,"force" if reference is not None else "free",record) as tape:
        score = net(tokens)[:, -1, :fit.prior.OPTIONS]
        loss = cross_entropy(score,labels)
        loss.backward()
    opt.step()
    return score.detach(),tape


def single_steps(work,path,x,y):
    out = {}
    for age in ONE_STEP_AGES:
        initial,_ = load(work,path,"advanced",age)
        origin = named_values(initial)
        arms = {}
        for f,b in FORWARD_BACKWARD:
            net,opt = load(work,path,"advanced",age,True)
            if f!="advanced" or b!="advanced":
                set_expression(net,f,b)
            z,tape = train_once(net,opt,x[age],y[age])
            update = {p:v-origin[p] for p,v in named_values(net).items()}
            grads = named_values(net,True)
            if (f,b)==("advanced","advanced"):
                base_score,base_tape,base_update,base_grads = z,tape,update,grads
            arms[f"{f}/{b}"] = {
                "last_query_logit_discrepancy":fit.discrepancy(z,base_score),
                "routing_change":route_deltas(tape,base_tape),
                "gradient_discrepancy":grouped_delta(grads,base_grads),
                "optimizer_update_discrepancy":grouped_delta(update,base_update),
            }
        out[str(age)] = arms
    return out


def forks(work,path,x,y,held):
    result = {}
    for age in FORK_AGES:
        ref,ref_opt = load(work,path,"advanced",age,True)
        branch = {variant:load(work,path,"advanced",age,True) for variant in FORK_VARIANTS}
        for (forward,backward,_),(active,_) in branch.items():
            set_expression(active,forward,backward)
        checkpoints = {}
        for step in range(1,max(FORK_TICKS)+1):
            i = age+step-1
            _,tape = train_once(ref,ref_opt,x[i],y[i])
            routes = {name:train_once(net,opt,x[i],y[i],tape if name[2]=="forced" else None)[1]
                      for name,(net,opt) in branch.items()}
            if step not in FORK_TICKS:
                continue
            z,_ = evaluate(ref,held,record=False)
            baseline = named_values(ref)
            checks = {}
            for (forward,backward,policy),(net,opt) in branch.items():
                # Measure accumulated state drift with one common evaluator.
                set_expression(net,"advanced","advanced")
                p,_ = evaluate(net,held,record=False)
                set_expression(net,forward,backward)
                checks[f"{forward}/{backward}/{policy}"] = {
                    "common_evaluator_vs_advanced":prob_delta(p,z),
                    "parameters_vs_advanced":grouped_delta(named_values(net),baseline),
                    "training_batch_route_changes":route_deltas(routes[forward,backward,policy],tape),
                }
                assert {int(v["step"]) for v in opt.state.values()} == {age+step}
            checkpoints[str(step)] = checks
        result[str(age)] = checkpoints
    return result


def diagnose(work):
    path,lock,training = preflight(work)
    assert torch.cuda.get_device_name() == "NVIDIA L4"
    torch.set_float32_matmul_precision("highest")
    (x,y),_ = fit.prior.data_for(SEED,training,"cuda")
    pins,panels = fit.quality_data("cuda")
    assert pins==lock["quality_hashes"]
    held=panels[FOCUS_WIDTH][FOCUS][0]
    acquired={}
    for arm in NATIVE:
        raw=receipt_source(work,path,arm)
        file=work/f"new-{arm}.npz"
        assert fit.prior.file_hash(file)==raw["new_logprob_sha256"]
        with np.load(file) as f:
            acquired[arm]={k:torch.from_numpy(v.copy()) for k,v in f.items()}
    final={a:{w:prob_delta(v,z) for w,z in acquired["advanced"].items() for v in (acquired[a][w],)}
           for a in NATIVE[1:]}
    fit.prior.write_json(work/"localization.json", {
        "protocol":PROTOCOL, "manifest_sha256":fit.prior.file_hash(path),
        "graph_receipts_sha256":{a:fit.prior.file_hash(work/f"graph-{a}.json") for a in NATIVE},
        "final_full_panel_vs_new_advanced":final,
        "exact_final_repeat":all(q["exact"] for q in final["advanced_repeat"].values()),
        "graph_checkpoint_heldout_trace":snapshots(work,path,held),
        "same_checkpoint_single_eager_train_step":single_steps(work,path,x,y),
        "controlled_eager_accumulation":forks(work,path,x,y,held[:lock["fork_probe_episodes"]]),
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","fixture","fit","diagnose"))
    p.add_argument("work",type=Path)
    p.add_argument("--collected",type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--arm",choices=NATIVE)
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.phase=="freeze":
        freeze(a.work,a.collected)
    elif a.phase=="fixture":
        path,_,training = preflight(a.work)
        fixture(a.work,path,training,a.device)
    elif a.phase=="fit":
        graph_fit(a.work,a.arm)
    else:
        diagnose(a.work)
