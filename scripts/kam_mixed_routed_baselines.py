#!/usr/bin/env python3
"""Compare gated full-key, product-key, and selected GELU expert residuals."""
import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from audit_kam_mixed_support_use import turn_off
from kam.data.markov_induction import posterior_predictive
from kam.memory.baselines import MixtureOfExpertsMemory
from kam.memory.experts import VectorExperts
from kam.memory.gates import ZeroInitGate
from kam.memory.interface import RouteResult
from kam.memory.routers import ExactTopKRouter, ProductKeyRouter, routing_diagnostics
from kam_math_kl_protocol import write_json
from kam_mixed_arithmetic_match import counts as backbone_counts
from kam_mixed_capability_acquisition import (
    ALPHA, D, OPTIONS, ROOT, STEP_BATCH, STEPS, TASKS, WIDTH, bundle_hash, file_hash, generate, measure, model,
)
from kam_mixed_rotary_replication import SOURCES as ROTARY_SOURCES, rotary
from prepare_kam_qasper_sufficiency import read
from summarize_kam_mixed_rotary_replication import paired_intervals

PROTOCOL = "kam-ld00-06-routed-baselines-v1"
ARMS = ("K1", "PKM", "MoE", "T1")
SEEDS = (944137, 944143, 944153, 944161, 944171)
WIDTHS = (48, 80, 112)
PANEL = 512
BOOK_A, BOOK_B, PK_TOP = 7, 8, 4
EXPERTS, HIDDEN, MOE_TOP = 4, 7, 2
SOURCES = (*ROTARY_SOURCES, "kam/memory/baselines.py", "scripts/kam_mixed_arithmetic_match.py",
           "scripts/summarize_kam_mixed_rotary_replication.py", "scripts/kam_mixed_routed_baselines.py")


class ProductKeyResidual(nn.Module):
    """Same gated vector read as K1, with separate rectangular key factors."""

    def __init__(self, width, seed):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        a, b = (torch.randn(size, width // 2, generator=generator) for size in (BOOK_A, BOOK_B))
        self.codebook_a = nn.Parameter(F.normalize(a, dim=-1) / 2**.5)
        self.codebook_b = nn.Parameter(F.normalize(b, dim=-1) / 2**.5)
        self.router = ProductKeyRouter(top_k=PK_TOP)
        self.experts = VectorExperts(BOOK_A * BOOK_B, width)
        self.global_value = nn.Parameter(torch.zeros(width))
        self.gate = ZeroInitGate()

    @property
    def active_parameters_per_token(self):
        return PK_TOP * self.codebook_a.shape[-1] * 2

    def route(self, query, *, return_diagnostics=False):
        route = self.router(query, self.codebook_a, self.codebook_b)
        if return_diagnostics:
            route.diagnostics.update(routing_diagnostics(route, route.num_supports))
        return route

    def forward(self, query, return_diagnostics=False):
        route = self.route(query, return_diagnostics=return_diagnostics)
        read = self.gate(self.experts(query, route) + self.global_value).reshape_as(query)
        return (read, route.diagnostics) if return_diagnostics else read


class SelectedMoEResidual(MixtureOfExpertsMemory):
    """Reuse the repository's MoE weights but contract only selected experts."""

    def __init__(self, width):
        super().__init__(width, num_experts=EXPERTS, top_k=MOE_TOP, d_hidden=HIDDEN)
        self.global_value = nn.Parameter(torch.zeros(width))
        self.gate = ZeroInitGate()

    def route(self, query, *, return_diagnostics=False):
        scores, indices = self.router(query.reshape(-1, query.shape[-1])).topk(self.top_k, dim=-1)
        route = RouteResult(indices, scores.softmax(dim=-1), scores, self.num_experts)
        route.validate(tokens=scores.shape[0], top_k=self.top_k)
        if return_diagnostics:
            route.diagnostics.update(routing_diagnostics(route, route.num_supports))
        return route

    def expert_linear(self, x, indices, layer):
        linear = [expert[layer] for expert in self.experts]
        weight = torch.stack([item.weight for item in linear])[indices]
        bias = torch.stack([item.bias for item in linear])[indices]
        return (weight @ x.unsqueeze(-1)).squeeze(-1) + bias

    def selected_read(self, query, route):
        flat = query.reshape(-1, query.shape[-1])
        latent = F.gelu(self.expert_linear(flat[:, None], route.indices, 0))
        local = self.expert_linear(latent, route.indices, 2)
        return (route.weights.unsqueeze(-1) * local).sum(1).reshape_as(query)

    def forward(self, query, return_diagnostics=False):
        route = self.route(query, return_diagnostics=return_diagnostics)
        read = self.gate(self.selected_read(query, route) + self.global_value)
        return (read, route.diagnostics) if return_diagnostics else read


def make(seed, arm, device):
    if arm in ("K1", "T1"):
        net = model(seed, arm, "cpu")
    else:
        net = model(seed, "T0", "cpu")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for layer in range(len(net.blocks)):
                branch = ProductKeyResidual(D, seed+layer) if arm == "PKM" else SelectedMoEResidual(D)
                net.memory_layers.append(branch)
    rotary(net, "cpu")
    return net.to(device)


def account(net, arm):
    memory = {
        "PKM": (BOOK_A*BOOK_B, PK_TOP, (BOOK_A+BOOK_B)*D//2, 0, PK_TOP*D,
                (BOOK_A+BOOK_B)*D//2, PK_TOP*D, BOOK_A*BOOK_B, 0),
        "MoE": (EXPERTS, MOE_TOP, EXPERTS*D, MOE_TOP*2*D*HIDDEN, MOE_TOP*D,
                EXPERTS*(D+1), MOE_TOP*(2*D*HIDDEN+HIDDEN+D), 0, MOE_TOP*(HIDDEN+D)+EXPERTS),
        "T1": (0,0,0,0,0,0,0,0,0),
    }
    if arm == "K1":
        config = net.memory_layers[0].config
        n, top = config.num_supports, config.top_k
        memory["K1"] = (n, top, n*D, 0, top*D, n*D, top*D, 0, 0)
    slots, selected, route, expert, mix, route_params, selected_params, pair_adds, bias_adds = memory[arm]
    layers = len(net.memory_layers)
    n_params = sum(p.numel() for p in net.parameters())
    parts = {}
    for label, triangular in (("causal_triangle", True), ("full_attention_pairs", False)):
        core = backbone_counts(SimpleNamespace(config=net.config, memory_layers=()), WIDTH, STEP_BATCH, triangular)
        forward = core["forward_macs"] | {
            "router_dot_products": layers*STEP_BATCH*WIDTH*route,
            "selected_expert_linear_work": layers*STEP_BATCH*WIDTH*expert,
            "selected_weighted_value_reduction": layers*STEP_BATCH*WIDTH*mix,
        }
        parts[label] = {"forward_macs": forward, "estimated_train_flops": 6*sum(forward.values())}
    return {
        "stored_parameters": n_params,
        "trainable_parameters": sum(p.numel() for p in net.parameters() if p.requires_grad),
        "stored_memory_parameters_per_layer": sum(p.numel() for p in net.memory_layers[0].parameters()) if layers else 0,
        "candidate_entities_per_token_layer": slots,
        "selected_entities_per_token_layer": selected,
        "routing_parameters_in_dot_affine_scores_per_token_layer": route_params,
        "selected_read_parameters_per_token_layer": selected_params,
        "gate_and_global_parameters_per_layer": D+1 if layers else 0,
        "pair_score_additions_per_token_layer_outside_macs": pair_adds,
        "affine_bias_additions_per_token_layer_outside_macs": bias_adds,
        "contractions": parts,
    }


def batches(seed, steps, smoke=False):
    rows = generate(seed, 6600 if smoke else 6601, steps*STEP_BATCH//len(TASKS), WIDTH)
    hashes = {t: bundle_hash(*part) for t,part in zip(TASKS,rows,strict=True)}
    data = tuple(np.stack([
        part[i].reshape(steps, STEP_BATCH//len(TASKS), *part[i].shape[1:]) for part in rows
    ], axis=1).reshape(steps, STEP_BATCH, *rows[0][i].shape[1:]) for i in (0,1))
    return hashes, data


def test_panel(device=None, smoke=False):
    pins, numbers = {}, {}
    panel_seed, split, size = (944191, 6621, 16) if smoke else (944189, 6619, PANEL)
    for w in WIDTHS:
        rows = generate(panel_seed, split, size, w)
        pins[str(w)] = {t: bundle_hash(*part) for t,part in zip(TASKS,rows,strict=True)}
        if device is not None:
            transition = posterior_predictive(rows[0][0][:,1:].astype(np.int64), np.full((OPTIONS,OPTIONS),ALPHA))[:,-1]
            numbers[w] = [(torch.as_tensor(x, device=device, dtype=torch.long), y) for x,y in rows], transition
    return pins, numbers


def freeze(work):
    accounting = {a: account(make(SEEDS[0],a,"cpu"),a) for a in ARMS}
    n = accounting["K1"]["stored_parameters"]
    assert all(abs(r["stored_parameters"]/n-1) <= .005 for r in accounting.values())
    flops = {a: r["contractions"]["causal_triangle"]["estimated_train_flops"] for a,r in accounting.items()}
    targets = {a: round(STEPS*flops["K1"]/flops[a]) for a in ARMS}
    budget_fraction = {}
    for label in ("causal_triangle","full_attention_pairs"):
        full = {a: r["contractions"][label]["estimated_train_flops"] for a,r in accounting.items()}
        budget_fraction[label] = {a: targets[a]*full[a]/(STEPS*full["K1"]) for a in ARMS}
    write_json(work/"manifest.json", {
        "protocol": PROTOCOL, "sources": {p: file_hash(ROOT/p) for p in SOURCES},
        "seeds": SEEDS, "arms": ARMS, "test_hashes": test_panel()[0], "test_widths": WIDTHS,
        "smoke_hashes": test_panel(smoke=True)[0],
        "train_width": WIDTH, "episodes_per_test_cell": PANEL, "equal_updates": STEPS, "arithmetic_matched_updates": targets,
        "maximum_shared_prefix_updates": max(STEPS, *targets.values()), "accounting": accounting,
        "matched_budget_fraction_of_K1": budget_fraction, "affine_moe_reference_expert_macs_per_token_layer": EXPERTS*2*D*HIDDEN,
        "moe_dispatch": "stack and gather selected expert weights, then batched contractions; no router auxiliary loss",
        "pkm_dispatch": "rectangular codebooks, materialized additive pair scores, exact top-four",
        "runtime_scope": "checked eager paths; arithmetic matching concerns the loop, with device timing measured separately",
        "contraction_scope": "matrix and weighted sum MACs; two FLOPs per MAC and three pass estimate for training",
        "excluded_costs": ["top-k and softmax", "Cartesian score additions", "biases", "rotary and normalization",
                           "GELU and elementwise operations", "gather/stack/indexing", "optimizer", "framework overhead"],
        "optimizer": "AdamW lr 0.001, weight_decay 0.01; same rotary shell and fixed train prefix",
        "primary": "width-80 association accuracy K1 versus both route alternatives at equal labels",
        "minimum_primary_delta": .03, "minimum_positive_fit_seeds": 4,
        "secondary": ["matched analytical arithmetic versus each alternative", "width 48 and 112 all skills",
                      "native versus residual disabled", "query-token weighted and count route occupancy"],
    })


@torch.inference_mode()
def occupancy(net, panel):
    summaries = {}
    for w,(sets,_) in panel.items():
        for skill,(tokens,_) in zip(TASKS,sets,strict=True):
            by_layer = [[] for _ in net.memory_layers]
            handles = []
            for k, branch in enumerate(net.memory_layers):
                def capture(module, args, layer=k):
                    query = args[0][:,-1]
                    route = module.route(query, return_diagnostics=False)
                    assert torch.isfinite(route.weights).all()
                    by_layer[layer].append((route.indices.cpu(),route.weights.cpu(),route.num_supports))
                handles.append(branch.register_forward_pre_hook(capture))
            try:
                for batch in tokens.split(64):
                    net(batch)
            finally:
                for handle in handles:
                    handle.remove()
            out = []
            for entries in by_layer:
                slots = entries[0][2]
                indices = torch.cat([q[0] for q in entries]).flatten()
                weights = torch.cat([q[1] for q in entries]).flatten()
                count = torch.bincount(indices,minlength=slots)
                mass = torch.bincount(indices,weights=weights,minlength=slots)
                routes = []
                for v in (count,mass):
                    p = v/v.sum()
                    nz = p[p>0]
                    routes.append(float((-nz*nz.log()).sum().exp()))
                out.append({"counts": count.tolist(), "weighted_mass": mass.tolist(),
                            "effective_counts": routes[0], "effective_weighted_count": routes[1]})
            summaries.setdefault(str(w),{})[skill] = out
    return summaries


def train(work, arm, seed, device, smoke=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    manifest = work/"manifest.json"
    p = read(manifest)
    assert p["protocol"] == PROTOCOL and all(file_hash(ROOT/f) == h for f,h in p["sources"].items())
    net = make(seed,arm,device)
    assert p["accounting"][arm] == account(net,arm)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01, fused=device == "cuda")
    labels, data = batches(seed, 4 if smoke else p["maximum_shared_prefix_updates"], smoke)
    x,y = (torch.as_tensor(array, device=device, dtype=torch.long) for array in data)
    milestones = {4: ["smoke"]} if smoke else {}
    if not smoke:
        for mode, key in (("equal_updates","equal_updates"),("matched_arithmetic","arithmetic_matched_updates")):
            n = p[key] if mode == "equal_updates" else p[key][arm]
            milestones.setdefault(n,[]).append(mode)
    pins, panel = test_panel(device,smoke)
    assert pins == p["smoke_hashes" if smoke else "test_hashes"]
    outcomes, elapsed, peak = {}, 0., 0
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    for i in range(1,max(milestones)+1):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(x[i-1])[:,-1,:OPTIONS],y[i-1])
        loss.backward()
        if smoke and i <= 2:
            for branch in net.memory_layers:
                grads = [param.grad for name,param in branch.named_parameters() if name != "gate.logit"]
                assert all(g is not None for g in grads)
                assert any(torch.count_nonzero(g) for g in grads) == (i == 2)
                if i == 1:
                    assert branch.gate.logit.grad is not None and branch.gate.logit.grad != 0
        opt.step()
        if i not in milestones:
            continue
        if device == "cuda":
            torch.cuda.synchronize()
            peak = max(peak, torch.cuda.max_memory_allocated())
        elapsed += perf_counter()-started
        live = measure(net,panel,True)
        with turn_off(net):
            clamped = measure(net,panel,True)
        assert all(np.isfinite(r["nll"]) for values in live.values() for r in values.values())
        result = {"updates": i, "train_seconds": elapsed, "peak_train_allocation_bytes": peak if device=="cuda" else None,
                  "native": live, "clamped": clamped, "routes": occupancy(net,panel)}
        outcomes.update({mode: result for mode in milestones[i]})
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
    name = ("smoke-" if smoke else "") + f"ld-routed-baseline-{arm}-{seed}"
    write_json(work/f"{name}.json", {
        "protocol": PROTOCOL, "manifest_sha256": file_hash(manifest), "arm": arm, "seed": seed,
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu", "torch": torch.__version__,
        "training_prefix": labels, "outcomes": outcomes,
    })


def fixtures():
    net = {a: make(SEEDS[0],a,"cpu") for a in ARMS}
    q = torch.randint(0,OPTIONS,(4,WIDTH),generator=torch.Generator().manual_seed(7221))
    torch.testing.assert_close(net["K1"](q),net["PKM"](q),rtol=0.,atol=0.)
    torch.testing.assert_close(net["K1"](q),net["MoE"](q),rtol=0.,atol=0.)
    with torch.no_grad():
        for arm in ("K1","PKM","MoE"):
            traced, diagnostics = net[arm](q, return_diagnostics=True)
            torch.testing.assert_close(traced,net[arm](q),rtol=0.,atol=0.)
            assert len(diagnostics) == len(net[arm].memory_layers)
    x = torch.randn(31,D,dtype=torch.float64,generator=torch.Generator().manual_seed(7223))
    pkm = net["PKM"].memory_layers[0].double()
    actual = pkm.route(x)
    pair = torch.cat((pkm.codebook_a[:,None].expand(-1,BOOK_B,-1),pkm.codebook_b.expand(BOOK_A,-1,-1)),dim=-1).flatten(0,1)
    expected = ExactTopKRouter(PK_TOP)(x,pair)
    assert torch.equal(actual.indices,expected.indices)
    torch.testing.assert_close(actual.scores,expected.scores,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(actual.weights,expected.weights,rtol=1e-12,atol=1e-12)
    moe = net["MoE"].memory_layers[0].double()
    xd = x.clone().requires_grad_()
    xs = x.clone().requires_grad_()
    ref = MixtureOfExpertsMemory.forward(moe,xd)
    sparse = moe.selected_read(xs, moe.route(xs))
    torch.testing.assert_close(ref,sparse,rtol=1e-12,atol=1e-12)
    params = tuple(moe.experts.parameters())+tuple(moe.router.parameters())
    d_ref = torch.autograd.grad(ref.square().sum(),(xd,*params))
    d_sel = torch.autograd.grad(sparse.square().sum(),(xs,*params))
    for a,b in zip(d_ref,d_sel,strict=True):
        torch.testing.assert_close(a,b,rtol=1e-12,atol=1e-12)
    return {
        "test_rows": len(x), "zero_gate_logits_bitwise_equal": True,
        "diagnostic_toggle_logit_parity": True, "product_key_indices_equal": True,
        "product_key_score_max_error": float((actual.scores-expected.scores).abs().max().detach()),
        "moe_selected_forward_max_error": float((ref-sparse).abs().max().detach()),
        "moe_largest_gradient_error": max(float((a-b).abs().max()) for a,b in zip(d_ref,d_sel,strict=True)),
    }


def summary(work, output, archive):
    manifest = work/"manifest.json"
    p = read(manifest)
    assert p["protocol"] == PROTOCOL
    rows, bodies, hashes = {}, {}, {}
    for seed in SEEDS:
        for arm in ARMS:
            name = f"ld-routed-baseline-{arm}-{seed}"
            path = work/f"{name}.json"
            r = read(path)
            assert (r["protocol"],r["manifest_sha256"],r["arm"],r["seed"]) == (PROTOCOL,file_hash(manifest),arm,seed)
            assert r["training_prefix"] == rows.get((seed,"K1"),r)["training_prefix"]
            assert r["outcomes"]["equal_updates"]["updates"] == p["equal_updates"]
            assert r["outcomes"]["matched_arithmetic"]["updates"] == p["arithmetic_matched_updates"][arm]
            rows[seed,arm], bodies[name], hashes[name] = r, path.read_text(), file_hash(path)
    devices = {row["device"] for row in rows.values()}
    assert len(devices) == 1

    def accuracy(arm, mode, field):
        m = np.asarray([rows[s,arm]["outcomes"][mode][field]["80"]["association"]["right"] for s in SEEDS], dtype=float)
        assert m.shape == (len(SEEDS),PANEL)
        return m

    variants = {}
    for mode in ("equal_updates","matched_arithmetic"):
        seen = {a: accuracy(a,mode,"native") for a in ARMS}
        variants[mode] = {
            "mean_accuracy": {a: float(v.mean()) for a,v in seen.items()},
            "K1_minus": {a: paired_intervals(seen["K1"]-v,944201) for a,v in seen.items() if a != "K1"},
            "native_minus_clamped": {a: paired_intervals(v-accuracy(a,mode,"clamped"),944201)
                                     for a,v in seen.items() if a != "T1"},
            "resources": {a: [{k: rows[s,a]["outcomes"][mode][k] for k in
                               ("updates","train_seconds","peak_train_allocation_bytes")} for s in SEEDS] for a in ARMS},
        }
    primary = variants["equal_updates"]["K1_minus"]
    passed = all(primary[a]["delta"] >= p["minimum_primary_delta"]
                 and primary[a]["paired_seed_and_episode_interval"][0] > 0
                 and sum(z>0 for z in primary[a]["per_seed"]) >= p["minimum_positive_fit_seeds"]
                 for a in ("PKM","MoE"))
    write_json(output, {"protocol": PROTOCOL+"-summary", "manifest_sha256": file_hash(manifest),
                        "raw_sha256": hashes, "device": next(iter(devices)), "estimated_accounting": p["accounting"],
                        "outcomes": variants, "specificity_gate_passed": passed})
    archive.write_bytes(gzip.compress((json.dumps(bodies,sort_keys=True,separators=(",",":"))+"\n").encode(),mtime=0))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("freeze","smoke","run","summary"))
    cli.add_argument("work",type=Path)
    cli.add_argument("--arm",choices=ARMS)
    cli.add_argument("--seed",type=int,choices=SEEDS,default=SEEDS[0])
    cli.add_argument("--device",choices=("cuda","cpu"),default="cpu")
    cli.add_argument("--output",type=Path)
    cli.add_argument("--archive",type=Path)
    a = cli.parse_args()
    a.work.mkdir(parents=True,exist_ok=True)
    if a.phase == "freeze":
        freeze(a.work)
    elif a.phase == "smoke":
        torch.set_num_threads(1)
        record = fixtures()
        for arm in ARMS:
            train(a.work,arm,a.seed,"cpu",smoke=True)
        write_json(a.work/"smoke.json", record | {"manifest_sha256": file_hash(a.work/"manifest.json"),
                                                 "arms_with_finite_four_update_smoke": ARMS,
                                                 "zero_then_nonzero_branch_gradients": True})
    elif a.phase == "run":
        train(a.work,a.arm,a.seed,a.device)
    else:
        summary(a.work,a.output,a.archive)
