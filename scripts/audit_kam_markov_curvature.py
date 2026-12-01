#!/usr/bin/env python3
"""Compare exact Hessian and generalized Gauss–Newton actions on small saved models."""

import argparse
from itertools import product
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from kam.data.markov_induction import episodes
from kam.transformer.layers import RMSNorm
from kam_learning_dynamics_markov import SEEDS, STATES, construct, hash_file, route_capture
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld10-markov-curvature-v1"
ARMS = ("T0", "T1", "K1")
AGES = (0, 1024)
BATCH = 8
WIDTH = 32
PANEL = 584381
LANCZOS_STEPS = 14
TRACE_PROBES = 8


def material():
    return episodes(split="test", seed=PANEL, batch=0, rows=BATCH, states=STATES,
                    width=WIDTH, concentration=.5)


def freeze(work, prior):
    original = prior / "ld-markov-manifest.json"
    rejected = set(read(original)["evaluation"]["validation_matrix_sha256"])
    stored = {}
    for seed, arm in product(SEEDS, ARMS):
        identity = f"{seed}-{arm}"
        p = prior / f"ld-markov-{identity}.json"
        data = read(p)
        assert data["manifest_sha256"] == hash_file(original)
        rejected.update(x for group in data["test"].values() for x in group["matrix_sha256"])
        snapshots = {str(row["step"]): row["snapshot_sha256"] for row in data["validation"] if row["step"] in AGES}
        assert len(snapshots) == len(AGES)
        for age, want in snapshots.items():
            assert hash_file(prior / "snapshots" / identity / f"{age}.pt") == want
        stored[identity] = {"receipt": hash_file(p), "snapshots": snapshots}
    ids = list(material().matrix_ids())
    assert not set(ids) & rejected and len(set(ids)) == BATCH
    write_json(work / "markov-curvature-manifest.json", {
        "protocol": PROTOCOL, "source_sha256": hash_file(Path(__file__)), "parent": hash_file(original),
        "fits": stored, "matrix_ids": ids, "width": WIDTH, "iterations": LANCZOS_STEPS,
        "trace_probes": TRACE_PROBES, "ages": AGES, "uses_actual_next_tokens": True,
    })


def flatten(tensors, parameters):
    return torch.cat([(p.new_zeros(p.shape) if g is None else g).reshape(-1)
                      for p, g in zip(parameters, tensors, strict=True)])


def actions(logits, labels, parameters):
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.reshape(-1))
    gradient = torch.autograd.grad(loss, parameters, create_graph=True, allow_unused=True)
    carrier = torch.zeros_like(logits, requires_grad=True)
    transposed = torch.autograd.grad(logits, parameters, grad_outputs=carrier, create_graph=True, allow_unused=True)
    p = logits.detach().softmax(dim=-1)
    targets = labels.numel()

    def hessian(v):
        traded = (flatten(gradient, parameters) * v).sum()
        grads = torch.autograd.grad(traded, parameters, retain_graph=True, allow_unused=True)
        return flatten(grads, parameters)

    def ggn(v):
        jv = torch.autograd.grad((flatten(transposed, parameters) * v).sum(), carrier, retain_graph=True)[0]
        fisher = p * (jv - (p * jv).sum(dim=-1, keepdim=True)) / targets
        result = torch.autograd.grad(logits, parameters, grad_outputs=fisher, retain_graph=True, allow_unused=True)
        return flatten(result, parameters)

    return float(loss.detach()), hessian, ggn


def lanczos(operator, start):
    basis = []
    projected = []
    guess = F.normalize(start, dim=0)
    for _ in range(LANCZOS_STEPS):
        basis.append(guess)
        action = operator(guess)
        projected.append(action)
        vectors = torch.stack(basis)
        remainder = action - (vectors @ action) @ vectors
        remainder = remainder - (vectors @ remainder) @ vectors
        length = remainder.norm()
        if length < 1e-12:
            break
        guess = remainder / length
    all_actions = torch.stack(projected).T
    restricted = vectors @ all_actions
    w, v = torch.linalg.eigh((restricted + restricted.T) / 2)
    chosen = torch.stack((v[:,0], v[:,-1]), dim=1)
    result = all_actions @ chosen - (vectors.T @ chosen) * torch.stack((w[0], w[-1]))
    return {"min_max_ritz": [float(w[0]), float(w[-1])], "min_max_residual": result.norm(dim=0).tolist(),
            "orthogonality_max_error": float((vectors @ vectors.T - torch.eye(len(vectors), dtype=vectors.dtype)).abs().max())}


def checked_difference(model, x, y, parameters, vector):
    parts = vector.split(tuple(p.numel() for p in parameters))
    reference = [p.detach().clone() for p in parameters]
    def shifted(scale):
        with torch.no_grad():
            for p, q, v in zip(parameters, reference, parts, strict=True):
                p.copy_(q + v.view_as(p) * scale)
        with route_capture(model) as route:
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        gradient = torch.autograd.grad(loss, parameters, allow_unused=True)
        active = [tuple(indices.sort(dim=-1).values.flatten().tolist()) for indices, _ in route]
        return flatten(gradient, parameters), active

    center = shifted(0)[1]
    try:
        for eps in (1e-4, 2e-5, 4e-6, 8e-7):
            plus, plus_route = shifted(eps)
            minus, minus_route = shifted(-eps)
            if plus_route == minus_route == center:
                return (plus - minus) / (2 * eps), eps
        raise ValueError("No checked finite-difference step preserves the active support sets.")
    finally:
        shifted(0)


def mathematical_fixture():
    z = torch.tensor([.4, -.7], dtype=torch.float64, requires_grad=True)
    logits = (z[0] * z[1] * torch.tensor([1., -1.], dtype=z.dtype)).view(1, 1, 2)
    label = torch.tensor([[1]])
    _, hx, gx = actions(logits, label, (z,))
    direction = torch.tensor([.7, -.2], dtype=z.dtype)
    j = torch.autograd.functional.jacobian(lambda x: x.prod() * x.new_tensor([1., -1.]), z)
    exact_h = torch.autograd.functional.hessian(
        lambda x: F.cross_entropy((x.prod() * x.new_tensor([1., -1.])).view(1, 2), label.view(-1)), z)
    p = logits.detach().view(-1).softmax(dim=0)
    exact_g = j.T @ (p.diag() - p[:, None]*p[None, :]) @ j
    torch.testing.assert_close(hx(direction), exact_h @ direction)
    torch.testing.assert_close(gx(direction), exact_g @ direction)
    assert (exact_h - exact_g).norm() > .01


def promote_normalization(model, x):
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        native = model(x)
        def norm(module, states):
            scale = states.square().mean(dim=-1, keepdim=True).add(module.eps).rsqrt()
            return states * scale * module.weight

        for module in model.modules():
            if isinstance(module, RMSNorm):
                module.forward = MethodType(norm, module)
        drift = float((model(x)-native).abs().max())
    assert drift <= 1e-5, drift
    return drift


def run(work, prior, seed):
    torch.set_num_threads(1)
    mathematical_fixture()
    marker = work / "markov-curvature-manifest.json"
    lock = read(marker)
    assert lock["source_sha256"] == hash_file(Path(__file__)) and lock["protocol"] == PROTOCOL
    assert lock["parent"] == hash_file(prior / "ld-markov-manifest.json")
    m = material()
    assert list(m.matrix_ids()) == lock["matrix_ids"]
    x, y = torch.tensor(m.symbols[:, :-1]), torch.tensor(m.symbols[:, 1:])
    rng = torch.Generator().manual_seed(PANEL)
    result = {}
    for arm in ARMS:
        name = f"{seed}-{arm}"
        assert lock["fits"][name]["receipt"] == hash_file(prior / f"ld-markov-{name}.json")
        for age in AGES:
            p = prior / "snapshots" / name / f"{age}.pt"
            assert lock["fits"][name]["snapshots"][str(age)] == hash_file(p)
            state = torch.load(p, map_location="cpu", weights_only=True)
            assert state["step"] == age
            model = construct(seed, arm, torch.device("cpu")).double()
            model.load_state_dict(state["model"])
            model.eval()
            for layer in model.memory_layers:
                layer.router.validate_generated_indices = False
            drift = promote_normalization(model, x)
            parameters = tuple(p for p in model.parameters() if p.requires_grad)
            count = sum(p.numel() for p in parameters)
            direction = F.normalize(torch.randn(count, generator=rng, dtype=torch.float64), dim=0)
            probe = 2*torch.randint(0, 2, (TRACE_PROBES, count), generator=rng).double()-1
            with sdpa_kernel(SDPBackend.MATH):
                fd, epsilon = checked_difference(model, x, y, parameters, direction)
                loss, hessian, ggn = actions(model(x), y, parameters)
                response = hessian(direction)
                error = float((response-fd).norm() / response.norm().clamp_min(1e-12))
                assert error <= 1e-4, (name, age, error)
                record = {"parameters": count, "loss": loss, "finite_difference_relative_error": error,
                          "finite_difference_epsilon": epsilon, "normalization_promotion_max_logit_delta": drift}
                for op, label in ((hessian,"hessian"),(ggn,"ggn")):
                    eig = lanczos(op, direction)
                    trace = [float(v @ op(v)) for v in probe]
                    eig["trace_samples"] = trace
                    eig["trace_mean"] = float(np.mean(trace))
                    record[label] = eig
                result.setdefault(arm,{})[str(age)] = record
    write_json(work / f"markov-curvature-{seed}.json", {"protocol": PROTOCOL, "manifest": hash_file(marker),
               "seed": seed, "torch": str(torch.__version__), "results": result})


def summary(work, output):
    p = work / "markov-curvature-manifest.json"
    lock = read(p)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == hash_file(Path(__file__))
    raw = {p.stem: hash_file(p)}
    findings = {}
    for seed in SEEDS:
        f = work / f"markov-curvature-{seed}.json"
        r = read(f)
        assert r["protocol"] == PROTOCOL and r["manifest"] == hash_file(p) and r["seed"] == seed
        raw[f.stem] = hash_file(f)
        findings[str(seed)] = r["results"]
    write_json(output, {"protocol": PROTOCOL, "raw_sha256": raw, "findings": findings})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("fixture","freeze","run","summary"))
    p.add_argument("work", type=Path)
    p.add_argument("--prior", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS)
    a = p.parse_args()
    if a.phase == "fixture":
        mathematical_fixture()
    elif a.phase == "freeze":
        freeze(a.work, a.prior)
    elif a.phase == "run":
        run(a.work, a.prior, a.seed)
    else:
        summary(a.work, a.output)
