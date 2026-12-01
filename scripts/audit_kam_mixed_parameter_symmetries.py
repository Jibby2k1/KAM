#!/usr/bin/env python3
"""Replay output-preserving parameter changes on the pinned mixed rotary checkpoints."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import cross_entropy

from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import D, OPTIONS, ROOT, TASKS, bundle_hash, file_hash, generate, model
from kam_mixed_rotary_replication import PROTOCOL as FIT_PROTOCOL, SEEDS, rotary
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld10-mixed-parameter-symmetries-v1"
ARMS = ("K1", "T1")
WIDTHS = (48, 112)
SCALE = 4.0
PANEL = 16
SEED = 876631
TOLERANCE = 1e-8


def panel(device):
    data, hashes = {}, {}
    for width in WIDTHS:
        rows = generate(SEED, 5099, PANEL, width)
        data[width] = tuple(torch.cat([torch.as_tensor(v[i], device=device, dtype=torch.long)
                                       for v in rows]) for i in (0, 1))
        hashes[str(width)] = {task: bundle_hash(*row) for task, row in zip(TASKS, rows, strict=True)}
    return data, hashes


def deformations(arm):
    names = ["reciprocal-query-key"]
    if arm == "K1":
        names.extend(("translate-bank-keys", "offset-bank-values", "rescale-bank-gate"))
    return names


@torch.no_grad()
def deform(net, name):
    if name == "reciprocal-query-key":
        for block in net.blocks:
            attention = block.attn.original
            for p in (attention.in_proj_weight, attention.in_proj_bias):
                p[:D].mul_(SCALE)
                p[D:2*D].div_(SCALE)
        return
    for index, bank in enumerate(net.memory_layers):
        shift = torch.linspace(-1, 1, D, dtype=bank.keys.dtype, device=bank.keys.device) * ((index + 1) / 32)
        if name == "translate-bank-keys":
            assert bank.config.metric == "dot"
            bank.keys.add_(shift)
        elif name == "offset-bank-values":
            bank.experts.values.add_(shift)
            bank.global_value.sub_(shift)
        else:
            assert name == "rescale-bank-gate"
            bank.experts.values.mul_(SCALE)
            bank.global_value.mul_(SCALE)
            bank.gate.logit.copy_(torch.atanh(bank.gate.scale / SCALE))


@torch.inference_mode()
def predictions(net, data):
    routes = {width: [] for width in WIDTHS}
    logits = {}
    for width, (x, _) in data.items():
        def capture(_module, _inputs, route):
            routes[width].append(route.indices.sort(dim=-1).values)

        handles = [memory.router.register_forward_hook(capture) for memory in net.memory_layers]
        try:
            logits[width] = net(x)[:, -1, :OPTIONS]
        finally:
            for handle in handles:
                handle.remove()
    return logits, routes


def relative_error(actual, expected):
    difference = float((actual - expected).norm())
    denominator = float(expected.norm())
    return difference / denominator if denominator else difference


def qk_curvature(net, data, direction):
    x, target = data[48]
    weight = net.blocks[0].attn.original.in_proj_weight
    loss = cross_entropy(net(x)[:, -1, :OPTIONS], target)
    grad = torch.autograd.grad(loss, weight, create_graph=True)[0]
    values = {}
    for block, select in (("q", slice(0, D)), ("k", slice(D, 2*D))):
        product = (grad[select] * direction).sum()
        hvp = torch.autograd.grad(product, weight, retain_graph=block == "q")[0][select]
        values[block] = {
            "gradient_norm": float(grad[select].detach().norm()),
            "basis_direction_curvature": float((hvp * direction).sum()),
        }
    return values


def gauge_gradients(net, data):
    x, target = data[48]
    loss = cross_entropy(net(x)[:, -1, :OPTIONS], target)
    output = []
    for bank in net.memory_layers:
        k, v, b, g = torch.autograd.grad(
            loss, (bank.keys, bank.experts.values, bank.global_value, bank.gate.logit), retain_graph=True)
        output.append({
            "keys": k,
            "values": v,
            "global": b,
            "gate": g,
            "gate_scale": bank.gate.scale.detach(),
            "key_translation_gradient_sum_l2": float(k.sum(dim=0).norm()),
            "value_offset_gradient_identity_error_l2": float((v.sum(dim=0) - b).norm()),
        })
    return output


def evaluate(net, data, arm, direction):
    logits, routes = predictions(net, data)
    baseline = qk_curvature(net, data, direction)
    gauge = gauge_gradients(net, data)
    cases = {}
    for name in deformations(arm):
        candidate = deepcopy(net)
        deform(candidate, name)
        changed, changed_routes = predictions(candidate, data)
        pair = {}
        for width in WIDTHS:
            total, different = 0, 0
            for a, b in zip(routes[width], changed_routes[width], strict=True):
                total += len(a)
                different += int((a != b).any(dim=-1).sum())
            pair[str(width)] = {
                "logits_max_abs_difference": float((changed[width] - logits[width]).abs().max()),
                "label_disagreements": int((changed[width].argmax(dim=-1) != logits[width].argmax(dim=-1)).sum()),
                "route_rows": total,
                "route_set_disagreements": different,
            }
        cases[name] = {"predictions": pair}
        if name == "reciprocal-query-key":
            shifted = qk_curvature(candidate, data, direction)
            for group, factor in (("q", 1/SCALE), ("k", SCALE)):
                for statistic, exponent in (("gradient_norm", 1), ("basis_direction_curvature", 2)):
                    before, after = baseline[group][statistic], shifted[group][statistic]
                    expected = before * factor**exponent
                    assert abs(after - expected) <= TOLERANCE * max(abs(expected), 1e-5)
                    shifted[group][f"{statistic}_expected_after"] = expected
            cases[name]["original_derivatives"] = baseline
            cases[name]["rescaled_derivatives"] = shifted
        elif name == "rescale-bank-gate":
            gradients = gauge_gradients(candidate, data)
            transport = []
            for before, after in zip(gauge, gradients, strict=True):
                s = before["gate_scale"]
                factor = SCALE * (1 - (s / SCALE).square()) / (1 - s.square())
                errors = {group: relative_error(after[group], before[group] / SCALE) for group in ("values", "global")}
                errors["gate"] = relative_error(after["gate"], before["gate"] * factor)
                assert max(errors.values()) < TOLERANCE
                transport.append(errors)
            cases[name]["gradient_transport_relative_error"] = transport
    for case in cases.values():
        for r in case["predictions"].values():
            assert r["logits_max_abs_difference"] < TOLERANCE
            assert r["label_disagreements"] == r["route_set_disagreements"] == 0
    for layer in gauge:
        assert layer["key_translation_gradient_sum_l2"] < TOLERANCE
        assert layer["value_offset_gradient_identity_error_l2"] < TOLERANCE
    return cases, [{k: v for k, v in layer.items() if k.endswith("_l2")} for layer in gauge]


def run(work, output):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    manifest = work/"manifest.json"
    pinned = read(manifest)
    digest = file_hash(manifest)
    assert pinned["protocol"] == FIT_PROTOCOL and pinned["seeds"] == list(SEEDS)
    assert all(file_hash(ROOT/p) == h for p,h in pinned["sources"].items())
    device = torch.device("cpu")
    data, panel_hashes = panel(device)
    assert all(h not in frozen.values() for width in panel_hashes.values() for h in width.values()
               for frozen in pinned["test_sha256"].values())
    generator = torch.Generator().manual_seed(SEED)
    signed = (2*torch.randint(0, 2, (D, D), generator=generator) - 1).double()
    direction = (signed / signed.norm()).to(device)
    authored = {}
    with sdpa_kernel(SDPBackend.MATH):
        for seed in SEEDS:
            for arm in ARMS:
                name = f"ld-rotary-{arm}-{seed}"
                path = work/f"{name}.pt"
                receipt = work/f"{name}.json"
                info = read(receipt)
                assert (info["arm"], info["seed"], info["manifest_sha256"]) == (arm, seed, digest)
                assert info["checkpoint_sha256"] == file_hash(path)
                state = torch.load(path, map_location=device, weights_only=True)
                assert state["manifest_sha256"] == digest
                net = model(seed, arm, device)
                rotary(net, device)
                net.load_state_dict(state["model"])
                net.double().eval()
                cases, bank_diagnostics = evaluate(net, data, arm, direction)
                authored[name] = {"checkpoint_sha256": info["checkpoint_sha256"],
                                  "fit_receipt_sha256": file_hash(receipt),
                                  "cases": cases, "bank_gradient_identities": bank_diagnostics}
    transformations = [case for fit in authored.values() for case in fit["cases"].values()]
    comparisons = [r for case in transformations for r in case["predictions"].values()]
    curvature = [value for case in transformations for value in case.get("rescaled_derivatives", {}).values()]
    transport = [value for case in transformations for layer in case.get("gradient_transport_relative_error", [])
                 for value in layer.values()]
    write_json(output, {
        "aggregate": {
            "checkpoint_count": len(authored), "transformation_count": len(transformations),
            "model_width_comparisons": len(comparisons),
            "query_label_disagreements": sum(r["label_disagreements"] for r in comparisons),
            "routed_token_layer_comparisons": sum(r["route_rows"] for r in comparisons),
            "route_set_disagreements": sum(r["route_set_disagreements"] for r in comparisons),
            "largest_logit_delta": max(r["logits_max_abs_difference"] for r in comparisons),
            "largest_absolute_curvature_transport_error": max(
                abs(v["basis_direction_curvature"] - v["basis_direction_curvature_expected_after"]) for v in curvature),
            "largest_gate_value_gradient_transport_relative_error": max(transport),
        },
        "protocol": PROTOCOL, "source_sha256": file_hash(Path(__file__)),
        "checkpoint_manifest_sha256": digest, "panel_sha256": panel_hashes, "panel_seed": SEED,
        "widths": WIDTHS, "panel_size_per_width": PANEL*len(TASKS),
        "qk_and_gate_value_rescaling": SCALE, "tolerance": TOLERANCE, "torch": str(torch.__version__),
        "precision": "CPU FP64 model and math SDPA, retaining the installed norm reduction behavior",
        "scope": "Function invariance and local coordinate gradients/first-layer curvature at fixed test prompts",
        "raw_sha256": {name: content["fit_receipt_sha256"] for name, content in authored.items()},
        "checkpoint_results": authored,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.work, args.output)
