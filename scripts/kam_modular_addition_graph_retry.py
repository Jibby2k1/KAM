#!/usr/bin/env python3
"""Capture the same exact top-k routing without a generated-index host check."""

import argparse
from pathlib import Path

import torch

import kam_modular_addition_dynamics as reference


class GraphSafeDecoder(reference.GrokkingDecoder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.bank is not None:
            self.bank.router.validate_generated_indices = False


def check(seed):
    device = torch.device("cuda")
    checked = reference.GrokkingDecoder(seed, "K1").to(device)
    unchecked = GraphSafeDecoder(seed, "K1").to(device)
    baseline = dict(checked.named_parameters())
    other = dict(unchecked.named_parameters())
    assert baseline.keys() == other.keys()
    with torch.no_grad():
        checked.bank.gate.logit.fill_(.1)
        unchecked.bank.gate.logit.copy_(checked.bank.gate.logit)
        probes = torch.arange(64, device=device) * 7 % reference.PRIME
        inputs = torch.stack((probes, probes.flip(0), torch.full_like(probes, reference.PRIME)), dim=-1)
    a, b = checked(inputs), unchecked(inputs)
    torch.testing.assert_close(a, b, rtol=0., atol=0.)
    for l, r in zip(torch.autograd.grad(a.square().sum(), baseline.values()),
                    torch.autograd.grad(b.square().sum(), other.values()), strict=True):
        torch.testing.assert_close(l, r, rtol=0, atol=0)
    return {"exact_forward_and_gradients_at_open_gate": True, "case_count": len(inputs)}


def run(work, seed):
    proof = check(seed)
    original = reference.GrokkingDecoder
    try:
        reference.GrokkingDecoder = GraphSafeDecoder
        reference.run(work, seed, "K1", use_graph=True)
    finally:
        reference.GrokkingDecoder = original
    f = work / f"ld-grokking-{seed}-K1.json"
    reference.write(work / f"ld-grokking-graph-retry-{seed}.json", {
        "source_sha256": reference.digest(Path(__file__)), "outcome_sha256": reference.digest(f),
        "comparison": proof, "scope": "generated exact top-k indices only",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("seed", type=int, choices=reference.SEEDS)
    options = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    run(options.work, options.seed)
