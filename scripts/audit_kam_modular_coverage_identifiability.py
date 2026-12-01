#!/usr/bin/env python3
"""Test whether either coverage panel identifies additive operand coordinates."""

import argparse
from collections import deque
import gzip
import json
from pathlib import Path

import numpy as np

from kam_modular_addition_coverage import PRIME, SEEDS, construction, digest_i64, disclosed
from kam_modular_addition_dynamics import digest, write


def reconstruct(operands, labels, modulus):
    observed = [{} for _ in range(modulus)]
    for (a, b, _), label in zip(operands, labels, strict=True):
        for u, v in ((int(a), int(b)), (int(b), int(a))):
            assert v not in observed[u] or observed[u][v] == int(label)
            observed[u][v] = int(label)
    loops = [i for i, row in enumerate(observed) if i in row]
    anchor = loops[0]
    coords = {anchor: observed[anchor][anchor] * pow(2, -1, modulus) % modulus}
    parent = {anchor: anchor}
    depth = {anchor: 0}
    queue = deque([anchor])
    while queue:
        first = queue.popleft()
        for second, label in sorted(observed[first].items()):
            if second not in coords:
                coords[second] = (label - coords[first]) % modulus
                parent[second] = first
                depth[second] = depth[first] + 1
                queue.append(second)
    assert len(coords) == modulus
    for i, neighbors in enumerate(observed):
        assert all((coords[i] + coords[j]) % modulus == label for j, label in neighbors.items())
    return np.array([coords[i] for i in range(modulus)], dtype=np.int64), {
        "anchor": anchor, "self_pairs": len(loops), "max_depth": max(depth.values()),
        "minimum_observed_degree_including_self": min(map(len, observed)),
        "sampled_labels_used_for_reconstruction": len(parent),
        "witness_predecessor_by_operand": [parent[i] for i in range(modulus)],
    }


def audit(previous, output):
    with gzip.open(previous, "rt") as source:
        archive = json.load(source)
    lock = json.loads(archive["ld-modular-coverage-manifest"])
    record = {}
    for seed in SEEDS:
        for level in ("low", "high"):
            k = f"{seed}-{level}"
            x, y, fit, heldout = construction(seed, level)
            assert disclosed(x, fit, heldout) == lock["panels"][k]
            chosen = fit["reverse"]
            latent, witness = reconstruct(x[chosen], y[chosen], PRIME)
            test_prediction = (latent[x[heldout, 0]] + latent[x[heldout, 1]]) % PRIME
            correct = int((test_prediction == y[heldout]).sum())
            assert correct == int(heldout.sum())
            permuted = np.random.default_rng(seed + 74701).permutation(PRIME)
            synthetic_labels = (permuted[x[chosen, 0]] + permuted[x[chosen, 1]]) % PRIME
            permuted_hat, _ = reconstruct(x[chosen], synthetic_labels, PRIME)
            assert np.array_equal(permuted_hat, permuted)
            record[k] = {
                **witness,
                "heldout_correct": correct,
                "heldout_count": int(heldout.sum()),
                "input_panel": lock["panels"][k],
                "recovered_coordinates_sha256": digest_i64(latent),
                "permuted_latent_fixture_exact": True,
            }
    write(output, {
        "protocol": "kam-ld03-modular-coverage-identifiability-v1",
        "prime": PRIME,
        "hypothesis_family": "label = coordinate[operand a] + coordinate[operand b] mod p",
        "source_sha256": digest(Path(__file__)),
        "previous_archive_sha256": digest(previous),
        "panels": record,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.previous, args.output)
