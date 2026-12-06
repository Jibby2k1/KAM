"""Locate how much of the hindsight ceiling is removed by the residual bound."""
import argparse
from itertools import product
import json

import numpy as np

from analyze_gate import ETA, G, readings, tape_distribution
from probe import PANELS, numpy_data, sha


def cap_mass(q, cap):
    r = np.exp(2*cap)
    return r*q/(1-q+r*q)


def fixture():
    rng = np.random.default_rng(243)
    for k in range(1, 8):
        for _ in range(12):
            score = rng.uniform(-4, 4, size=k)
            right = rng.integers(0, 2, size=k) > 0
            weights = np.exp(score)
            q = weights[right].sum()/weights.sum()
            for cap in (.5, 1., 2.):
                corners = weights * np.exp(np.asarray(list(product((-cap, cap), repeat=k))))
                observed = (corners[:, right].sum(1)/corners.sum(1)).max()
                np.testing.assert_allclose(cap_mass(q,cap),observed,rtol=1e-14,atol=1e-14)
    print("252 oracle bounds match brute force corner maximization with duplicate and missing labels.")


def run(root):
    common = root / "common-pretrained-identity"
    joint = root / "retained-joint"
    cross = root / "gate-factorial"
    seed = common / "seed-881431"
    read_json = lambda p: json.loads(p.read_text())
    points = {}
    for name in PANELS:
        dev = name == "dev"
        tape = numpy_data((joint if dev else common)/f"{name}.npz",
                          read_json(joint/"fit-source.json" if dev else common/"held-source.json")["domains"][name]["sha256"])
        cap_path = cross/"pretrained-dev.npz" if dev else seed/f"held-{name}.npz"
        stored = read_json(cross/"pretrained-capture.json" if dev else seed/"held.json")
        capture = numpy_data(cap_path,stored["domains"][name]["sha256"])
        logp = capture["logp"] if dev else -capture["initial_plain"]
        local = np.exp(logp.astype(np.float64).reshape(-1,64))
        info = tape_distribution(tape)
        fresh, hard, _, gate = readings(local,local,info,G[0],ETA[0])
        base = (1-gate)*fresh
        q = info["hard"]
        ceiling = np.log((base+gate*(q>0))/hard)
        result = {str(cap):float(np.log((base+gate*cap_mass(q,cap))/hard).mean()) for cap in (.5,1.,2.)}
        result["unbounded"] = float(ceiling.mean())
        points[name] = result
    return points


if __name__ == "__main__":
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fixture()
    points = run(args.prior_root)
    args.output.write_text(json.dumps(points,indent=2,sort_keys=True)+"\n")
