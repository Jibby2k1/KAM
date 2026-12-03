"""Generated objective adjoints, independent rational dual arithmetic, and exact upper replay."""

from argparse import ArgumentParser
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
import json

import numpy as np
from threadpoolctl import threadpool_limits

import dual_e604 as m
import owner_e604 as owner
import upper_e604 as up


def axiom_fixture():
    count = 0
    for gamma in m.FLOORS:
        d = (gamma + 1, gamma + 2)
        # The two exact constraints are -W00 >= d0 and -2 W11 >= d1.
        primal = d[0]**2 + (d[1]/2)**2
        optimal = (d[0], d[1]/4)
        def value(lam):
            return 2*sum(a*b for a, b in zip(lam, d, strict=True)) - lam[0]**2 - 4*lam[1]**2
        assert value(optimal) == primal
        for i, j in product(range(9), repeat=2):
            lam = F(i, 4), F(j, 4)
            assert primal - value(lam) == (d[0]-lam[0])**2 + (d[1]/2-2*lam[1])**2 >= 0
            count += 1
    return count


def optimizer_fixture(ancestor):
    raw = SimpleNamespace(q=np.eye(2), source_keys=np.array([[0, 0], [1, 0], [0, 0], [0, 2]], np.float32),
                          starts=np.array([0, 2, 4]), groups=np.array([0, 0, 1, 1]),
                          signs=np.array([1, -1, 1, -1]), dims=2)
    study = ancestor.Study(raw)
    demand = .1 - study.backbone
    equation = m.Objective(study, demand)
    trial = np.array([.75, 1.25])
    expected = np.array([[-.75, 0.], [0., -2.5]])
    assert np.array_equal(equation.matrix(trial), expected)
    w = np.array([[2., -3.], [7., 10.]])
    assert trial @ equation.adjoint(w) == np.sum(w * equation.matrix(trial))
    value, grad = equation.value_grad(trial)
    for j in range(2):
        shift = np.eye(2)[j] * 2**-16
        central = (equation.value_grad(trial+shift)[0] - equation.value_grad(trial-shift)[0]) / (2*shift[j])
        assert abs(central-grad[j]) < 2**-30
    assert np.isfinite(value)
    res = m.analyze(raw, ancestor)
    assert res["comparison_occurrences"] == 2 and len(res["witness_enclosures"]) == 11
    for gamma in m.FLOORS:
        optimum = (gamma + 1)**2 + (gamma/2 + 1)**2
        chosen = res["floors"][str(gamma)]
        squared = F(chosen["squared_norm_lower_exact"])
        norm = F(chosen["strict_norm_lower"])
        trial = res["witness_enclosures"][chosen["winning_fixed_trial"]]
        low = gamma - F(float.fromhex(trial["normalized_backbone_upper_binary64_hex"]))
        hi = F(float.fromhex(trial["frobenius_energy_upper_binary64_hex"]))
        lam = F(chosen["ray_scale_exact"])
        assert squared == 2*lam*low - lam**2*hi > norm**2
        assert optimum - F(1, 100000) < squared <= optimum
        assert chosen["winning_fixed_trial"].startswith("dual:")
    assert m.exact_ticks(F(1), True) == m.DECIMAL_SCALE-1
    assert m.exact_ticks(F(1), False) == m.DECIMAL_SCALE
    assert m.witness(F(0), .5) == m.witness(F(1), 0.) == (0, 0)
    return {"converged_proposal_close_to_exact_optimum_floors": len(m.FLOORS),
            "adjoint_and_finite_differences_checked": True, "verified_witnesses": 11,
            "no_claim_from_zero_deficit_or_energy": True}


def upper_fixture(ancestor, args):
    hint = {name+"_source": getattr(args, name+"_source") for name in ("e501", "e506", "e510")}
    parent, modules, _ = ancestor.parent_source(args.e583_source, hint)
    exact, raw, dense = modules
    q = np.eye(2, dtype=np.float32)
    bank = np.array([[.03125, 0], [0, .0625], [.5, .5], [.5, .5], [-.5, 0], [0, -.5]], np.float32)
    twin = parent.work.Twin(q, bank, ((0,), (1,)))
    _, panel, _ = parent.work.panels((twin,), exact, raw)
    zero = exact.residual_wire(np.zeros((2, 2), np.float64))
    direct = up.raw_margins(panel, zero, exact, perf_counter()+30)
    assert direct == (F(1, 32), F(1, 16))
    table = up.norm_bounds(zero, direct)
    for f in m.FLOORS:
        t = max(F(1), 32*f)
        r = table[str(f)]
        assert F(r["scale_exact"]) == t and F(r["minimum_scaled_raw_margin_exact"]) == t/32
        s = F(r["squared_norm_upper_exact"])
        assert s == 2*(t-1)**2 <= F(r["norm_upper_upward_decimal"])**2
    w, _ = parent.work.proposal(panel, dense, exact, perf_counter()+30)
    historical = {"status": "exact_full_roster_certificate",
                  **parent.work.exact_candidate(panel, exact.residual_wire(w), exact, raw, perf_counter()+30)}
    outcome = up.replay(panel, parent, modules, historical)
    assert outcome["status"] == "exact_verified_full_width_scaled_witnesses" and outcome["original_endpoints_verified"] == 2
    assert up.replay(panel, parent, modules, {**historical, "exact_raw_minimum_gap": "0"})["status"] == (
        "unresolved_historical_e583_certificate_not_replayed")
    return {"original_solver_regenerated": True, "raw_endpoint_exact_margins_rechecked": 2,
            "independent_scaled_norm_exact_all_floors": 5, "historical_certificate_tamper_rejected": True}


def width_profile(ancestor):
    rng = np.random.default_rng(604129)
    q = rng.standard_normal((802, 384), dtype=np.float32)
    k = rng.standard_normal((8020, 384), dtype=np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    raw = SimpleNamespace(q=q.astype(np.float64), source_keys=k, starts=np.arange(803) * 10,
                          groups=np.repeat(np.arange(802), 10),
                          signs=np.tile([1] * 5 + [-1] * 5, 802), dims=384)
    run = m.analyze(raw, ancestor)
    return {"comparison_occurrences": run["comparison_occurrences"], "endpoints": run["endpoints"],
            "all_elapsed_seconds": run["all_elapsed_seconds"], "enclosed_trials": len(run["witness_enclosures"]),
            "total_numerical_evaluations": sum(r["calls"] for r in run["numerical_proposal_diagnostics"].values()
                                              if isinstance(r, dict))}


def main():
    p = ArgumentParser()
    for key in ("e599", "e583", "e501", "e506", "e510"):
        p.add_argument("--" + key + "-source", type=Path, required=True)
    p.add_argument("--width-profile", action="store_true")
    args = p.parse_args()
    code = owner.stage_e599(args.e599_source)
    with threadpool_limits(limits=2):
        report = ({"generated_only": True, **width_profile(code.work)} if args.width_profile else
                  {"generated_only": True, "completed_square_exact_trials": axiom_fixture(),
                   "dual": optimizer_fixture(code.work), "scaled_upper": upper_fixture(code, args)})
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
