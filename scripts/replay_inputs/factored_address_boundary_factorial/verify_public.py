"""Verify E141 exact safe commitments, population directions, and empirical gates."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "factored_address_markov_scale"
RECEIPTS = HERE / "receipts"
FILES = {
    "README.md", "DESIGN.md", "boundary.py", "protocol-public.json", "verify_public.py",
    "receipts/preflight.json", "receipts/fit-seal.json", "receipts/test-seal.json", "receipts/aggregate.json",
}
PROTOCOL = "94249fdc4d93a9ab3a1aa7a890e7344dca0d86d3538854f546da6dc76592eb9f"
AGGREGATE = "a83843f474e58816d8b68c1503dc6a457b9a6954f5fe3450af8d32fdb081726e"
REGIMES = ("iid", "markov")
ARMS = ("native", "virtual", "direct")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify_files():
    pins = {}
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        require(name in FILES and name not in pins and digest(HERE / name) == expected,
                f"Unexpected archive entry or digest {name}")
        pins[name] = expected
    actual = {path.relative_to(HERE).as_posix() for path in HERE.rglob("*") if path.is_file()}
    require(set(pins) == FILES and actual == FILES | {"SHA256SUMS"}
            and pins["receipts/aggregate.json"] == AGGREGATE,
            "Archive inventory or aggregate differs")
    return pins


def verify_protocol(pins):
    protocol = read(HERE / "protocol-public.json")
    require(protocol["registered_protocol_sha256"] == PROTOCOL
            and protocol["omitted_private_fields"] == ["data_seeds"], "Registered protocol commitment differs")
    plan = protocol["protocol"]
    require("data_seeds" not in plan
            and plan["design_sha256"] == pins["DESIGN.md"]
            and plan["parent_protocol_sha256"] == digest(PARENT / "protocol.json")
            and plan["parent_runner_sha256"] == digest(PARENT / "markov_scale.py")
            and PROTOCOL in (HERE / "boundary.py").read_text(),
            "Public design, seed redaction or parent pins differ")
    return plan


def verify_population(pre, plan):
    limits = plan["fidelity"]
    require(pre["passes"] and pre["no_train_or_test_arrays_opened"]
            and pre["lattice_partition_relative_error"] < limits["partition_relative_tolerance"]
            and pre["lattice_derivative_absolute_error"] < limits["partition_derivative_absolute_tolerance"]
            and pre["population_gradient_finite_difference_error"] < limits["max_gradient_finite_difference_error"]
            and all(value < limits["max_gradient_finite_difference_error"]
                    for value in pre["analytic_gradient_finite_difference_error"].values())
            and all(value < limits["max_exhaustive_loss_error"]
                    for value in pre["exhaustive_loss_absolute_error"].values()),
            "Exhaustive partition or derivative fixture did not pass")
    signs = pre["population_mass_direction"]
    expected = {(tau, rho, noise, site)
                for tau in (.0009685059208868732, .007769472279256802, .054385386478526795, .5)
                for rho in (0., .6) for noise in (0., .15) for site in (0,4,59,63)}
    seen = {(row["tau"],row["rho"],row["noise"],row["true_candidate_index"]) for row in signs}
    require(len(seen) == len(signs) == 64 and seen == expected, "Population condition coverage differs")
    for row in signs:
        native, virtual = (row["outward_slopes"][name] for name in ARMS[:2])
        require(native > 0 and (virtual < 0 if row["rho"] else abs(virtual) < 1e-12),
                "A synthetic population derivative sign differs")


def verify_seals(pre, fit, test, aggregate, pins):
    require(pre["protocol_sha256"] == fit["protocol_sha256"] == aggregate["protocol_sha256"] == PROTOCOL
            and pre["runner_sha256"] == fit["runner_sha256"] == pins["boundary.py"]
            and fit["preflight_sha256"] == pins["receipts/preflight.json"]
            and aggregate["fit_seal_sha256"] == test["fit_seal_sha256"] == pins["receipts/fit-seal.json"]
            and aggregate["test_seal_sha256"] == pins["receipts/test-seal.json"]
            and not fit["test_contexts_generated"] and test["exact_train_held_nonoverlap"]
            and fit["steps_per_fit"] == 1024 and aggregate["paired_streams"] == 48
            and aggregate["four_balanced_maps"]
            and set(test["held_pins"]) == set(REGIMES)
            and all(pin["rows"] == 98304 for pin in test["held_pins"].values()),
            "Fit/test chain differs")
    require(set(fit["traces"]) == {f"{r}_{n}" for r in REGIMES for n in ARMS[:2]},
            "Fit factorial roster differs")
    for name, trace in fit["traces"].items():
        require(trace["0"]["parameter_sha256"] == fit["same_initial_sha256"]
                and trace["1024"]["parameter_sha256"] == fit["array_pins"][name],
                "Paired initialization or final parameter seal differs")


def verify_condition(condition, complete):
    change = condition["paired_virtual_minus_native"]
    edge, interior, interaction = (change[key] for key in
                                  ("edge_unclipped_exact","interior_unclipped_exact","edge_minus_interior"))
    direction = condition["direction"]
    require(isclose(edge["point"]-interior["point"],interaction["point"],abs_tol=1e-12),
            "Treatment interaction does not match the edge and interior contrasts")
    observed = {
        "edge_rescue_passes": edge["point"] >= .10 and edge["paired95"][0] > 0 and interior["paired95"][0] >= -.03,
        "boundary_mechanism_interaction_passes": interaction["paired95"][0] > 0,
        "fitted_center_direction_passes": direction["native"]["paired95"][0] > 0
                                         and direction["virtual_minus_native"]["paired95"][1] < 0,
    }
    require(all(condition[key] is value for key, value in observed.items()) and not any(observed.values())
            and direction["native"]["paired95"][1] < 0 and direction["virtual"]["paired95"][1] < 0
            and condition["residual_virtual_inward"],
            "A preregistered miss or fitted inward direction differs")
    arms = condition["arms"]
    require(set(arms) == set(ARMS) and [round(48*arms[a]["held"]["clipped_all16"]) for a in ARMS] == complete,
            "Complete held code totals differ")
    for name, arm in arms.items():
        counts = arm["code_rates"]
        held = arm["held"]
        require(len(counts) == 16 and isclose(sum(row["point"] for row in counts)/16,held["clipped_exact"])
                and isclose(min(row["point"] for row in counts),arm["worst_held_code"]),
                "Per-code outcomes differ")
        floors = {"known":arm["known"]["clipped_exact"] >= .75, "held_macro":held["clipped_exact"] >= .90,
                  "all16":held["clipped_all16"] >= .50, "worst_code":arm["worst_held_code"] >= .75}
        require(arm["transfer_floors"] == floors, "An E136 transfer floor differs")
        if name != "direct":
            diff = condition["vs_direct"][name]
            noninferior = diff["all16"]["paired95"][0] >= -.10 and diff["held_macro"]["paired95"][0] >= -.03
            require(diff["noninferiority_passes"] is noninferior and not noninferior,
                    "Direct comparator gate differs")


def main():
    pins = verify_files()
    plan = verify_protocol(pins)
    pre, fit, test, aggregate = (read(RECEIPTS / f"{item}.json") for item in
                                 ("preflight","fit-seal","test-seal","aggregate"))
    verify_population(pre, plan)
    verify_seals(pre, fit, test, aggregate, pins)
    conditions = aggregate["conditions"]
    require(set(conditions) == set(REGIMES), "Training regime roster differs")
    for regime, totals in zip(REGIMES, ([23,23,48],[31,32,48])):
        verify_condition(conditions[regime], totals)
    require(conditions["markov"]["arms"]["virtual"]["held"]["correct_only_after_clipping"] == 1,
            "Clipping diagnostic differs")
    print("Verified all 64 E141 population signs, six empirical misses, and both exact direct references.")


if __name__ == "__main__":
    main()
