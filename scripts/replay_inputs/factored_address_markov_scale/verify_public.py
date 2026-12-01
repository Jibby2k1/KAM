"""Verify E136 safe receipts, preregistered thresholds, and reported readouts."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "factored_address_objective_cross"
FILES = {
    "README.md", "markov_scale.py", "protocol.json", "verify_public.py",
    "receipts/preflight.json", "receipts/fit-seal.json", "receipts/test-input-seal.json", "receipts/aggregate.json",
}
ARMS = ("fixed_nll", "warm_nll", "direct_rectangle")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    seen = {}
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        require(name in FILES and name not in seen and digest(HERE / name) == expected,
                f"Unexpected file or checksum {name}")
        seen[name] = expected
    actual = {path.relative_to(HERE).as_posix() for path in HERE.rglob("*") if path.is_file()}
    require(set(seen) == FILES and actual == FILES | {"SHA256SUMS"},
            "Unsafe or incomplete archive contents")
    plan = read(HERE / "protocol.json")
    parent = plan["parent_e130"]
    require(parent["protocol_sha256"] == digest(PARENT / "protocol.json")
            and parent["runner_sha256"] == digest(PARENT / "objective_cross.py")
            and parent["aggregate_sha256"] == digest(PARENT / "receipts" / "aggregate.json"),
            "E130 replay pins differ")
    pre, fit, held, result = (read(HERE / "receipts" / f"{name}.json")
                             for name in ("preflight", "fit-seal", "test-input-seal", "aggregate"))
    require(pre["passes"] and pre["before_any_fit_or_held_array"] and pre["noiseless_direct_fixture_passes"]
            and pre["gradient_finite_difference_max_error"] < plan["fidelity"]["max_gradient_error"]
            and pre["independent_scalar_loss_max_error"] < plan["fidelity"]["max_tiny_scalar_objective_error"]
            and pre["markov_fixture"]["maximum_error"] < plan["fidelity"]["max_markov_fixture_match_error"]
            and isclose(pre["nominal_gaussian_sigma_bins"][0]/63, 1/(31*(2*.004)**.5))
            and pre["nominal_gaussian_sigma_bins"][-1] == 1.0, "Numerical, generator or schedule fixture differs")
    require(result["protocol_sha256"] == fit["protocol_sha256"] == seen["protocol.json"]
            and fit["runner_sha256"] == seen["markov_scale.py"]
            and fit["preflight_sha256"] == seen["receipts/preflight.json"]
            and result["fit_seal_sha256"] == held["fit_seal_sha256"] == seen["receipts/fit-seal.json"]
            and result["test_input_seal_sha256"] == seen["receipts/test-input-seal.json"]
            and not fit["held_context_generated"] and not fit["test_seed_used"]
            and fit["cpu_workers"] == 1 and fit["both_adam_updates"] == plan["reader"]["adam"]["steps"] == 1024
            and held["exact_context_nonoverlap"] and (held["train_contexts"],held["held_contexts"]) == (36864,98304),
            "Matched fit and heldout phase seals differ")
    for arm in ARMS[:2]:
        course = fit["trajectory"][arm]
        require(course["0"]["parameter_sha256"] == fit["initial_parameter_sha256"]
                and course["1024"]["parameter_sha256"] == fit["fit_array_sha256"][arm],
                "Identical initialization or final update commitment differs")
    codes = result["per_held_code"]
    require(result["streams"] == 48 and result["known_codes"] == 48
            and result["held_codes"] == len(codes) == 16
            and [round(48*result["arms"][arm]["held"]["all_exact"]) for arm in ARMS] == [0,13,48],
            "Known/held/code cohort or all-16 counts differ")
    for arm in ARMS:
        rate = result["arms"][arm]["held"]
        require(isclose(sum(row[arm]["point"] for row in codes)/16,rate["macro_exact"])
                and sum(rate["signed_clipped_lag_errors"].values()) == 48*16
                and rate["macro_exact"] >= rate["unclipped_macro_exact"],
                "Code-level counts, lag counts or clip findings differ")
    warm = result["arms"]["warm_nll"]
    gain = result["paired"]["warm_minus_fixed"]["all16"]
    gates = plan["decisions"]["schedule_gate"]
    claimed = result["schedule_gate"]
    expected = {
        "all16_effect": gain["point"] >= gates["all16_delta_min"],
        "paired_interval": gain["paired95"][0] > gates["all16_lower95_strictly_above"],
        "warm_all16_floor": warm["held"]["all_exact"] >= gates["warm_all16_floor"],
        "warm_known_floor": warm["known"]["macro_exact"] >= gates["warm_known_macro_floor"],
        "warm_held_macro_floor": warm["held"]["macro_exact"] >= gates["warm_held_macro_floor"],
        "warm_worst_held_code_floor": min(row["warm_nll"]["point"] for row in codes) >= gates["warm_worst_held_code_floor"],
    }
    require(claimed["subgates"] == expected and claimed["passes"] is all(expected.values())
            and {key for key,val in expected.items() if not val}
            == {"warm_all16_floor","warm_held_macro_floor","warm_worst_held_code_floor"},
            "Unexpected E136 schedule decision")
    compare = result["paired"]["warm_minus_direct"]
    margin = plan["decisions"]["direct_comparison"]
    direct = {
        "all16_lower_interval": compare["all16"]["paired95"][0] >= margin["warm_minus_direct_all16_lower95_floor"],
        "held_macro_lower_interval": compare["held_macro"]["paired95"][0] >= margin["warm_minus_direct_held_macro_lower95_floor"],
    }
    require(result["direct_noninferiority"]["subgates"] == direct
            and not any(direct.values()) and not result["direct_noninferiority"]["passes"]
            and warm["held"]["correct_only_after_clipping"] == 1
            and warm["held"]["unclipped_all_exact"] == warm["held"]["all_exact"],
            "Direct or edge conclusion differs")
    print("Verified E136 safe archive, identical fit budget, all three missed floors, and both direct-comparator misses.")


if __name__ == "__main__":
    main()
