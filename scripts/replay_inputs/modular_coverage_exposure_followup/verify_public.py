"""Verify the public p31 aggregate, sealed fit chain, and point-estimate algebra."""
from hashlib import sha256
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESULT = REPO / "results/general_benchmarks_evidence_loss/ld-modular-coverage-exposure-followup.json"
RESULT_PIN = "93eb2552073b1519ac996fa58b29c4dffea2782711f5b1c741520634ead959e0"
REPLAY_PIN = "bf477a79c182e3b378f36e8c92b64f30812999c68519c9ca3fa97bf36749be32"
PLAN_PIN = "c21d68e89846cfab261d020b746784fa86e167960e1cf2e42f292755c585ee98"


def load(path):
    return json.loads(path.read_bytes())


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def check_value(a, b):
    assert isclose(a, b, rel_tol=0.0, abs_tol=1e-12), (a, b)


def point_estimates(endpoints, seeds, index, scale):
    def get(seed, cover, arm, age):
        return endpoints[f"{seed}/{cover}/{arm}/{age}"][index] * scale

    for seed in seeds:
        high_low = {}
        for arm, age in product(("K1", "T1"), (6144, 24576)):
            high_low[arm, age] = get(seed, "high", arm, age) - get(seed, "low", arm, age)
            yield f"coverage_high_minus_low/{arm}/{age}", seed, high_low[arm, age]
        for coverage, age in product(("high", "low"), (6144, 24576)):
            yield f"architecture_K1_minus_T1/{coverage}/{age}", seed, (
                get(seed, coverage, "K1", age) - get(seed, coverage, "T1", age)
            )
        for arm, coverage in product(("K1", "T1"), ("high", "low")):
            yield f"exposure_long_minus_early/{arm}/{coverage}", seed, (
                get(seed, coverage, arm, 24576) - get(seed, coverage, arm, 6144)
            )
        for arm in ("K1", "T1"):
            yield f"coverage_by_exposure/{arm}", seed, high_low[arm, 24576] - high_low[arm, 6144]
        for age in (6144, 24576):
            yield f"architecture_by_coverage/{age}", seed, high_low["K1", age] - high_low["T1", age]


def verify():
    p = load(HERE / "protocol.json")
    m = load(HERE / "frozen-manifest.json")
    b = load(HERE / "scorer-code-lock.json")
    s = load(HERE / "fixed-selection-and-direction-seal.json")
    o = load(HERE / "final-open-marker.json")
    r = load(RESULT)
    v = load(HERE / "independent-replay-receipt.json")
    f = load(HERE / "preflight-receipt.json")
    assert pin(RESULT) == v["verified_aggregate_sha256"] == RESULT_PIN
    assert pin(HERE / "independent-replay-receipt.json") == REPLAY_PIN
    assert all(row["plan_sha256"] == pin(HERE / "protocol.json") == PLAN_PIN for row in (m, s, o, r, v, f))
    assert f["passed"] and m["preflight_receipt_sha256"] == pin(HERE / "preflight-receipt.json")
    assert f["trainer_sha256"] == m["trainer_sha256"] == pin(HERE / "coverage_fit.py")
    assert pin(HERE / "frozen-manifest.json") == s["frozen_manifest_sha256"] == r["fit_manifest_sha256"]
    assert pin(HERE / "coverage_score.py") == s["endpoint_runner_sha256"] == b["endpoint_runner_sha256"]
    assert (b["bootstrap_draws"], b["fixed_bootstrap_seed"]) == (s["bootstrap_draws"], s["bootstrap_seed"])
    assert b["development_results_read_for_scorer_design"] == b["final_inputs_outputs_or_labels_read"] == 0
    assert v["verification_program_sha256"] == pin(HERE / "replay_verify.py")
    seal = pin(HERE / "fixed-selection-and-direction-seal.json")
    assert seal == r["fit_and_direction_seal_sha256"] == o["checkpoint_and_direction_seal_sha256"]
    assert seal == v["verified_prespecified_endpoints_and_direction_seal_sha256"]
    assert pin(HERE / "final-open-marker.json") == r["final_open_marker_sha256"]
    assert o["stage"] == "before_materializing_final_group_labels"
    assert o["shared_final_unordered_group_sha256"] == s["shared_unordered_final_commitment"] == m["unordered_groups_sha256"]["final"]
    assert v["private_group_metric_receipt_sha256"] == r["private_final_group_metrics_sha256"]
    assert v["prior_protected_artifacts_loaded"] == r["prior_protected_study_artifacts_opened"] == 0
    assert r["complete_predeclared_final_endpoints"] == v["exact_checkpoint_and_per_group_final_metric_replays"] == 24
    assert v["independently_reformed_primary_and_exposure_confidence_intervals"] == 16
    assert r["all_final_logits_scored_after_checkpoint_and_direction_seal"]
    assert not m["final_examples_or_labels_materialized"] and not s["fresh_final_examples_targets_or_outcomes_materialized"]
    assert s["always_score_fixed_ages_for_all_conditions"] == p["final_snapshot_ages"] == [6144, 24576]

    seeds = p["fit_seeds"]
    expected_label_exposures = p["batch_size"] * p["maximum_total_steps"]
    assert v["total_cross_coverage_exact_label_and_orientation_matches_across_seed_schedule_pairs"] == len(seeds) * expected_label_exposures
    source_paths = {
        "public_smaller_model_helper_sha256": "scripts/replay_inputs/modular_smallprime_fourier/fit_study.py",
        "public_fourier_helper_sha256": "scripts/replay_inputs/modular_smallprime_fourier/intervene.py",
        "public_reference_runner_sha256": "scripts/kam_modular_addition_dynamics.py",
        "public_sparse_bank_sha256": "kam/memory/sparse_kam.py",
    }
    assert all(pin(REPO / file) == p[reg] for reg, file in source_paths.items())
    expected = {}
    fixed_weights = {}
    qualified = {}
    endpoints = r["final_aggregate_by_seed_coverage_arm_age"]
    checked = set()
    for seed, coverage, arm in product(seeds, p["coverage_levels"], p["paired_arms"]):
        file = HERE / "fit-receipts" / f"fit-{seed}-{coverage}-{arm}.json"
        fit = load(file)
        expected[file.name] = pin(file)
        assert (fit["seed"], fit["coverage"], fit["arm"]) == (seed, coverage, arm)
        assert fit["plan_sha256"] == PLAN_PIN and fit["frozen_manifest_sha256"] == s["frozen_manifest_sha256"]
        assert fit["parameters"] == m["starting_parameter_counts"][arm]
        assert (fit["trained_updates"], fit["matched_label_exposures"]) == (24576, expected_label_exposures)
        assert not fit["final_examples_or_labels_materialized"]
        exposure = m["exposure_by_paired_fit_seed"][str(seed)]
        assert fit["coverage_specific_exposure_order_sha256"] == exposure["train_sequences_by_coverage_sha256"][coverage]
        assert fit["ordered_labels_and_orientation_pins"] == [
            exposure["shared_label_order_sha256"], exposure["shared_orientation_order_sha256"]
        ]
        table = fit["fit_and_development_ages"]
        assert sorted(map(int, table)) == p["validation_ages"]
        for age in p["final_snapshot_ages"]:
            fixed_weights[f"checkpoint-{seed}-{coverage}-{arm}-{age}.pt"] = fit["checkpoint_sha256_by_ordinal"][str(age)]
            key = f"{seed}/{coverage}/{arm}/{age}"
            final = endpoints[key]
            assert final["strict_unordered_groups"] == 50
            assert 0 <= final["strict_unordered_group_correct"] <= 50
            assert isfinite(final["equal_group_nll"]) and final["equal_group_nll"] >= 0
            checked.add(key)
        if coverage == "high":
            passed_dev = min(table[str(age)]["development"]["strict_group_accuracy"] for age in (12288, 24576)) >= 0.90
            passed_fit = table["24576"]["fit"]["strict_group_accuracy"] >= 0.99
            qualified[seed, arm] = passed_dev and passed_fit
    assert len(expected) == r["complete_cpu_fits"] == 12
    assert checked == set(endpoints) and len(checked) == 24
    assert expected == s["all_fit_receipts"]
    assert fixed_weights == s["all_fixed_checkpoint_sha256"]
    good = [seed for seed in seeds if all(qualified[seed, arm] for arm in p["paired_arms"])]
    assert good == s["high_coverage_sustained_development_paired_seeds"] == r["high_coverage_sustained_development_paired_seeds"]
    assert len(good) == 1
    assert not s["fourier_admitted"] and not r["fourier_admitted_by_sustained_development"]
    assert r["fourier_results"] is None and not s["fit_only_directions"]
    assert v["equal_displacement_interventions_independently_replayed"] == 0

    contrasts = r["paired_finite_probe_contrasts"]
    for unit, measure, factor in (("percentage_points", "strict_unordered_group_correct", 2),
                                  ("nats", "equal_group_nll", 1)):
        found = {}
        for key, seed, value in point_estimates(endpoints, seeds, measure, factor):
            found.setdefault(key, {})[seed] = value
        assert set(found) == set(contrasts) and len(found) == 16
        for key, values in found.items():
            samples = [values[seed] for seed in seeds]
            data = contrasts[key][unit]
            assert len(data["per_paired_fit_mean"]) == len(samples)
            for signed, expected_value in zip(data["per_paired_fit_mean"], samples):
                check_value(signed, expected_value)
            check_value(data["mean"], mean(samples))
            lo, hi = data["crossed_fit_seed_and_shared_pair_group_95_percentile_interval"]
            assert isfinite(lo) and isfinite(hi) and lo <= hi
    print("Verified source and seal chain, 12 fit receipts, 24 endpoints, Fourier decision, and 32 aggregate contrast coordinates.")


if __name__ == "__main__":
    verify()
