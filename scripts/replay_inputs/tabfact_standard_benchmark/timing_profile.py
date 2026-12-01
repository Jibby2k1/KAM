"""Independently verify the TabFact width-stratified admission receipt."""
from math import isclose, isfinite


COUNTS = {"256": 71, "384": 301, "512": 225, "768": 226, "1024": 128, "1280": 33, "1536": 10, "1768": 5}
AMENDMENT = "cad74bebd372d0d427a1f4fa3f24751354adf1e690ab3476da0ae1c5b3844311"
MULTIPLIER = 1.5


def check_profile(timing, plan):
    model = plan["model"]
    registered = {f"{seed}-{model['recipe']}-{arm}" for seed in model["seeds"] for arm in model["arms"]}
    registered.add("0-untouched-pretrained")
    assert set(timing) == {"go", "projected_all_in_s", "projected_main_s", "preflight_elapsed_s", "batch_size",
                          "timed_width", "benchmark_batches_per_model", "checkpoints",
                          "benchmark_prompts_deserialized_before_timing_pass", "shape_timing_amendment_sha256",
                          "batch_count_by_upper_width", "safety_multiplier"}
    assert timing["benchmark_prompts_deserialized_before_timing_pass"] is False
    assert timing["batch_count_by_upper_width"] == COUNTS and timing["benchmark_batches_per_model"] == sum(COUNTS.values()) == 999
    assert (timing["timed_width"], timing["batch_size"], timing["shape_timing_amendment_sha256"], timing["safety_multiplier"]) == (
        1768, 4, AMENDMENT, MULTIPLIER
    )
    checks = timing["checkpoints"]
    assert set(checks) == registered
    maximum_allocation_mib = 0.0
    total_expected_s = 0.0
    for row in checks.values():
        assert set(row) == {"measured_b4_batch_s", "load_s", "unload_s", "peak_allocated_mib",
                           "measured_b4_batch_by_width_s", "monotone_timing_envelope_s", "projected_scoring_s"}
        durations = row["measured_b4_batch_by_width_s"]
        assert set(durations) == set(COUNTS) and row["measured_b4_batch_s"] == durations["1768"]
        assert all(len(samples) == 3 and all(isfinite(s) and s > 0 for s in samples) for samples in durations.values())
        computed = {}
        previous = 0.0
        for name in sorted(COUNTS, key=int):
            previous = max(previous, max(durations[name]))
            computed[name] = previous
        assert computed == row["monotone_timing_envelope_s"]
        expected = sum(COUNTS[name] * estimate for name, estimate in computed.items())
        assert isclose(expected, row["projected_scoring_s"], rel_tol=0, abs_tol=1e-9)
        assert all(isfinite(row[key]) and row[key] >= 0 for key in ("load_s", "unload_s", "peak_allocated_mib"))
        maximum_allocation_mib = max(maximum_allocation_mib, row["peak_allocated_mib"])
        total_expected_s += expected + row["load_s"] + row["unload_s"]
    assert isclose(timing["projected_main_s"], MULTIPLIER * total_expected_s, rel_tol=0, abs_tol=1e-8)
    elapsed = timing["preflight_elapsed_s"]
    assert isfinite(elapsed) and elapsed >= 0
    budget = plan["timing"]
    projected = elapsed + timing["projected_main_s"] + budget["decommission_s"]
    assert isclose(projected, timing["projected_all_in_s"], rel_tol=0, abs_tol=1e-8)
    assert timing["go"] == (projected <= budget["max_projected_all_in_s"] and maximum_allocation_mib <= budget["max_peak_mib"])
