"""Independently verify E248 aggregate-only dispositions and throughput arithmetic."""
from argparse import ArgumentParser
from math import floor, isclose, isfinite
from pathlib import Path
from statistics import median
import os

from common import HERE, HEX, checked, digest, key, require, write
from control_e248 import design_e248, shell_counts

MODES = ("one_view", "mirrored")
PIN_FIELDS = ("study", "tag", "source_sha256", "historical_e209_score_sha256", "e248_lock_sha256")
RUN_FIELDS = {"runtime", "adapter_sha256", "generated_admission_sha256",
              "historical_checkpoint_score_sha256", "source_labels_or_direction_assignments_opened",
              "per_case_values_written", "historical_layout_batches_by_shape", "reference", "timing",
              "semantic_quality_graded", "singleton_latency_measured"}
PHASE_STOPS = {"generated-stop", "historical-reference-stop", "peer-regroup-stop",
               "serving-fidelity-stop", "saturated-timing-stop"}


def metric(item, denominator):
    require(set(item) == {"compared", "bitwise_exact", "independent_float32_bit_check"}
            and type(item["compared"]) is int and item["compared"] == denominator
            and type(item["bitwise_exact"]) is int and 0 <= item["bitwise_exact"] <= denominator
            and item["independent_float32_bit_check"] is True, "fidelity coverage or exact comparator changed")
    return item["bitwise_exact"]


def q50_q95(values):
    ordered = sorted(values)
    quantiles = []
    for q in (.5, .95):
        index = (len(ordered) - 1) * q
        lo = floor(index)
        hi = min(lo + 1, len(ordered) - 1)
        quantiles.append(ordered[lo] + (index - lo) * (ordered[hi] - ordered[lo]))
    return quantiles


def replay_timing(timing, lock, census, logical):
    require(set(timing) == {"paired_sweeps", "matched_logical_units_per_sweep", "logical_requests_per_sweep",
                            "all_timed_focal_views_exact_on_every_repeat", "practical_saturated_throughput_passed",
                            "schedules", "paired_median_sustained_throughput_lift"}
            and timing["paired_sweeps"] == lock["timing_pairs"]
            and timing["matched_logical_units_per_sweep"] == sum(s["logical_units"] for s in census.values())
            and timing["logical_requests_per_sweep"] == logical
            and timing["all_timed_focal_views_exact_on_every_repeat"] is True
            and set(timing["schedules"]) == set(MODES), "incomplete synchronized serving clocks")
    walls = {}
    for mode in MODES:
        cell = timing["schedules"][mode]
        require(set(cell) == {"sweep_wall_seconds", "sweep_wall_ms_p50_p95", "logical_requests_per_second_p50_p95",
                              "matched_logical_unit_wall_ms_p50_p95", "matched_logical_unit_device_ms_p50_p95"},
                "unexpected synchronized clock fields")
        wall = cell["sweep_wall_seconds"]
        walls[mode] = wall
        require(len(wall) == lock["timing_pairs"] and all(isfinite(t) and t > 0 for t in wall),
                "invalid reported whole-sweep clocks")
        expected = {"sweep_wall_ms_p50_p95": q50_q95([t * 1000 for t in wall]),
                    "logical_requests_per_second_p50_p95": q50_q95([logical / t for t in wall])}
        for field, values in expected.items():
            actual = cell[field]
            require(len(actual) == 2 and all(isclose(x, y, rel_tol=1.e-12)
                                            for x, y in zip(actual, values, strict=True)),
                    "p50/p95 workload arithmetic does not replay")
        for field in ("matched_logical_unit_wall_ms_p50_p95", "matched_logical_unit_device_ms_p50_p95"):
            x = cell[field]
            require(len(x) == 2 and 0 < x[0] <= x[1] and all(isfinite(t) for t in x), "invalid matched-unit percentiles")
    lift = median(b / a - 1 for a, b in zip(walls["one_view"], walls["mirrored"], strict=True))
    practical = lift >= lock["sustained_throughput_lift_gate"]
    require(isclose(timing["paired_median_sustained_throughput_lift"], lift, abs_tol=1.e-12, rel_tol=1.e-12)
            and timing["practical_saturated_throughput_passed"] is practical, "sustained throughput gate does not replay")
    return practical


def admission_check(data, pins, shapes, census, lock):
    required = {"go", "wire_opened", "projected_seconds", "peak_gpu", "generated_canary",
                "max_generated_wall_seconds_by_shape", "prospective_call_bound_by_shape", "model_load_seconds"}
    require(set(data) == required | set(PIN_FIELDS) and {k: data[k] for k in PIN_FIELDS} == pins
            and data["wire_opened"] is False and type(data["go"]) is bool, "bad generated safety receipt")
    counts = data["prospective_call_bound_by_shape"]
    walls = data["max_generated_wall_seconds_by_shape"]
    require(set(counts) == set(walls) == set(census)
            and all(isfinite(t) and t > 0 for t in walls.values()), "wrong generated preflight shapes")
    for shape, batches in shell_counts(shapes).items():
        target = sum(census[shape][mode]["physical_batches"] for mode in MODES)
        require(counts[shape] == 2 * batches + (1 + lock["timing_pairs"]) * target,
                "generated allocation omitted native calls")
    peak = data["peak_gpu"]
    require(set(peak) == {"allocated_bytes", "reserved_bytes"} and all(type(t) is int and t >= 0 for t in peak.values()),
            "malformed generated allocation")
    projected = data["projected_seconds"]
    minimum = lock["limits"]["closure_s"] + lock["limits"]["headroom"] * sum(counts[k] * walls[k] for k in walls)
    require(isfinite(projected) and projected >= minimum - 1.e-9 and isfinite(data["model_load_seconds"])
            and data["model_load_seconds"] >= 0, "generated resource projection omitted controlled work")
    limit = lock["limits"]
    require(data["go"] is (projected <= limit["projection_s"] and max(peak.values()) <= limit["peak_bytes"]),
            "generated resource gate does not replay")
    c = data["generated_canary"]
    flags = {"scalar_truth_table_exact", "full_stock_choice_tie_exact", "masked_id_bitwise_invariant",
             "unmasked_positive", "future_causal_bitwise_invariant"}
    require(set(c) == flags | {"max_stock_label_logit_difference"} and all(c[k] is True for k in flags)
            and isfinite(c["max_stock_label_logit_difference"]) and c["max_stock_label_logit_difference"] >= 0,
            "generated causal canary changed")
    return data["go"]


def verify_record(path, pin, cfg, models, lock236, lock, shapes, census, peer_n):
    terminal = checked(path, pin)
    tag = terminal["tag"]
    pins = {"study": lock["study"], "tag": tag, "source_sha256": lock236["base_role_source_sha256"],
            "historical_e209_score_sha256": lock236["historical_e209_score_sha256"],
            "e248_lock_sha256": digest(HERE / "SCORE_LOCK_E248.json")}
    expect = {key(cfg["checkpoints"][i]) for i in lock236["checkpoint_indices"]}
    require(tag in expect and {k: terminal[k] for k in PIN_FIELDS} == pins, "terminal provenance changed")
    status = terminal["status"]
    result = {"status": status, "terminal_sha256": pin}
    if status in PHASE_STOPS:
        require(set(terminal) == set(PIN_FIELDS) | {"status"}, "unexpected fields in stop receipt")
        return tag, result
    if status == "generated-resource-stop":
        require(set(terminal) == set(PIN_FIELDS) | {"status", "admission_sha256"}, "unexpected fields in generated stop")
        a = checked(path.parent / "generated-admission.json", terminal["admission_sha256"])
        require(not admission_check(a, pins, shapes, census, lock), "unwarranted generated resource stop")
        result["generated_admission_sha256"] = terminal["admission_sha256"]
        return tag, result
    statuses = ("historical-reference-mismatch", "peer-regroup-mismatch", "serving-schedule-mismatch",
                "timed-repeat-mismatch", "sealed-complete")
    require(status in statuses and set(terminal) == set(PIN_FIELDS) | {"status", "aggregate_sha256", "elapsed_seconds"}
            and 0 < terminal["elapsed_seconds"] <= lock["limits"]["application_s"], "invalid native terminal")
    report = checked(path.parent / "aggregate.json", terminal["aggregate_sha256"])
    expected_fields = set(PIN_FIELDS) | RUN_FIELDS
    if status != statuses[0]:
        expected_fields.add("peer_regroup")
    if status in statuses[2:]:
        expected_fields |= {"schedules_by_shape", "schedule_exact"}
    if status == "timed-repeat-mismatch":
        expected_fields.add("timed_repeat_mismatch")
    if status == "sealed-complete":
        expected_fields.add("peak_gpu")
    require(set(report) == expected_fields and {k: report[k] for k in PIN_FIELDS} == pins
            and report["runtime"] == cfg["runtime"] and report["adapter_sha256"] == models[tag]["adapter_sha256"]
            and HEX.fullmatch(report["historical_checkpoint_score_sha256"])
            and report["historical_layout_batches_by_shape"] == shell_counts(shapes), "source, runtime or aggregate shape changed")
    require(all(report[k] is False for k in ("source_labels_or_direction_assignments_opened", "per_case_values_written",
                                             "semantic_quality_graded", "singleton_latency_measured")),
            "out-of-scope serving assertion or private export")
    a = checked(path.parent / "generated-admission.json", report["generated_admission_sha256"])
    require(admission_check(a, pins, shapes, census, lock), "native source opened before generated admission")
    views, logical = lock236["presentations"], lock236["rows"]
    require((metric(report["reference"], views) == views) is (status != statuses[0]),
            "historical exactness disposition changed")
    if status != statuses[0]:
        replay = report["peer_regroup"]
        require(set(replay) == {"all_views", "changed_peers", "preserved_peers", "all_views_by_shape",
                                "width_cardinality_physical_row_tokens_positions_preserved"}
                and replay["width_cardinality_physical_row_tokens_positions_preserved"] is True,
                "non-peer inputs were changed")
        good = metric(replay["all_views"], views)
        by_shape = replay["all_views_by_shape"]
        require(by_shape.keys() == shell_counts(shapes).keys()
                and good == sum(metric(by_shape[f"{w}/{b}"], b * n) for (w, b), n in shapes.items()),
                "missing numerical comparison at a historical width/cardinality shape")
        require(good == metric(replay["changed_peers"], peer_n) + metric(replay["preserved_peers"], views - peer_n)
                and (good == views) is (status != statuses[1]), "peer or tail fidelity disposition changed")
    if status in statuses[2:]:
        require(report["schedules_by_shape"] == census and set(report["schedule_exact"]) == set(MODES),
                "schedule denominators or filler accounting changed")
        exact = {m: metric(report["schedule_exact"][m], n)
                 for m, n in (("one_view", logical), ("mirrored", views))}
        require((exact == {"one_view": logical, "mirrored": views}) is (status != statuses[2]),
                "serving schedule exactness disposition changed")
    if status == "timed-repeat-mismatch":
        failure = report["timed_repeat_mismatch"]
        require(set(failure) == {"mode", "pair", "counts"} and failure["mode"] in MODES
                and type(failure["pair"]) is int and 0 <= failure["pair"] < lock["timing_pairs"], "invalid timing stop")
        n = logical if failure["mode"] == "one_view" else views
        require(metric(failure["counts"], n) < n, "timed repeat stop had no observed mismatch")
    if status == "sealed-complete":
        peak = report["peak_gpu"]
        require(set(peak) == {"allocated_bytes", "reserved_bytes"}
                and all(type(n) is int and 0 <= n <= lock["limits"]["peak_bytes"] for n in peak.values()),
                "native allocator guard failed")
        replay_timing(report["timing"], lock, census, logical)
    else:
        require(report["timing"] is None, "timing publication crossed a failed gate")
    result.update(aggregate_sha256=terminal["aggregate_sha256"], data=report)
    return tag, result


def summarize(args):
    cfg, _, models, lock236, _, lock, shapes, census, peer_n = design_e248()
    roster = [key(cfg["checkpoints"][i]) for i in lock236["checkpoint_indices"]]
    evidence = {}
    for path, pin in args.terminal:
        tag, item = verify_record(Path(path), pin, cfg, models, lock236, lock, shapes, census, peer_n)
        require(tag not in evidence, "duplicate frozen arm")
        evidence[tag] = item
    require(set(evidence) == set(roster), "summary needs all three frozen checkpoint terminals")
    qualified = all(r["status"] == "sealed-complete" for r in evidence.values())
    practical = qualified and all(r["data"]["timing"]["practical_saturated_throughput_passed"]
                                  for r in evidence.values())
    print("E248 independently verified aggregate", write(args.output, {
        "study": lock["study"], "aggregate_only": True, "checkpoint_order": roster,
        "all_three_exact_serving_timing_complete": qualified,
        "all_three_practical_saturated_throughput_passed": practical,
        "semantic_qualification": "pending separate grade",
        "singleton_latency_measured": False,
        "checkpoints": evidence,
    }, sync=True))


if __name__ == "__main__":
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    p.add_argument("--terminal", nargs=2, action="append", metavar=("PATH", "SHA256"), required=True)
    p.add_argument("--output", type=Path, required=True)
    summarize(p.parse_args())
