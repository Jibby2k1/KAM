"""Independent terminal, timing and fixed tape replay for all E265 GPU seeds."""
from argparse import ArgumentParser
from math import floor, isclose, isfinite
import os
from pathlib import Path
from statistics import median

import torch

from run_e265 import CLOCKS, K1_FIELDS, LOCK_PATH, checked, design, digest, e258, seal, tape

RECEIPT_FIELDS = ("study", "lock_sha256", "slot", "status")


def quantile(values, q):
    t = sorted(values)
    index = (len(t) - 1) * q
    i = floor(index)
    return t[i] + (index - i) * (t[min(i + 1, len(t) - 1)] - t[i])


def clock_proof(report, timing, clock, lock):
    stock, fixed, t1 = [[r[clock] for r in timing[m]] for m in ("stock", "fixed", "T1")]
    n = lock["timed_blocks"]
    e258.require(all(len(v) == n and all(isfinite(t) and t > 0 for t in v) for v in (stock, fixed, t1)),
                 "invalid matched block clock count or duration")
    expect = {
        "by_arm_p50_p95": {m: [quantile(v, .5), quantile(v, .95)]
                          for m, v in (("stock", stock), ("fixed", fixed), ("T1", t1))},
        "paired_median_stock_to_fixed_fractional_saving": median(1 - b / a for a, b in zip(stock, fixed, strict=True)),
        "paired_median_fixed_over_T1_ratio": median(b / c for b, c in zip(fixed, t1, strict=True)),
        "paired_median_stock_over_T1_ratio": median(a / c for a, c in zip(stock, t1, strict=True)),
        "paired_median_fixed_minus_T1_ms": median(b - c for b, c in zip(fixed, t1, strict=True)),
    }
    e258.require(set(report) == set(expect), "timing statistic roster changed")
    for k, x in expect.items():
        if isinstance(x, dict):
            e258.require(set(report[k]) == set(x) and all(len(report[k][m]) == 2 and all(
                isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) for a, b in zip(x[m], report[k][m], strict=True))
                for m in x), "p50 or p95 clock does not replay")
        else:
            e258.require(isclose(report[k], x, rel_tol=1e-12, abs_tol=1e-12), "paired timing arithmetic did not replay")
    return expect


def width_proof(result, slot, width, lock):
    seed, batch = lock["seed_order"][slot], lock["batch"]
    total, warm = lock["graph_updates"], lock["warmup_updates"]
    initial, n, m = (lock[k] for k in ("initial_per_step_graph_checks", "timed_blocks", "updates_per_timed_block"))
    _, source_pin = tape(lock, seed, width, total + warm, batch, "cpu")
    e258.require(result["width"] == width and result["seed"] == seed and source_pin == result["generated_tape_sha256"]
                 and result["warmup_updates_per_arm"] == warm and result["exact_initial_graph_updates"] == initial
                 and result["exact_timed_block_endpoints"] == n and result["optimizer_updates_all_arms"] == total + warm
                 and result["graph_updates_per_arm"] == total and result["graph_supervised_examples_per_arm"] == total * batch
                 and result["timed_graph_updates_per_arm"] == n * m and result["timed_block_updates_each"] == m
                 and result["timed_supervised_examples_per_arm"] == n * m * batch
                 and result["stock_stock_repeat_fixed_exact"] is True and result["input_staging_inside_timers"] is True,
                 "generated tape, step or strict parity scope changed")
    checkpoints = result["verified_graph_points"]
    expected = [*range(1, initial + 1), *(initial + (i + 1) * m for i in range(n))]
    e258.require([p["graph_update"] for p in checkpoints] == expected, "missing registered exact trajectory check")
    counts = checkpoints[0]["exact_bytes_per_field"]
    grad_bytes = lock["base_parameter_counts"]["stock"] * 4
    e258.require(set(counts) == set(K1_FIELDS) and counts["logits_and_loss"] == batch * width * 70 * 2 + 4
                 and counts["route_ids_including_order"] == 2 * batch * width * 4 * 8
                 and counts["route_weights"] in (2 * batch * width * 4 * 2, 2 * batch * width * 4 * 4)
                 and counts["original_gradients"] == grad_bytes and counts["model_parameters_and_buffers"] >= grad_bytes
                 and counts["adamw_step_first_and_second_moments"] > 2 * grad_bytes
                 and all(p["exact_bytes_per_field"] == counts for p in checkpoints), "exact byte coverage changed")
    orders = result["timed_mode_order_by_block"]
    arm_order = lock["timed_arm_order"]
    e258.require(len(orders) == n and all(order == [arm_order[(slot + lock["width_order"].index(width) + b + j) % 3]
                 for j in range(3)] for b, order in enumerate(orders)), "frozen paired timing order changed")
    blocks = result["timing_blocks"]
    e258.require(set(blocks) == set(arm_order)
                 and all(set(entry) == set(CLOCKS) for rs in blocks.values() for entry in rs)
                 and set(result["timing"]) == set(CLOCKS), "unexpected timing arm or clock")
    proof = {clock: clock_proof(result["timing"][clock], blocks, clock, lock) for clock in CLOCKS}
    practical = proof["wall_ms_per_update"]["paired_median_stock_to_fixed_fractional_saving"] >= lock["practical_stock_to_fixed_wall_saving"]
    e258.require(result["practical_stock_to_fixed_wall_saving_passed"] is practical, "practical timing decision changed")
    return proof, practical


def read_terminal(path, pin, lock):
    t = checked(path, pin)
    slot = t["slot"]
    e258.require(type(slot) is int and 0 <= slot < len(lock["seed_order"]) and t["study"] == lock["study"]
                 and t["lock_sha256"] == digest(LOCK_PATH), "terminal did not bind a fixed seed slot")
    status = t["status"]
    if status == "stopped":
        e258.require(set(t) == {*RECEIPT_FIELDS, "stop_sha256"}, "invalid stop terminal")
        stopped = checked(path.parent / "stop.json", t["stop_sha256"])
        e258.require(stopped["timing_eligible"] is False, "stopped seed exposed a practical clock")
        return slot, {"status": status, "terminal_sha256": pin, "stop_sha256": t["stop_sha256"], "stop": stopped}
    e258.require(status == "sealed-exact-complete" and set(t) == {*RECEIPT_FIELDS, "aggregate_sha256"}, "unknown terminal")
    result = checked(path.parent / "aggregate.json", t["aggregate_sha256"])
    widths = lock["width_order"]
    e258.require(all(result[k] == t[k] for k in ("study", "lock_sha256", "slot"))
                 and result["fixed_seed"] == lock["seed_order"][slot] and result["runtime"] == lock["runtime"]
                 and result["generated_only"] is True and result["parameter_counts"] == lock["base_parameter_counts"]
                 and result["strict_K1_parity_both_widths"] is True and result["timing_eligible_for_three_seed_replay"] is True
                 and result["precision"] == lock["precision"] and result["width_execution_order"] == (widths if slot % 2 == 0 else widths[::-1])
                 and set(result["widths"]) == set(map(str, widths))
                 and 0 < result["application_seconds"] <= lock["limits"]["application_seconds"]
                 and 0 < result["peak_cuda_allocated_bytes"] <= result["peak_cuda_reserved_bytes"]
                 <= lock["limits"]["peak_cuda_reserved_bytes"], "wrong seed, runtime, memory or width receipt")
    proof = {str(w): width_proof(result["widths"][str(w)], slot, w, lock) for w in widths}
    return slot, {"status": status, "terminal_sha256": pin, "aggregate_sha256": t["aggregate_sha256"],
                  "widths": {w: {"timings": clocks, "practical_stock_to_fixed_wall_saving_passed": gate}
                             for w, (clocks, gate) in proof.items()}}


def summarize(terminals, output, lock):
    e258.require(len(terminals) == len(lock["seed_order"])
                 and len({str(p) for p, _ in terminals}) == len(terminals)
                 and len({pin for _, pin in terminals}) == len(terminals), "three distinct terminal seals required")
    results = {}
    for p, pin in terminals:
        slot, value = read_terminal(Path(p), pin, lock)
        e258.require(slot not in results, "duplicate paired seed slot")
        results[slot] = value
    exact = all(r["status"] == "sealed-exact-complete" for r in results.values())
    common = {"study": lock["study"], "aggregate_only": True, "generated_only": True, "seed_order": lock["seed_order"],
              "lock_sha256": digest(LOCK_PATH), "three_seed_exact_K1_parity_passed": exact,
              "timing_release_eligible": exact}
    if not exact:
        records = {str(s): {k: v for k, v in cell.items() if k != "widths"} for s, cell in results.items()}
        return seal(output, {**common, "terminals": records}), False
    by_width = {}
    for width in map(str, lock["width_order"]):
        by_seed = [results[slot]["widths"][width] for slot in range(len(lock["seed_order"]))]
        by_clock = {}
        for clock in CLOCKS:
            rows = [cell["timings"][clock] for cell in by_seed]
            field = "paired_median_fixed_over_T1_ratio"
            by_clock[clock] = {
                "fixed_over_T1_by_seed": [r[field] for r in rows],
                "fixed_over_T1_median_of_seed_medians": median(r[field] for r in rows),
                "stock_over_T1_by_seed": [r["paired_median_stock_over_T1_ratio"] for r in rows],
                "stock_to_fixed_fractional_saving_by_seed": [r["paired_median_stock_to_fixed_fractional_saving"] for r in rows],
                "per_seed_p50_p95_by_arm": [r["by_arm_p50_p95"] for r in rows],
            }
        by_width[width] = {"clock_results": by_clock,
                           "all_three_practical_savings_passed": all(r["practical_stock_to_fixed_wall_saving_passed"] for r in by_seed)}
    return seal(output, {**common, "terminals": {str(s): r for s, r in results.items()},
                         "parameter_counts": lock["base_parameter_counts"], "widths": by_width,
                         "input_staging_in_all_reported_clocks": True,
                         "graph_updates_per_arm_per_seed_width": lock["graph_updates"]}), True


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = ArgumentParser(description=__doc__)
    p.add_argument("--terminal", nargs=2, action="append", required=True, metavar=("PATH", "SHA256"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    receipt, passed = summarize(a.terminal, a.output, design())
    print("E265 independent summary", receipt)
    raise SystemExit(0 if passed else 2)
