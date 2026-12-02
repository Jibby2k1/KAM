"""Long generated E258 replay with a same-hardware widened-dot graph control."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

import readiness_e258 as e258

HERE = Path(__file__).resolve().parent
LOCK_PATH = HERE / "E265_LOCK.json"
ROUTES = ("stock", "stock_repeat", "fixed", "T1")
CLOCKS = ("wall_ms_per_update", "cuda_event_ms_per_update")
K1_FIELDS = ("logits_and_loss", "route_ids_including_order", "route_weights", "model_parameters_and_buffers",
             "original_gradients", "adamw_step_first_and_second_moments")
PRECISION = "bf16_autocast"


class BitMismatch(ValueError):
    def __init__(self, width, phase, graph_update, differences):
        super().__init__(f"K1 exactness failed at width {width}, {phase}, graph update {graph_update}")
        self.receipt = {"width": width, "phase": phase, "graph_update": graph_update, "differences": differences}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checked(path, pin):
    payload = path.read_bytes()
    e258.require(sha256(payload).hexdigest() == pin, "a committed generated receipt changed")
    return json.loads(payload)


def seal(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    return digest(path)


def design():
    current = json.loads(LOCK_PATH.read_bytes())
    old = e258.lock()
    e258.require(digest(HERE / "E258_STAGE.sha256") == current["inherited_e258_stage_sha256"],
                 "the inherited E258 source manifest changed")
    receipt = checked(HERE / "inherited-e258-l4-aggregate.json", current["inherited_e258_l4_receipt_sha256"])
    runtime = current["runtime"]
    e258.require(all(receipt[k] == v for k, v in runtime.items())
                 and all(runtime[k] == old[k] for k in ("gpu", "torch", "cuda"))
                 and receipt["study"] == old["study"] and receipt["generated_only"] is True
                 and receipt["exact_gates_passed"] is True and receipt["all_registered_wall_speed_gates_passed"] is True
                 and receipt["isolated_kernel_replacement_observed_all_layouts"] is True
                 and receipt["cuda_executed"] is True, "the inherited L4 exactness and speed admission changed")
    roster = {f"{s}/{w}/{p}" for s in old["seeds"] for w in old["shape_widths"] for p in ("fp32", PRECISION)}
    e258.require(set(receipt["trajectories"]) == roster
                 and all(c["eager_exact_updates"] == old["timing_warmup"] + old["training_eager_updates"]
                         and c["graph_exact_updates_before_timing"] == old["training_graph_updates"]
                         and c["exact_timed_block_endpoints"] == old["timing_pairs"]
                         and c["registered_wall_speed_gate_passed"] is True
                         for c in receipt["trajectories"].values()), "inherited L4 trajectories are incomplete")
    seeds, widths = current["seed_order"], current["width_order"]
    e258.require(len(seeds) == len(set(seeds)) == 3 and set(seeds).isdisjoint(old["seeds"])
                 and all(s not in e258.old.prior.SEEDS for s in seeds)
                 and widths == old["shape_widths"] == [48, 80]
                 and current["batch"] == old["shape_batch"] == 64 and current["precision"] == PRECISION
                 and current["graph_updates"] == 1024 == current["initial_per_step_graph_checks"]
                 + current["timed_blocks"] * current["updates_per_timed_block"]
                 and current["timed_blocks"] % 3 == 0
                 and current["timed_arm_order"] == ["stock", "fixed", "T1"]
                 and current["practical_stock_to_fixed_wall_saving"] == old["minimum_median_savings"],
                 "E265 paired tape, precision, workload or arm scope changed")
    return current


class DotLane(e258.Lane):
    def __init__(self, seed, device):
        self.mode, self.precision, self.device = "T1", PRECISION, device
        self.net = e258.old.make(seed, "T1", device).train()
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=.001, weight_decay=.01,
                                     fused=True, capturable=True) if device == "cuda" else torch.optim.AdamW(
                                         self.net.parameters(), lr=.001, weight_decay=.01)
        self.routes = []
        self.handles = ()
        e258.require(not self.net.memory_layers and self.net.config.d_ff > 128, "widened dot is not the original T1")


def tape(lock, seed, width, count, batch, device):
    raw = e258.data(seed, lock["generated_tape_split"], count, batch, width, "cpu")
    x, y = [torch.stack(v) for v in zip(*raw, strict=True)]
    e258.require(x.shape == (count, batch, width) and y.shape == (count, batch),
                 "generated paired tape geometry changed")
    h = sha256()
    for t in (x, y):
        h.update(str(tuple(t.shape)).encode("ascii") + b"\n")
        h.update(t.to(torch.uint8).numpy().tobytes())
    return tuple(zip(x.to(device), y.to(device), strict=True)), h.hexdigest()


def lanes_for(lock, seed, device):
    lanes = {mode: e258.Lane(seed, mode, PRECISION, device) for mode in e258.MODES}
    lanes["T1"] = DotLane(seed, device)
    counts = {mode: sum(p.numel() for p in lane.net.parameters()) for mode, lane in lanes.items()}
    e258.require(counts == lock["base_parameter_counts"]
                 and all(p.dtype == torch.float32 for lane in lanes.values() for p in lane.net.parameters()),
                 "parameter budget or FP32 optimizer master dtype changed")
    ref = lanes["stock"].net.state_dict()
    for mode in ("stock_repeat", "fixed"):
        by_name = lanes[mode].net.state_dict()
        e258.require(ref.keys() == by_name.keys() and all(e258.bits(v, by_name[k]) for k, v in ref.items()),
                     "the K1 lanes did not begin at identical parameters and buffers")
    return lanes


def compare(lanes, outputs, width, phase, graph_update, age):
    base = e258.collect(lanes["stock"], outputs["stock"])
    e258.require(set(base) == set(K1_FIELDS), "K1 field set changed")
    changed = {}
    for mode in ("stock_repeat", "fixed"):
        candidate = e258.collect(lanes[mode], outputs[mode])
        for name, target in base.items():
            actual = candidate[name]
            if actual.shape != target.shape or actual.dtype != target.dtype:
                changed.setdefault(mode, {})[name] = {"layout_matches": False}
            elif not e258.bits(actual, target):
                changed.setdefault(mode, {})[name] = {
                    "layout_matches": True, "changed_bytes": int(torch.count_nonzero(actual != target)),
                    "compared_bytes": target.numel(),
                }
    if changed:
        raise BitMismatch(width, phase, graph_update, changed)
    for lane in lanes.values():
        lane.age(age)
    dot = lanes["T1"]
    output = outputs["T1"]
    numeric = (*output, *(p.grad for p in dot.net.parameters()))
    e258.require(output[0].dtype == torch.bfloat16 and not dot.routes and all(t is not None for t in numeric)
                 and bool(torch.stack([torch.isfinite(t).all() for t in numeric]).all()),
                 "widened dot did not produce a finite BF16 training observation")
    return {name: data.numel() for name, data in base.items()}


def block_order(lock, slot, width, block):
    order = lock["timed_arm_order"]
    phase = (slot + lock["width_order"].index(width) + block) % len(order)
    return order[phase:] + order[:phase]


def timing_stats(timing):
    out = {}
    for clock in CLOCKS:
        by_mode = {mode: [block[clock] for block in rows] for mode, rows in timing.items()}
        e258.require(all(all(isfinite(n) and n > 0 for n in v) for v in by_mode.values())
                     and len({len(v) for v in by_mode.values()}) == 1, "synchronized paired block clocks invalid")
        stock, fixed, t1 = (by_mode[m] for m in ("stock", "fixed", "T1"))
        out[clock] = {
            "by_arm_p50_p95": {m: np.quantile(x, (.5, .95)).tolist() for m, x in by_mode.items()},
            "paired_median_stock_to_fixed_fractional_saving": median(1 - b / a for a, b in zip(stock, fixed, strict=True)),
            "paired_median_fixed_over_T1_ratio": median(b / c for b, c in zip(fixed, t1, strict=True)),
            "paired_median_stock_over_T1_ratio": median(a / c for a, c in zip(stock, t1, strict=True)),
            "paired_median_fixed_minus_T1_ms": median(b - c for b, c in zip(fixed, t1, strict=True)),
        }
    return out


def time_guard(lock, started):
    e258.require(perf_counter() - started <= lock["limits"]["application_seconds"]
                 and torch.cuda.max_memory_reserved() <= lock["limits"]["peak_cuda_reserved_bytes"],
                 "application or memory limit reached")


def run_width(lock, slot, width, started):
    seed, batch = lock["seed_order"][slot], lock["batch"]
    warm, initial = lock["warmup_updates"], lock["initial_per_step_graph_checks"]
    blocks, at_once = lock["timed_blocks"], lock["updates_per_timed_block"]
    count = warm + lock["graph_updates"]
    shared, tape_pin = tape(lock, seed, width, count, batch, "cuda")
    lanes = lanes_for(lock, seed, "cuda")
    validated = []
    try:
        warm_stream = torch.cuda.Stream()
        warm_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm_stream):
            for k, (x, y) in enumerate(shared[:warm], 1):
                outputs = {mode: lane.step(x, y) for mode, lane in lanes.items()}
                compare(lanes, outputs, width, f"warmup-{k}", 0, k)
        torch.cuda.current_stream().wait_stream(warm_stream)
        for lane in lanes.values():
            lane.compile_graph(*shared[warm])
            lane.age(warm)
        for k, (x, y) in enumerate(shared[warm:warm + initial], 1):
            outputs = {mode: lane.replay(x, y) for mode, lane in lanes.items()}
            checked_bytes = compare(lanes, outputs, width, "initial-per-step", k, warm + k)
            validated.append({"graph_update": k, "exact_bytes_per_field": checked_bytes})
        timing = {mode: [] for mode in lock["timed_arm_order"]}
        order = []
        for block in range(blocks):
            time_guard(lock, started)
            start = warm + initial + block * at_once
            tape_block = shared[start:start + at_once]
            current_order = block_order(lock, slot, width, block)
            for mode in current_order:
                timing[mode].append(e258.timed_block(lanes[mode].replay, tape_block))
            for x, y in tape_block:
                lanes["stock_repeat"].replay(x, y)
            graph_at = initial + (block + 1) * at_once
            outputs = {mode: lane.outputs for mode, lane in lanes.items()}
            checked_bytes = compare(lanes, outputs, width, "timed-block-endpoint", graph_at, warm + graph_at)
            validated.append({"graph_update": graph_at, "exact_bytes_per_field": checked_bytes})
            order.append(current_order)
        report = timing_stats(timing)
        return {
            "width": width, "seed": seed, "generated_tape_sha256": tape_pin,
            "warmup_updates_per_arm": warm, "exact_initial_graph_updates": initial,
            "exact_timed_block_endpoints": blocks, "optimizer_updates_all_arms": count,
            "graph_updates_per_arm": lock["graph_updates"], "graph_supervised_examples_per_arm": lock["graph_updates"] * batch,
            "timed_graph_updates_per_arm": blocks * at_once, "timed_block_updates_each": at_once,
            "timed_supervised_examples_per_arm": blocks * at_once * batch,
            "stock_stock_repeat_fixed_exact": True, "verified_graph_points": validated,
            "timed_mode_order_by_block": order, "input_staging_inside_timers": True,
            "timing_blocks": timing, "timing": report,
            "practical_stock_to_fixed_wall_saving_passed":
                report["wall_ms_per_update"]["paired_median_stock_to_fixed_fractional_saving"]
                >= lock["practical_stock_to_fixed_wall_saving"],
        }
    finally:
        for lane in lanes.values():
            lane.close()


def main(a):
    lock = design()
    import triton

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    e258.require(torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(),
                 "registered GPU BF16 runtime unavailable")
    seen = {"gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
            "torch": torch.__version__, "triton": triton.__version__}
    e258.require(seen == lock["runtime"], "registered E258 runtime changed")
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    width_order = lock["width_order"][::1 if a.slot % 2 == 0 else -1]
    results = {}
    for width in width_order:
        results[str(width)] = run_width(lock, a.slot, width, start)
        torch.cuda.empty_cache()
        time_guard(lock, start)
    result = {
        "study": lock["study"], "lock_sha256": digest(LOCK_PATH), "slot": a.slot,
        "fixed_seed": lock["seed_order"][a.slot], "runtime": seen, "generated_only": True,
        "parameter_counts": lock["base_parameter_counts"], "precision": lock["precision"],
        "width_execution_order": width_order, "widths": results,
        "strict_K1_parity_both_widths": True, "timing_eligible_for_three_seed_replay": True,
        "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "application_seconds": perf_counter() - start,
    }
    pin = seal(a.output / "aggregate.json", result)
    seal(a.output / "terminal.json", {"study": lock["study"], "lock_sha256": digest(LOCK_PATH),
                                      "slot": a.slot, "status": "sealed-exact-complete", "aggregate_sha256": pin})
    print("E265 exact generated seed receipt", pin, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    p.add_argument("--slot", type=int, choices=(0, 1, 2), required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(mode=0o700)
    try:
        main(a)
    except (ValueError, AssertionError, RuntimeError, ImportError, OSError) as error:
        report = {"exception": type(error).__name__, "reason": str(error)[:500], "timing_eligible": False}
        if isinstance(error, BitMismatch):
            report["difference"] = error.receipt
        stop_pin = seal(a.output / "stop.json", report)
        seal(a.output / "terminal.json", {"study": "kam-e265-k1-fixed-order-1024-graph-v1",
                                          "lock_sha256": digest(LOCK_PATH), "slot": a.slot,
                                          "status": "stopped", "stop_sha256": stop_pin})
        raise
