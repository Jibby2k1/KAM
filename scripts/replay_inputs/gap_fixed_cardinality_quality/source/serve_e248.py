"""One RTX checkpoint for E248, with native fidelity gates before serving clocks."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic, monotonic_ns
import os
from collections import defaultdict

from common import HERE, digest, key, require, write
from control_e248 import design_e248, shell_counts
from layout_e236 import Work, address, original_work
from layout_e248 import (MODES, Launch, audit_regroup, audit_serving, exact_counts,
                         regroup, serving_census, serving_units, summarize_clocks, unit_output)
from legacy_runner import clear, guard, model_setup, peaks, runtime
from reader import canary, label_columns, synthetic
from release_e209 import add_release, release_args
from score_e209 import authenticate_wire
from serve_e236 import full_only_builder, geometry_equal, limits_check, original_scores, readout


def focal_readout(dec, launch, pad, labels, events):
    torch = dec.torch
    task = launch.work
    batch = full_only_builder(torch, task.rows, task.width, pad, "cuda", labels)
    before, after = events
    before.record()
    scores = label_columns(dec, batch, labels, "full")
    selected = scores[:len(launch.focal)] if launch.focal == tuple(range(len(launch.focal))) else scores[list(launch.focal)]
    after.record()
    values = selected.cpu().tolist()
    torch.cuda.synchronize()
    event_s = before.elapsed_time(after) / 1000
    coords = (address(task.rows[slot]) for slot in launch.focal)
    observed = dict(zip(coords, values, strict=True))
    require(len(observed) == len(launch.focal) and event_s > 0, "incomplete focal transfer or device clock")
    return observed, event_s


def generated_admission(dec, cfg, lock, shapes, census, pad, labels, started, events):
    lim = lock["limits"]
    torch = dec.torch
    canaries = canary(dec, pad, labels, cfg)
    walls, calls = {}, {}
    for (width, count), batches in sorted(shapes.items()):
        guard(started, lim)
        rows = tuple(synthetic(count, width, lock["canary_seed"] + width + count))
        base = Work(width, rows)
        all_focal = Launch(base, tuple(range(count)))
        part_focal = Launch(base, tuple(range(count // 2)))
        require(geometry_equal(torch, rows, width, pad, "cuda", labels), "generated full input geometry changed")
        initial, _ = readout(dec, base, pad, labels, events)
        reference = dict(zip(map(address, rows), initial, strict=True))
        elapsed = []
        for _ in range(lim["warm_repeats"]):
            guard(started, lim)
            replay, clocks = readout(dec, base, pad, labels, events)
            again = dict(zip(map(address, rows), replay, strict=True))
            require(exact_counts(reference, again)["bitwise_exact"] == count, "generated replay instability")
            elapsed.append(clocks[0])
            for launch in (all_focal, part_focal):
                torch.cuda.synchronize()
                initial_ns = monotonic_ns()
                observed, _ = focal_readout(dec, launch, pad, labels, events)
                elapsed.append((monotonic_ns() - initial_ns) / 1.e9)
                require(set(observed) == {address(rows[i]) for i in launch.focal}
                        and exact_counts(reference, observed)["bitwise_exact"] == len(launch.focal),
                        "generated focal routing or full-only parity changed")
        k = f"{width}/{count}"
        walls[k] = max(elapsed)
        timing = sum(census[k][mode]["physical_batches"] for mode in MODES)
        calls[k] = 2 * batches + (1 + lock["timing_pairs"]) * timing
    torch.cuda.synchronize()
    memory = peaks(torch)
    estimate = monotonic() - started + lim["headroom"] * sum(calls[k] * walls[k] for k in calls) + lim["closure_s"]
    return {"go": estimate <= lim["projection_s"] and max(memory.values()) <= lim["peak_bytes"],
            "wire_opened": False, "projected_seconds": estimate, "peak_gpu": memory,
            "generated_canary": canaries, "max_generated_wall_seconds_by_shape": walls,
            "prospective_call_bound_by_shape": calls}


def capture(dec, tasks, pad, labels, started, limits, events):
    observations = {}
    for task in tasks:
        guard(started, limits)
        columns, _ = readout(dec, task, pad, labels, events)
        for row, value in zip(task.rows, columns, strict=True):
            k = address(row)
            require(k not in observations, "numerical comparison produced duplicate coordinates")
            observations[k] = value
        limits_check(dec.torch, limits)
    return observations


def sweep(dec, units, mode, pad, labels, started, limits, events):
    torch = dec.torch
    torch.cuda.synchronize()
    start = monotonic_ns()
    observations, samples, outcomes = {}, [], []
    for unit in units:
        guard(started, limits)
        initial = monotonic_ns()
        device = 0.
        unit_columns = {}
        for launch in getattr(unit, mode):
            rows, event_s = focal_readout(dec, launch, pad, labels, events)
            require(not (unit_columns.keys() & rows.keys()), "overlapping focal views within unit")
            unit_columns.update(rows)
            device += event_s
        outcomes.extend(unit_output(unit, mode, unit_columns))
        require(not (observations.keys() & unit_columns.keys()), "overlapping logical units")
        observations.update(unit_columns)
        torch.cuda.synchronize()
        samples.append(((monotonic_ns() - initial) / 1.e9, device))
    torch.cuda.synchronize()
    wall = (monotonic_ns() - start) / 1.e9
    limits_check(torch, limits)
    require(len(outcomes) == sum(len(unit.selected) for unit in units), "incomplete logical-work response")
    return observations, (wall, samples)


def checked_sweep(dec, units, mode, pad, labels, started, limits, events, reference, scope):
    obs, durations = sweep(dec, units, mode, pad, labels, started, limits, events)
    require(obs.keys() == scope, "serving read crossed its predeclared focal scope")
    return exact_counts(reference, obs), durations


def main(a):
    import torch

    started = monotonic()
    cfg, lock209, models, lock236, source, lock, shapes, expected_census, peer_n = design_e248()
    limits = lock["limits"]
    release_args(a, lock209, source)
    assignment = cfg["checkpoints"][lock236["checkpoint_indices"][a.slot]]
    tag = key(assignment)
    a.output.mkdir(mode=0o700)
    terminal = a.output / "terminal.json"
    provenance = {
        "study": lock["study"], "tag": tag, "source_sha256": lock236["base_role_source_sha256"],
        "historical_e209_score_sha256": lock236["historical_e209_score_sha256"],
        "e248_lock_sha256": digest(HERE / "SCORE_LOCK_E248.json"),
    }
    phase = "generated"

    def finish(status, data, code):
        pin = write(a.output / "aggregate.json", {**provenance, **data}, sync=True)
        write(terminal, {**provenance, "status": status, "aggregate_sha256": pin,
                         "elapsed_seconds": monotonic() - started}, sync=True)
        print("E248 aggregate-only", tag, status, pin, flush=True)
        return code

    try:
        rt = runtime(torch, a.model_root, cfg, cfg)
        dec, pad, metadata, model_load = model_setup(a.model_root, assignment, cfg, models)
        labels = source["label_ids"]
        events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        generated = generated_admission(dec, cfg, lock, shapes, expected_census, pad, labels, started, events)
        admit_pin = write(a.output / "generated-admission.json", {
            **provenance, **generated, "model_load_seconds": model_load,
        }, sync=True)
        if not generated["go"]:
            write(terminal, {**provenance, "status": "generated-resource-stop", "admission_sha256": admit_pin}, sync=True)
            return 2
        phase = "historical-reference"
        grouping = authenticate_wire(a.wire, source, cfg, lock209)
        original, _ = original_work(grouping, lock236["rows"], lock236["original_batch"])
        peer = regroup(original)
        changed = audit_regroup(original, peer, shapes)
        require(len(changed) == peer_n, "peer change coverage differs from the public shape bound")
        historical, score_pin = original_scores(a.historical, lock236, cfg, source, tag, models[tag])
        baseline = capture(dec, original, pad, labels, started, limits, events)
        require(baseline.keys() == historical.keys(), "historical baseline did not replay every view")
        evidence = {
            "runtime": rt, "adapter_sha256": metadata["adapter_sha256"],
            "generated_admission_sha256": admit_pin, "historical_checkpoint_score_sha256": score_pin,
            "source_labels_or_direction_assignments_opened": False, "per_case_values_written": False,
            "historical_layout_batches_by_shape": shell_counts(shapes),
            "reference": exact_counts(historical, baseline), "timing": None,
            "semantic_quality_graded": False, "singleton_latency_measured": False,
        }
        all_views = lock236["presentations"]
        if evidence["reference"]["bitwise_exact"] != all_views:
            return finish("historical-reference-mismatch", evidence, 3)
        phase = "peer-regroup"
        regrouped = capture(dec, peer, pad, labels, started, limits, events)
        require(regrouped.keys() == baseline.keys(), "regroup did not replay every view")
        by_shape = defaultdict(dict)
        for task in original:
            shape_key = f"{task.width}/{len(task.rows)}"
            for row in task.rows:
                coordinate = address(row)
                by_shape[shape_key][coordinate] = regrouped[coordinate]
        evidence["peer_regroup"] = {
            "all_views": exact_counts(baseline, regrouped),
            "changed_peers": exact_counts(baseline, {k: regrouped[k] for k in changed}),
            "preserved_peers": exact_counts(baseline, {k: regrouped[k] for k in baseline.keys() - changed}),
            "all_views_by_shape": {k: exact_counts(baseline, records) for k, records in by_shape.items()},
            "width_cardinality_physical_row_tokens_positions_preserved": True,
        }
        if evidence["peer_regroup"]["all_views"]["bitwise_exact"] != all_views:
            return finish("peer-regroup-mismatch", evidence, 4)

        phase = "serving-fidelity"
        units = serving_units(original, lock236["rows"], lock["one_view_salt"])
        audit_serving(original, units, lock236["rows"], lock["one_view_salt"])
        census = serving_census(units)
        require(census == expected_census, "serving plan differed from independently derived census")
        scopes = {"one_view": {k for unit in units for k in unit.selected}, "mirrored": baseline.keys()}
        evidence["schedules_by_shape"] = census
        evidence["schedule_exact"] = gates = {}
        for mode in MODES:
            gates[mode], _ = checked_sweep(dec, units, mode, pad, labels, started, limits, events,
                                           historical, scopes[mode])
        if any(metric["bitwise_exact"] != metric["compared"] for metric in gates.values()):
            return finish("serving-schedule-mismatch", evidence, 5)

        phase = "saturated-timing"
        sweeps = {mode: [] for mode in MODES}
        for pair in range(lock["timing_pairs"]):
            # Each pair uses the same shape and logical request order, and the
            # starting schedule alternates across both pairs and checkpoints.
            order = MODES if (pair + a.slot) % 2 == 0 else reversed(MODES)
            for mode in order:
                check, durations = checked_sweep(dec, units, mode, pad, labels, started, limits, events,
                                                  historical, scopes[mode])
                if check["bitwise_exact"] != check["compared"]:
                    evidence["timed_repeat_mismatch"] = {"mode": mode, "pair": pair, "counts": check}
                    return finish("timed-repeat-mismatch", evidence, 6)
                sweeps[mode].append(durations)
        evidence["timing"] = summarize_clocks(sweeps, lock236["rows"])
        evidence["timing"].update({
            "paired_sweeps": lock["timing_pairs"], "matched_logical_units_per_sweep": len(units),
            "logical_requests_per_sweep": lock236["rows"], "all_timed_focal_views_exact_on_every_repeat": True,
            "practical_saturated_throughput_passed":
                evidence["timing"]["paired_median_sustained_throughput_lift"] >= lock["sustained_throughput_lift_gate"],
        })
        evidence["peak_gpu"] = peaks(torch)
        dec.stack.close()
        del dec
        clear(torch)
        guard(started, limits)
        return finish("sealed-complete", evidence, 0)
    except (TypeError, KeyError, ValueError, OSError, RuntimeError):
        if not terminal.exists():
            write(terminal, {**provenance, "status": phase + "-stop"}, sync=True)
        # Failures only record the phase. Do not print private values from loader exceptions.
        print("E248 stopped", tag, phase, flush=True)
        return 1


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("wire", "historical", "model-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--slot", type=int, required=True, choices=(0, 1, 2))
    add_release(parser)
    args = parser.parse_args()
    args.role = "held"
    raise SystemExit(main(args))
