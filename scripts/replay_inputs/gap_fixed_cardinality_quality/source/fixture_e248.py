"""Generated-only CPU fixtures for E248 layout, focal assembly and receipt gates."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os

import torch

from common import HERE, digest, key, require, write
from control_e248 import design_e248, shell_counts
from geometry import mask
from layout_e236 import Work, address, original_work
from layout_e248 import (MODES, audit_regroup, audit_serving, exact_counts, regroup, serving_census,
                         serving_units, summarize_clocks, unit_output)
from reader import prepare_batch, scalar_geometry
from serve_e236 import full_only_builder
from serve_e248 import focal_readout
from verify_e248 import replay_timing, verify_record

SEED = 248117
SAMPLE = {"model_load_seconds": 3.0, "projected_seconds": 250.0,
          "peak_gpu": {"allocated_bytes": 122, "reserved_bytes": 234}}


def negative(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("negative fixture unexpectedly passed")


def generated(buckets):
    grouping = {}
    i = 0
    for w, n in sorted((int(k), v) for k, v in buckets.items()):
        rows = []
        for j in range(n):
            length = w - j % 5
            tokens = [SEED + (i * 13 + j * 5 + k * 3) % 500 for k in range(length)]
            keep = sorted({length - 1, length - 3, length - 8})
            rows.append({"id": i // 2, "view": i % 2, "context": tokens, "keep": keep})
            i += 1
        grouping[w] = rows
    return grouping


def generated_focal_io(unit, fake_columns):
    class CpuClock:
        @staticmethod
        def synchronize():
            pass

        def record(self):
            pass

        def elapsed_time(self, _later):
            return 1.

    class TorchCPU:
        cuda = CpuClock()

    class DecoderCPU:
        torch = TorchCPU()

    assembled = {}
    for mode in MODES:
        columns = {}
        for launch in getattr(unit, mode):
            def build_cpu(_torch, rows, width, pad, _device, labels):
                return full_only_builder(torch, rows, width, pad, "cpu", labels)

            def generated_read(_dec, batch, _labels, _mode):
                require(batch.ids.shape == (len(launch.work.rows), launch.work.width),
                        "generated timed path changed physical shape")
                return torch.tensor([fake_columns[address(r)] for r in launch.work.rows], dtype=torch.float32)

            with patch("serve_e248.full_only_builder", build_cpu), patch("serve_e248.label_columns", generated_read):
                current, _ = focal_readout(DecoderCPU(), launch, 0, (8, 9), (CpuClock(), CpuClock()))
            columns.update(current)
        assembled[mode] = unit_output(unit, mode, columns)
        require(len(columns) == len(unit.selected) * (2 if mode == "mirrored" else 1),
                "generated partial batch promoted non-focal peer to output")
    require(all(len(value) == len(unit.selected) for value in assembled.values()), "generated focal assembly missing")


def verify_fixture_receipts(cfg, models, lock236, lock, shapes, census, peer_n, timing):
    view_n, logical_n = lock236["presentations"], lock236["rows"]
    tag = key(cfg["checkpoints"][0])
    pins = {"study": lock["study"], "tag": tag, "source_sha256": lock236["base_role_source_sha256"],
            "historical_e209_score_sha256": lock236["historical_e209_score_sha256"],
            "e248_lock_sha256": digest(HERE / "SCORE_LOCK_E248.json")}
    shape_counts = shell_counts(shapes)
    calls = {shape: 2 * batches + (lock["timing_pairs"] + 1) *
             sum(census[shape][m]["physical_batches"] for m in MODES)
             for shape, batches in shape_counts.items()}
    a = {**pins, **SAMPLE, "go": True, "wire_opened": False,
         "generated_canary": {"scalar_truth_table_exact": True, "full_stock_choice_tie_exact": True,
                              "masked_id_bitwise_invariant": True, "unmasked_positive": True,
                              "future_causal_bitwise_invariant": True, "max_stock_label_logit_difference": 0.},
         "max_generated_wall_seconds_by_shape": {shape: .1 for shape in calls},
         "prospective_call_bound_by_shape": calls}

    def exact(n, drop=0):
        return {"compared": n, "bitwise_exact": n - drop, "independent_float32_bit_check": True}

    def peer(drop=0):
        return {"all_views": exact(view_n, drop), "changed_peers": exact(peer_n, drop),
                "preserved_peers": exact(view_n - peer_n),
                "all_views_by_shape": {f"{w}/{b}": exact(b * n, drop if (w, b) == (128, 8) else 0)
                                       for (w, b), n in shapes.items()},
                "width_cardinality_physical_row_tokens_positions_preserved": True}

    with TemporaryDirectory(prefix="generated-e248-") as directory:
        parent = Path(directory)

        def record(status, index, untrusted=False):
            folder = parent / str(index)
            folder.mkdir()
            terminal = folder / "terminal.json"
            body = {**pins, "status": status}
            if status == "generated-resource-stop":
                body["admission_sha256"] = write(folder / "generated-admission.json",
                                                 {**a, "projected_seconds": 500., "go": False})
            elif status != "historical-reference-stop":
                admit = write(folder / "generated-admission.json", a)
                data = {**pins, "runtime": cfg["runtime"], "adapter_sha256": models[tag]["adapter_sha256"],
                        "generated_admission_sha256": admit, "historical_checkpoint_score_sha256": "3"*64,
                        "source_labels_or_direction_assignments_opened": False, "per_case_values_written": False,
                        "historical_layout_batches_by_shape": shape_counts, "reference": exact(view_n),
                        "timing": None, "semantic_quality_graded": False, "singleton_latency_measured": False}
                if status == "historical-reference-mismatch":
                    data["reference"] = exact(view_n, 1)
                else:
                    data["peer_regroup"] = peer(int(status == "peer-regroup-mismatch"))
                    if status != "peer-regroup-mismatch":
                        data.update(schedules_by_shape=census,
                                    schedule_exact={"one_view": exact(logical_n, int(status == "serving-schedule-mismatch")),
                                                    "mirrored": exact(view_n)})
                        if status == "timed-repeat-mismatch":
                            data["timed_repeat_mismatch"] = {"mode": "mirrored", "pair": 2, "counts": exact(view_n, 1)}
                        if status == "sealed-complete":
                            data.update(timing=timing, peak_gpu=SAMPLE["peak_gpu"])
                if untrusted:
                    data["unexpected"] = [1]
                body.update(aggregate_sha256=write(folder / "aggregate.json", data), elapsed_seconds=140.)
            pin = write(terminal, body)
            return verify_record(terminal, pin, cfg, models, lock236, lock, shapes, census, peer_n)

        statuses = ("generated-resource-stop", "historical-reference-stop", "historical-reference-mismatch",
                    "peer-regroup-mismatch", "serving-schedule-mismatch", "timed-repeat-mismatch", "sealed-complete")
        for i, status in enumerate(statuses):
            seen, receipt = record(status, i)
            require(seen == tag and receipt["status"] == status, "independent sealed receipt rejected a valid disposition")
        negative(lambda: record("sealed-complete", len(statuses), True))
    return len(statuses)


def fixture(output):
    cfg, _, models, lock236, source, lock, shapes, census, peer_n = design_e248()
    logical = lock236["rows"]
    widths = source["width_buckets"]
    original, _ = original_work(generated(widths), logical, lock236["original_batch"])
    peer = regroup(original)
    require(len(audit_regroup(original, peer, shapes)) == peer_n == 752, "fixture peer coverage differs")
    negative(lambda: audit_regroup(original, original, shapes))
    changed = list(peer)
    changed[0] = Work(changed[0].width + 1, changed[0].rows)
    negative(lambda: audit_regroup(original, changed, shapes))
    changed[0] = Work(peer[0].width, peer[0].rows[::-1])
    negative(lambda: audit_regroup(original, changed, shapes))
    changed[0] = Work(peer[0].width, ({**peer[0].rows[0], "context": [0, *peer[0].rows[0]["context"][1:]]},
                                     *peer[0].rows[1:]))
    negative(lambda: audit_regroup(original, changed, shapes))

    units = serving_units(original, logical, lock["one_view_salt"])
    audit_serving(original, units, logical, lock["one_view_salt"])
    require(serving_census(units) == census and len(units) == 51, "fixture schedule counts changed")
    dropped_focal = replace(units[0].one_view[0], focal=units[0].one_view[0].focal[1:])
    negative(lambda: audit_serving(original, (replace(units[0], one_view=(dropped_focal,)), *units[1:]),
                                   logical, lock["one_view_salt"]))

    example_shapes = {(x.width, len(x.rows)): x for x in peer}
    for sample in example_shapes.values():
        rows, width = sample.rows, sample.width
        inherited = prepare_batch(torch, rows, width, 0, "cpu", [8, 9])
        minimal = full_only_builder(torch, rows, width, 0, "cpu", [8, 9])
        require(scalar_geometry(torch, inherited, rows, width), "fixture scalar geometry failed")
        for name in ("ids", "valid", "positions", "target_rows", "target_positions"):
            require(torch.equal(getattr(inherited, name), getattr(minimal, name)), "fixture full geometry differs")
        require(torch.equal(mask(torch, inherited.valid), mask(torch, minimal.valid)),
                "fixture causal mask differs")
    fake = {(i, j): (float((i + j) % 11 - 2), float(i % 5) + j * .5) for i in range(logical) for j in (0, 1)}
    for unit in (units[0], next(x for x in units if x.shape == (256, 2)),
                 next(x for x in units if x.shape == (384, 8))):
        generated_focal_io(unit, fake)
    require(exact_counts({(0, 0): (0., 1.)}, {(0, 0): (-0., 1.)})["bitwise_exact"] == 0,
            "signed zero escaped independent exact comparator")

    clocks = {m: [(base + i * .1, [(base / 60, base / 70)] * len(units))
                  for i in range(lock["timing_pairs"])]
              for m, base in (("one_view", 2.), ("mirrored", 3.5))}
    result = summarize_clocks(clocks, logical)
    result.update(paired_sweeps=lock["timing_pairs"], matched_logical_units_per_sweep=len(units),
                  logical_requests_per_sweep=logical, all_timed_focal_views_exact_on_every_repeat=True,
                  practical_saturated_throughput_passed=True)
    require(replay_timing(result, lock, census, logical) is True, "positive throughput fixture failed")
    negative(lambda: replay_timing({**result, "practical_saturated_throughput_passed": False}, lock, census, logical))
    failure = summarize_clocks({**clocks, "mirrored": clocks["one_view"]}, logical)
    failure.update({k: v for k, v in result.items() if k not in failure})
    failure["practical_saturated_throughput_passed"] = False
    require(replay_timing(failure, lock, census, logical) is False, "throughput failure promoted")
    dispositions = verify_fixture_receipts(cfg, models, lock236, lock, shapes, census, peer_n, result)
    write(output, {"generated_only": True, "frozen_shape_census": shell_counts(shapes),
                   "peer_changed": peer_n, "numerical_replay_views": len(fake),
                   "serving_units": len(units), "serving_census": census,
                   "both_tail_shapes_and_full_shapes_verified": True, "independent_signed_zero_control": True,
                   "focal_selector_and_output_assembly_verified": True, "timing_gate_pass_and_failure_checked": True,
                   "verified_terminal_dispositions": dispositions})


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    fixture(parser.parse_args().output)
