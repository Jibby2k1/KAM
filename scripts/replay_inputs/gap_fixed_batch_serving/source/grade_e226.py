"""Authenticate timed scores and publish only matched GAP serving aggregates."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from analyze_e209 import authenticate, source_gold
from common import checked, digest, read, require, write
from grade import SEEDS, UNT
from prepare_assignment import ROLE_SOURCE_PIN
from release_e209 import design, gate
from serve_e226 import LIMITS, MODES, REPEATS, REQUEST_COUNTS, read_assignments
from serving_geometry import decisions

STUDY = "kam-e226-gap-serving-latency-v1"
DRAWS = 4096
BOOTSTRAP_SEED = 226071


def array_shapes(source, blocks, count):
    observed = []
    for block in blocks:
        items, width = block["items"], block["width"]
        require(type(items) is int and 0 < items <= count and str(width) in source["width_buckets"]
                and set(block["paths"]) == set(MODES), "invalid timed work-unit shape")
        observed.append((width, items))
    require(observed == sorted(observed, key=lambda block: block[0])
            and sum(items for _, items in observed) == source["rows"], "work-unit ordering or total changed")
    return observed


def call_rows(path, duration, orders, mode, items, offset):
    timing = path["timing"]
    traces = path["predictions"]
    require(len(timing) == REPEATS and len(traces) == items, "missing timed rep or prediction")
    timed = np.asarray([[p["host_s"], p["prefill_s"]] for p in timing], dtype=float)
    require(np.isfinite(timed).all() and (timed > 0).all() and (timed < duration).all(),
            "invalid host or CUDA prefill timings")
    count = 1 if mode == "single" else 2
    require(all(type(r[0]) is int and 0 <= r[0] < len(orders) and len(r[2]) == count
                and all(len(z) == 2 for z in r[2]) for r in traces), "invalid native score shape")
    ids = [r[0] for r in traces]
    raw = np.asarray([r[2] for r in traces], dtype=float)
    require(np.isfinite(raw).all(), "nonfinite serving label logit")
    expected = decisions([(i, None) for i in ids], orders, mode, raw.reshape(-1, 2).tolist(), offset)
    scores = np.asarray([r[1] for r in traces], dtype=float)
    require(scores.tolist() == [r[1] for r in expected], "serving score does not replay from observed label logits")
    return ids, scores, raw, timed


def authenticate_serving(tag, entry, source, orders, assignment, offset_pin, offset, model, cfg):
    terminal_path = Path(entry["path"])
    terminal = checked(terminal_path, entry["sha256"])
    duration = terminal["elapsed_seconds"]
    require(terminal["study"] == STUDY and terminal["tag"] == tag and terminal["status"] == "sealed-complete"
            and terminal["source_labels_seen"] is False and 0 < duration <= LIMITS["application_s"],
            "serving run terminal not complete or outside contract")
    parent = terminal_path.parent
    result = checked(parent / "private-frozen-batched-scores.json", terminal["private_receipt_sha256"])
    admission = checked(parent / "generated-admission.json", result["admission_sha256"])
    require(result["study"] == STUDY and result["tag"] == tag and result["role"] == "held"
            and result["source_receipt_sha256"] == ROLE_SOURCE_PIN and result["offset_sha256"] == offset_pin
            and result["assignment_sha256"] == assignment and result["runtime"] == cfg["runtime"]
            and result["adapter_sha256"] == model["adapter_sha256"] and result["repeats"] == REPEATS
            and set(result["batches"]) == set(map(str, REQUEST_COUNTS)), "serving run provenance mismatch")
    require(admission["study"] == STUDY and admission["tag"] == tag and admission["go"] is True
            and admission["wire_opened"] is False and admission["strict_repeat_parity"] is True
            and 0 < admission["projection_seconds"] <= LIMITS["max_projected_s"]
            and max(admission["memory"].values()) <= LIMITS["peak_bytes"], "serving admission mismatch")
    data = {}
    for count in map(str, REQUEST_COUNTS):
        blocks = result["batches"][count]["work_units"]
        shapes = array_shapes(source, blocks, int(count))
        rows_by_mode = {mode: [] for mode in MODES}
        for block in blocks:
            calls = {mode: call_rows(block["paths"][mode], duration, orders, mode, block["items"], offset)
                     for mode in MODES}
            require(calls["single"][0] == calls["mirrored"][0], "timed policies used different logical requests")
            for mode, calls_row in calls.items():
                rows_by_mode[mode].append(calls_row)
        directions = []
        for mode, mode_rows in rows_by_mode.items():
            ids = np.concatenate([item[0] for item in mode_rows])
            ordering = np.argsort(ids)
            require(ids[ordering].tolist() == list(range(source["rows"])), "source decisions dropped or duplicated")
            rows_by_mode[mode] = {
                "scores": np.concatenate([item[1] for item in mode_rows])[ordering],
                "raw": np.concatenate([item[2] for item in mode_rows])[ordering],
                "times": np.stack([item[3] for item in mode_rows]),
            }
            directions.append(ids.tolist())
        require(directions[0] == directions[1], "timed path comparisons do not pair")
        data[count] = (shapes, directions[0], rows_by_mode, result["batches"][count]["separate_generated_incremental_bytes"])
    return data


def percentile(x, p):
    return [float(z) for z in np.quantile(x, p)]


def timing_summary(route, items, random_indices):
    single = np.stack([r["single"]["times"] for r in route])
    mirror = np.stack([r["mirrored"]["times"] for r in route])
    marks = {}
    for index, metric in enumerate(("host", "prefill")):
        sx, mx = single[..., index], mirror[..., index]
        log_changes = np.log(sx / mx).mean(axis=(0, 2))
        samples = np.median(log_changes[random_indices], axis=1)
        point = 1 - np.exp(float(np.median(log_changes)))
        lower, upper = percentile(1 - np.exp(samples), (.025, .975))
        p50, p95 = (.5, .95)
        marks[metric] = {
            "single_ms_p50_p95": percentile(sx * 1000, (p50, p95)),
            "mirrored_ms_p50_p95": percentile(mx * 1000, (p50, p95)),
            "paired_median_saving": float(point), "paired_saving_conditional_95": [lower, upper],
            "single_pooled_examples_per_second": float(items * sx.shape[0] * sx.shape[2] / sx.sum()),
            "mirrored_pooled_examples_per_second": float(items * mx.shape[0] * mx.shape[2] / mx.sum()),
        }
    return marks


def agreement(new, old, raw, old_raw):
    smooth = max(float(np.max(np.abs(np.logaddexp(0, direction * new)
                                     - np.logaddexp(0, direction * old))))
                 for direction in (-1, 1))
    return {"cases": len(new), "prediction_mismatches": int(np.sum(np.sign(new) != np.sign(old))),
            "exact_raw": int(np.all(raw == old_raw, axis=(1, 2)).sum()),
            "max_classwise_nll_shift": smooth,
            "ties": int(np.sum(new == 0))}


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ("terminals", "assignments", "run", "source", "blind-source", "gold",
                  "offset-file", "dev-decision", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    for field in ("assignments-pin", "terminal-index-pin", "seal", "terminal-pin", "offset-pin", "dev-pin"):
        parser.add_argument("--" + field, required=True)
    a = parser.parse_args()
    a.role, a.source_pin = "held", ROLE_SOURCE_PIN
    plan, lock, models = design()
    source, historical = authenticate(a, plan, lock, models)
    offsets, _ = gate(a.offset_file, a.offset_pin, a.dev_decision, a.dev_pin, lock)
    offsets = offsets["offsets"]
    directions = read_assignments(a.assignments, a.assignments_pin, source)
    running = checked(a.terminals, a.terminal_index_pin)
    require(set(running) == set(models) and len({x["sha256"] for x in running.values()}) == len(models),
            "all seven distinct checkpoint terminal seals required")
    observed = {tag: authenticate_serving(tag, running[tag], source, directions, a.assignments_pin,
                                          a.offset_pin, offsets[tag], models[tag], plan) for tag in models}
    published_seal = checked(a.run / "score-seal.json", a.seal)
    official_raw = {
        tag: np.asarray([row["label_logits"] for row in checked(
            a.run / f"private-{tag}.json", published_seal["scores"][tag])["by_view"]
                        ]).reshape(source["rows"], 2, 2)
        for tag in models
    }
    direction = np.asarray(directions)
    row_ids = np.arange(len(direction))
    references = {
        tag: {"single": ((z[row_ids, direction] - offsets[tag]) * (1 - 2 * direction),
                         official_raw[tag][row_ids, direction][:, None, :]),
              "mirrored": ((z[:, 0] - z[:, 1]) / 2, official_raw[tag])}
        for tag, z in historical.items()
    }
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    per_workload = {}
    for count in map(str, REQUEST_COUNTS):
        first = observed[UNT][count]
        shape, ids = first[:2]
        require(all(receipts[count][:2] == (shape, ids) for receipts in observed.values()),
                "checkpoint computations used different paired serving work-unit rosters")
        clusters = rng.integers(0, len(shape), (DRAWS, len(shape)))
        route = {tag: observed[tag][count][2] for tag in models}
        by_tag = {tag: {mode: agreement(values[mode]["scores"], references[tag][mode][0],
                                         values[mode]["raw"], references[tag][mode][1])
                        for mode in MODES}
                  for tag, values in route.items()}
        gate_pass = all(
            sum(arm[mode]["prediction_mismatches"] for arm in by_tag.values()) <= 0.01 * len(models) * len(ids)
            and max(arm[mode]["max_classwise_nll_shift"] for arm in by_tag.values()) <= 0.05
            for mode in MODES
        )
        stats = timing_summary(list(route.values()), len(ids), clusters)
        host = stats["host"]
        per_workload[count] = {
            "shapes": len(shape), "items": len(ids), "timing": stats, "checkpoint_fidelity": by_tag,
            "fidelity_passed": gate_pass,
            "latency_passed": host["paired_saving_conditional_95"][0] > 0.20
                              and host["single_ms_p50_p95"][1] <= host["mirrored_ms_p50_p95"][1],
            "incremental_bytes_by_checkpoint": {tag: observed[tag][count][3] for tag in models},
        }
    # Source truth is consulted only after all old and newly timed seals and reports authenticate.
    truth, forward, _ = source_gold(a, source, lock)
    require((np.asarray(directions) == 0).tolist() == forward.tolist(), "serving directions differ from original scoring role")
    item_boot = rng.integers(0, len(truth), (DRAWS, len(truth)))
    for count in map(str, REQUEST_COUNTS):
        arms = {"untouched": [UNT], "kam": [f"{s}-lower_lr_kl05-kam" for s in SEEDS],
                "dot": [f"{s}-lower_lr_kl05-dot" for s in SEEDS]}
        report = {}
        for arm, tags in arms.items():
            decisions_by_arm = {
                mode: np.stack([observed[tag][count][2][mode]["scores"] * truth > 0 for tag in tags])
                for mode in MODES
            }
            avg = decisions_by_arm["single"].astype(float) - decisions_by_arm["mirrored"]
            span = percentile(avg.mean(axis=0)[item_boot].mean(axis=1), (.05, .95))
            report[arm] = {
                "n": int(avg.size), "single_exact": int(decisions_by_arm["single"].sum()),
                "mirrored_exact": int(decisions_by_arm["mirrored"].sum()),
                "accuracy_delta": float(avg.mean()), "conditional_90": span,
                "practical_gate": span[0] > -.05 and span[1] < .05,
            }
        per_workload[count]["quality"] = report
    overall = per_workload["8"]
    write(a.output, {"study": STUDY, "aggregate_only": True, "role": "held",
                     "source_opened_only_after_all_run_seals": True, "bootstrap_draws": DRAWS,
                     "bootstrap_seed": BOOTSTRAP_SEED, "original_serving_score_seal_sha256": a.seal,
                     "terminal_index_sha256": digest(a.terminals), "workloads": per_workload,
                     "batch8_quality_adjusted_speed_passed": overall["fidelity_passed"] and overall["latency_passed"]
                     and all(item["practical_gate"] for item in overall["quality"].values())}, sync=True)


if __name__ == "__main__":
    main()
