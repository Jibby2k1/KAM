"""Check E226’s effect sizes and registered gates from sealed aggregates."""

from csv import DictReader
from fractions import Fraction
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PINS = {
    "aggregate.json": "88f709b1b0741360aed06d1ddf640c8753923c2db3aff09f2d4a31dad4e73f55",
    "geometry-audit.json": "bf447e74c1ff517016bd96b8e76daaa264030d9d9f97e647eee5e540fbc4b34d",
    "e209-held-decision.json": "555aab4ec2d38e3932d4d60b50c3aa7a6a39b6b3da07291a63654626290e77c6",
}
ARM_ROWS = {"dot": 1152, "kam": 1152, "untouched": 384}
SHAPES = {"1": 384, "8": 49}
SEEDS = (731201, 731211, 731221)
ARMS = {"untouched": ["0-untouched-pretrained"],
        **{a: [f"{s}-lower_lr_kl05-{a}" for s in SEEDS] for a in ("kam", "dot")}}
TAGS = set(tag for arm in ARMS.values() for tag in arm)
MODES = ("single", "mirrored")
BUDGET_NLL = 0.05
BUDGET_MISMATCH = Fraction(1, 100)
ACCURACY_EQUIVALENCE = 0.05
MIN_SAVING = 0.20


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def receipt(name):
    path = ROOT / "receipts" / name
    need(digest(path) == PINS[name], f"changed safe receipt {name}")
    return json.loads(path.read_bytes())


def preview(data):
    x = data["single_pooled_examples_per_second"]
    y = data["mirrored_pooled_examples_per_second"]
    single, mirrored = data["single_ms_p50_p95"], data["mirrored_ms_p50_p95"]
    ci = data["paired_saving_conditional_95"]
    saving = data["paired_median_saving"]
    need(all(isfinite(v) and v > 0 for v in (x, y, *single, *mirrored))
         and single[0] <= single[1] and mirrored[0] <= mirrored[1]
         and all(isfinite(v) for v in (saving, *ci)) and ci[0] <= saving <= ci[1] < 1, "timing statistics malformed")
    return {"throughput_ratio": x / y, "single_work_unit_ms": single, "mirrored_work_unit_ms": mirrored,
            "paired_median_saving": saving, "conditional_95": ci, "p95_non_regression": single[1] <= mirrored[1],
            "single_logical_per_second": x, "mirrored_logical_per_second": y}


def fidelity(block):
    model = block["checkpoint_fidelity"]
    need(set(model) == TAGS, "checkpoint fidelity roster differs")
    output = {}
    n = 384 * len(TAGS)
    allowed = int(n * BUDGET_MISMATCH)
    for mode in MODES:
        examples = [x[mode] for x in model.values()]
        bad = sum(r["prediction_mismatches"] for r in examples)
        equal_raw = sum(r["exact_raw"] for r in examples)
        max_nll = max(r["max_classwise_nll_shift"] for r in examples)
        need(all(r["cases"] == 384 and all(type(r[k]) is int and 0 <= r[k] <= r["cases"]
                                          for k in ("prediction_mismatches", "exact_raw", "ties"))
                 and isfinite(r["max_classwise_nll_shift"]) and r["max_classwise_nll_shift"] >= 0 for r in examples),
             "invalid nested fidelity values")
        output[mode] = {"case_checkpoint_cells": n, "prediction_mismatches": bad,
                        "exact_numeric_raw_cells": equal_raw, "maximum_classwise_nll_shift": max_nll,
                        "mismatch_gate_passed": bad <= allowed, "nll_gate_passed": max_nll <= BUDGET_NLL}
    return output


def quality(workload, history):
    answers = {}
    for arm, count in ARM_ROWS.items():
        r = workload["quality"][arm]
        n = r["n"]
        x, y = r["single_exact"], r["mirrored_exact"]
        expected = Fraction(x-y, n)
        lo, hi = r["conditional_90"]
        equivalence = -ACCURACY_EQUIVALENCE < lo <= hi < ACCURACY_EQUIVALENCE
        need(n == count and type(x) is int and type(y) is int and 0 <= min(x,y) <= max(x,y) <= n
             and isclose(r["accuracy_delta"], float(expected), rel_tol=0, abs_tol=1e-15)
             and -1 <= lo <= hi <= 1 and r["practical_gate"] is equivalence, "held accuracy control differs")
        equivalent_prior = history["arm_summary"][arm]["events"]
        answers[arm] = {"n": n, "single_correct": x, "mirrored_correct": y, "conditional_90": [lo,hi],
                        "accuracy_delta": float(expected), "equivalence_gate_passed": equivalence,
                        "e209_single_correct": equivalent_prior["corrected_assigned_one_pass"]["count"],
                        "e209_mirrored_correct": equivalent_prior["raw_pooled"]["count"]}
    return answers


def audit_geometry(aggregate):
    roles = receipt("geometry-audit.json")
    remote, name = (ROOT / "receipts" / "geometry-audit-remote.sha256").read_text().split()
    need(name == "geometry-audit.json" and remote == PINS[name], "remote geometry audit digest differs")
    need(roles["index_sha256"] == aggregate["terminal_index_sha256"] and roles["source_role_opened"] is False
         and roles["bit_parity_check_scope"] == "finite BF16 label logits"
         and set(roles["by_checkpoint"]) == TAGS, "supplemental timing audit is for a different run or scope")
    out = {}
    for size, expected_units in SHAPES.items():
        shapes = [c[size] for c in roles["by_checkpoint"].values()]
        calls = expected_units * 2 * 3 * len(TAGS)
        need(sum(x["frozen_nesting_comparisons"] for x in shapes) == calls and
             all(x["frozen_nesting_comparisons"] == expected_units * 6 for x in shapes)
             and all(x["exact_full_chunks_except_one_tail_per_width"] is True for x in shapes),
             "timing shape replay did not cover every call")
        host_excess = sum(x["prefill_above_host"] for x in shapes)
        excess = max(x["max_excess_s"] for x in shapes)
        zeros = sum(x["initial_label_logit_zeros"] for x in shapes)
        negative = sum(x["initial_label_logit_negative_zeros"] for x in shapes)
        need(all(x["finite_numeric_equality_implies_raw_repeat_parity"] == (x["initial_label_logit_zeros"] == 0)
                 for x in shapes) and host_excess >= 0 and excess >= 0 and 0 <= negative <= zeros,
             "signed-zero certificate or synchronized timing field differs")
        out[size] = {"timing_comparisons": calls, "exact_aligned_tail_arrangement": True,
                     "prefill_exceeds_host_count": host_excess, "largest_timing_excess_s": excess,
                     "reference_logit_zeros": zeros, "reference_logit_negative_zeros": negative,
                     "exact_finite_label_logit_bitwise_repeat_established": zeros == 0}
    return out


def scheduler():
    files = ("scheduler-before-audit-completion.txt", "geometry-audit-accounting.txt")
    table = {}
    for name in files:
        with (ROOT / "receipts" / name).open(encoding="utf-8") as f:
            for row in DictReader(f, delimiter="|"):
                table[row["JobID"]] = row
    gpu = [f"53753726_{i}" for i in range(7)]
    cpu = ["53754335", "53757553"]
    need(set(table) == set(gpu + cpu), "misbound Slurm jobs")
    need(all(row["State"] == "COMPLETED" and row["ExitCode"] == "0:0" for row in table.values()),
         "noncomplete Slurm item")
    need(all(table[j]["Partition"] == "hpg-rtx6000" and "gres/gpu=1" in table[j]["AllocTRES"] for j in gpu)
         and all(table[j]["Partition"] == "hpg-milan" and "gres/gpu" not in table[j]["AllocTRES"] for j in cpu),
         "scheduler CPU/GPU role mismatch")
    ordered = sorted(table[j]["Elapsed"] for j in gpu)
    return {"serving_array_completed": len(gpu), "gpu_elapsed_range": [ordered[0], ordered[-1]],
            "cpu_jobs_completed": cpu, "cpu_elapsed": [table[j]["Elapsed"] for j in cpu]}


def main():
    a, h = receipt("aggregate.json"), receipt("e209-held-decision.json")
    need(a["study"] == "kam-e226-gap-serving-latency-v1" and a["aggregate_only"] is True and a["role"] == "held"
         and a["source_opened_only_after_all_run_seals"] is True and a["bootstrap_draws"] == 4096
         and a["bootstrap_seed"] == 226071 and set(a["workloads"]) == set(SHAPES)
         and a["original_serving_score_seal_sha256"] == h["score_seal_sha256"], "source and prior score scope differs")
    materialized = {}
    for count, w in a["workloads"].items():
        need(w["items"] == 384 and w["shapes"] == SHAPES[count] and set(w["quality"]) == set(ARM_ROWS),
             "registered inference roster differs")
        fi, q = fidelity(w), quality(w, h)
        timing = {name: preview(r) for name, r in w["timing"].items()}
        gate = all(r["mismatch_gate_passed"] and r["nll_gate_passed"] for r in fi.values())
        speed = timing["host"]["conditional_95"][0] > MIN_SAVING and timing["host"]["p95_non_regression"]
        need(w["fidelity_passed"] is gate and w["latency_passed"] is speed, "published registered gate mismatch")
        use = w["incremental_bytes_by_checkpoint"]
        need(set(use) == TAGS and all(set(x) == set(MODES) and all(type(b) is int and b >= 0 for b in x.values())
                                     for x in use.values()), "incremental allocated device memory differs")
        memory = {m: [min(x[m] for x in use.values()), max(x[m] for x in use.values())] for m in MODES}
        materialized[count] = {"timing": timing, "fidelity": fi, "accuracy": q,
                               "memory_range_bytes": memory,
                               "quality_equivalence_passed": all(x["equivalence_gate_passed"] for x in q.values()),
                               "latency_passed": speed, "numerical_fidelity_passed": gate}
    eight = materialized["8"]
    overall = all(eight[k] for k in ("latency_passed", "numerical_fidelity_passed", "quality_equivalence_passed"))
    need(overall is a["batch8_quality_adjusted_speed_passed"], "quality-adjusted speed disposition differs")
    out = {"aggregate_checksum_verified": True, "published_intervals_reused_not_resampled": True,
           "no_private_files_read": True, "batch8_quality_adjusted_speed_passed": overall,
           "workloads": materialized, "geometry_audit": audit_geometry(a), "scheduler": scheduler()}
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
