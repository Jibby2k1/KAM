"""Derive an allowlisted, aggregate-only E154 receipt from the sealed private grade."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite, fsum
from pathlib import Path
import re


ADMISSION = "bb1082a4ac782e93a9c97d983ee1b5513d0a08a966f5d4165fe25855f89248f4"
STAGE = "b0d6f8a8d0ee7d053f9ea946a2abee59f88907c11c3c82134826d00750b6eb49"
UPSTREAM = "db43f92ff634bbce1c33d1fb15858aec4bba509a"
STUDY = "kam-e154-ruler-multikey3-v1"
SEEDS = (731201, 731211, 731221)
TAGS = ("0-untouched-pretrained", *(f"{s}-lower_lr_kl05-{a}" for s in SEEDS for a in ("kam", "dot")))
WIDTHS = {"4096": (2449, 3923.0, 3966), "8192": (6526, 8009.5, 8064)}
CONTRASTS = ("kam_minus_dot", "kam_minus_untouched", "dot_minus_untouched")
SHA = re.compile(r"[0-9a-f]{64}\Z")
RUNTIME = {"gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "torch": "2.8.0+cu128",
           "transformers": "5.14.0", "tokenizers": "0.22.2"}


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, floor=0, ceiling=float("inf")):
    ensure(type(value) in (int, float) and isfinite(value) and floor <= value <= ceiling,
           "Non-numeric or out-of-range aggregate field")
    return value


def count(value, ceiling=128):
    ensure(type(value) is int and 0 <= value <= ceiling, "Invalid count")
    return value


def metric(row, width):
    n = count(row["rows"])
    official = count(row["official_hits"])
    strict = count(row["strict_hits"])
    null = count(row["null_continuations"])
    ensure(n == 128 and strict <= official <= n - null, "Score denominators or nesting differ")
    ensure(row["official_ruler"] == round(official/n*100, 2) and
           row["strict_em_percentage"] == round(100*strict/n, 2), "Score differs from exact hit counts")
    ensure(tuple(row["scored_prompt_tokens"]) == WIDTHS[width], "Scored original width roster changed")
    runtime = row["runtime"]
    ensure(runtime["n"] == n and number(runtime["prompt_tokens"]) <= n * (int(width)-128) and
           number(runtime["generated_tokens"]) <= n * 128, "Invalid runtime totals")
    peak = row["device_peak"]
    return {"rows": n, "official_hits": official, "official_ruler": row["official_ruler"],
            "strict_hits": strict, "strict_em_percentage": row["strict_em_percentage"],
            "null_continuations": null, "decoded_budget_exhausted": count(row["decoded_budget_exhausted"]),
            "scored_seconds": number(runtime["s"]), "generated_tokens": int(runtime["generated_tokens"]),
            "device_allocated_peak_bytes": number(peak["allocated_bytes"], 0, 85899345920),
            "device_reserved_peak_bytes": number(peak["reserved_bytes"], 0, 85899345920)}


def contrasts(raw):
    result = {}
    for metric_name in ("official", "strict"):
        group = raw[metric_name]
        result[metric_name] = {}
        for key in CONTRASTS:
            row = group[key]
            lo, hi = row["paired_95_interval_percentage_points"]
            ensure(number(lo, -100, 100) <= number(hi, -100, 100), "Invalid confidence limits")
            point = number(row["percentage_points"], -100, 100)
            seeds = {str(s): number(row["seed_deltas_percentage_points"][str(s)], -100, 100) for s in SEEDS}
            ensure(abs(fsum(seeds.values()) / 3 - point) < 1e-9, "Seed effects and pooled effect disagree")
            result[metric_name][key] = {"percentage_points": point,
                                        "paired_95_interval_percentage_points": [lo, hi],
                                        "seed_deltas_percentage_points": seeds}
    return result


def eos(value):
    ensure(isinstance(value, list) and 1 <= len(value) <= 2 and value == sorted(set(value)) and
           set(value) <= {128001, 128009}, "Unsupported EOS receipt")
    return value


def timing(row, expected_pass):
    checked_status = row["go"]
    seconds = number(row["projected_all_in_s"])
    bytes_peak = number(row["max_measured_device_bytes"])
    ensure(type(checked_status) is bool and checked_status is expected_pass and
           checked_status == (seconds <= 3000 and bytes_peak <= 85899345920) and
           row["held_prompts_opened"] is False and row["held_truth_opened"] is False and
           row["context_ceiling"] == 8192 and row["generation_cap"] == 128 and
           row["forced_width_count_total"] == 7 and set(row["checkpoints"]) == set(TAGS),
           "Timing phase status or stage geometry differs")
    return {"go": checked_status, "projected_all_in_s": seconds, "peak_device_bytes": bytes_peak,
            "preflight_elapsed_s": number(row["preflight_elapsed_s"]),
            "effective_eos_token_ids": eos(row["effective_eos_token_ids"]),
            "natural_rows_per_width_per_checkpoint": 8, "forced_rows_total": 7,
            "before_test_prompts_and_gold": True}


def summarize_grade(raw):
    ensure(raw["study"] == STUDY and raw["panel_admission_sha256"] == ADMISSION and
           raw["opened_gold_only_after_all_outcomes_sealed"] is True and
           raw["separate_widths_no_pairing_across_lengths"] is True and
           raw["bootstrap_draws"] == 8192 and raw["bootstrap_seed"] == 305197 and
           raw["runtime"] == RUNTIME and SHA.fullmatch(raw["score_seal_sha256"]),
           "Graded artifact is not the registered sealed RULER run")
    by_width = {}
    ensure(set(raw["by_width"]) == set(WIDTHS), "Wrong scored widths")
    for w, panel in raw["by_width"].items():
        rows = panel["checkpoint_metrics"]
        ensure(set(rows) == set(TAGS), "Wrong checkpoint roster")
        by_width[w] = {
            "prompt_tokens_min_median_max": WIDTHS[w],
            "checkpoints": {tag: metric(rows[tag], w) for tag in TAGS},
            "paired_effects": contrasts(panel["paired_checkpoint_effects"]),
        }
    admitted = timing(raw["timing_admission"], True)
    ensure(admitted["effective_eos_token_ids"] == eos(raw["effective_eos_token_ids"]),
           "EOS changed after timing")
    return {"status": "sealed-complete", "by_width": by_width, "sealed_outcomes_sha256": raw["score_seal_sha256"],
            "timing": admitted, "paired_bootstrap_draws": 8192, "paired_bootstrap_seed": 305197,
            "cross_width_paired": False, "runtime": RUNTIME}


def make_receipt(raw, kind, input_pin, job):
    ensure(SHA.fullmatch(input_pin) and re.fullmatch(r"[1-9][0-9]{0,15}", job), "Unpinned input or invalid job ID")
    summary = (summarize_grade(raw) if kind == "complete" else
               {"status": "timing-admission-stop", "timing": timing(raw, False), "held_quality_measured": False})
    return {"study": STUDY, "task": "niah_multikey_3", "nvidia_commit": UPSTREAM,
            "panel_admission_sha256": ADMISSION, "scoring_stage_lock_sha256": STAGE,
            "input_aggregate_sha256": input_pin, "job_id": int(job),
            "scope": "one synthetic task, independent widths, original 128-token reserve",
            "official_rule": "NVIDIA case-insensitive substring recall after official postprocessing",
            "strict_rule": "case-sensitive entire official-postprocessed output",
            **summary}


def fixture():
    row = {"go": False, "projected_all_in_s": 3702., "max_measured_device_bytes": 70*2**30,
           "held_prompts_opened": False, "held_truth_opened": False, "context_ceiling": 8192,
           "generation_cap": 128, "forced_width_count_total": 7, "preflight_elapsed_s": 261.,
           "effective_eos_token_ids": [128001, 128009], "checkpoints": {k: {} for k in TAGS},
           "private_sentences": ["raw-example-never-written"]}
    stop = make_receipt(row, "timing-stop", "ab" * 32, "1")
    assert stop["status"] == "timing-admission-stop" and "raw-example" not in json.dumps(stop)
    row.update(go=True, projected_all_in_s=1534.)
    zero = {"percentage_points": 0., "paired_95_interval_percentage_points": [0., 0.],
            "seed_deltas_percentage_points": {str(s): 0. for s in SEEDS}}
    result = {"study": STUDY, "panel_admission_sha256": ADMISSION, "opened_gold_only_after_all_outcomes_sealed": True,
              "separate_widths_no_pairing_across_lengths": True, "bootstrap_draws": 8192, "bootstrap_seed": 305197,
              "runtime": RUNTIME, "score_seal_sha256": "cd" * 32, "timing_admission": row,
              "effective_eos_token_ids": [128001, 128009], "by_width": {}}
    for w in WIDTHS:
        data = {"rows": 128, "official_hits": 4, "strict_hits": 2, "null_continuations": 1,
                "scored_prompt_tokens": WIDTHS[w], "official_ruler": 3.12, "strict_em_percentage": 1.56,
                "decoded_budget_exhausted": 5, "runtime": {"n": 128, "s": 5.0, "prompt_tokens": 350000,
                                                              "generated_tokens": 1024},
                "device_peak": {"allocated_bytes": 63*2**30, "reserved_bytes": 70*2**30},
                "completion": "raw-answer-never-written"}
        result["by_width"][w] = {"checkpoint_metrics": {tag: data for tag in TAGS},
                                  "paired_checkpoint_effects": {m: dict.fromkeys(CONTRASTS, zero) for m in ("official","strict")}}
    completed = make_receipt(result, "complete", "ab" * 32, "1")
    assert completed["status"] == "sealed-complete" and "raw-answer" not in json.dumps(completed)
    try:
        make_receipt(dict(result, opened_gold_only_after_all_outcomes_sealed=False), "complete", "ab" * 32, "1")
    except ValueError:
        pass
    else:
        raise AssertionError("Unsafe run was accepted")
    print("Generated complete and admission-stop receipts pass. Unrecognized text fields are discarded.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("complete", "timing-stop"))
    parser.add_argument("--result", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--job")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    if args.fixture:
        fixture()
    else:
        if not all((args.mode, args.result, args.sha256, args.job, args.output)):
            parser.error("--mode, --result, --sha256, --job and --output are required")
        data = args.result.read_bytes()
        ensure(sha256(data).hexdigest() == args.sha256, "Aggregate identity differs from the supplied pin")
        result = make_receipt(json.loads(data), args.mode, args.sha256, args.job)
        with args.output.open("x") as out:
            json.dump(result, out, indent=2, sort_keys=True, allow_nan=False)
            out.write("\n")
        print("Wrote allowlisted E154 receipt.")
