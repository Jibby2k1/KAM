"""Time locked one-pass-through-each-required-layout DREAM serving."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from importlib import import_module
from math import fsum, isfinite
import json
from pathlib import Path
import statistics
import struct
import sys
from time import perf_counter


STUDY = "kam-e384-dream-staged-serving-v1"
E361_MANIFEST = "aa07faf32a277553bdbeaecbff1fcc4f761903d9be8bf7b2c6f214ade506a97d"
E361_LETTERS = "b531f657bc9655d9cab33d547aa07588e6314292a8dd21ec902b19b0bf1183dc"
E361_QUAL = "d6fb928881ceedf88c93b1fc22e19722ec0450908e4c899b8a364d1be8ecee92"
E371 = "af6b022291a2f0bf9def03c10aa8d038a03b6313d25fd134719280669cf11902"
E371_GRADE = "c95fca65437e62bcc7336c86d9e9fb259e0bc83bc9dbf6b92f9bc3f2dd32e619"
E371_FIT = "7c36dcc5fbe4031ef5fefca6e002d007c2180f3bb969877578098a941b61fb7e"
E371_CAL = "b1e01781775de93daae12f5aa646613ca1e792d2d2db0262551eaa3a99ac0ff5"
LAYOUTS = tuple("letter-" + view for view in ("012", "120", "201", "021", "102", "210"))
QUESTIONS, WINDOW, BATCH = 2040, 256, 8
WALL_LIMIT, PROJ_LIMIT, MEM_LIMIT = 1620, 1320, 80 * 1024**3
HERE = Path(__file__).resolve().parent


def require(condition, why):
    if not condition:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def ensure_stage(root, filename, pin):
    root = root.resolve()
    source = (root / filename).read_bytes()
    require(digest(source) == pin, "DREAM serving source-module pin changed")
    for row in source.decode("ascii").splitlines():
        expected, name = row.split(maxsplit=1)
        target = root / name
        require(target.resolve().is_relative_to(root) and not target.is_symlink() and digest(target.read_bytes()) == expected,
                "DREAM serving source file changed")
    return root


def checked_import(path, name):
    sys.path.insert(0, str(path))
    module = import_module(name)
    require(Path(module.__file__).resolve() == path / (name + ".py"), "DREAM serving module import shadowed")
    return module


def exact_logits(a, b):
    return struct.pack("<3f", *a) == struct.pack("<3f", *b)


def alignment(view, pair):
    permutation = tuple(map(int, view[-3:]))
    return tuple(pair[permutation.index(j)] for j in range(3))


def fully_pooled(views):
    averages = tuple(fsum(column) / len(views) for column in zip(*views, strict=True))
    return max(range(3), key=averages.__getitem__)


def row_plan(c, wire):
    bins = {}
    for row in wire:
        index, mode = row["ordinal"], row["mode"]
        width = c.bucket(len(row["tokens"]))
        bins[index, mode] = width, row
    require(len(bins) == 6 * QUESTIONS, "DREAM serving exact source row universe changed")
    return bins


def read_layout(reader, bins, ordinals, mode, clocks):
    by_width = {}
    for index in ordinals:
        width, row = bins[index, mode]
        by_width.setdefault(width, []).append(row)
    output = {}
    for width, rows in sorted(by_width.items()):
        rows.sort(key=lambda row: (len(row["tokens"]), row["ordinal"]))
        for low in range(0, len(rows), BATCH):
            real = rows[low:low+BATCH]
            physical = real + [real[0]] * (BATCH-len(real))
            values, seconds, _ = reader.timed(physical, width, mode)
            require(len(values) == BATCH and isfinite(seconds) and seconds > 0, "DREAM serving batch timer invalid")
            clocks["model_batch_s"] += seconds
            clocks["forwards"] += 1
            clocks["physical_slots"] += BATCH
            clocks["active_layouts"] += len(real)
            for row, values_at_letters in zip(real, values[:len(real)], strict=True):
                output[row["ordinal"]] = alignment(mode, values_at_letters)
    require(set(output) == set(ordinals), "DREAM serving real batch membership changed")
    return output


def evaluate(reader, bins, which, ordinals, policy, beta, radius):
    begin = perf_counter()
    clocks = Counter()
    observed = {i: [] for i in ordinals}
    active = list(ordinals)
    decisions = {}
    states = {}
    for index, mode in enumerate(LAYOUTS):
        if not active:
            break
        output = read_layout(reader, bins, active, mode, clocks)
        next_active = []
        for i in active:
            variant = observed[i]
            variant.append(output[i])
            if which == "staged" and index >= 2:
                state = policy.start(variant, beta, radius) if index == 2 else policy.append(states[i], output[i])
                states[i] = state
                action = policy.decide(state)
                if action is not None:
                    decisions[i] = action
                    continue
            elif index == 5:
                decisions[i] = fully_pooled(variant), 6
                continue
            next_active.append(i)
        active = next_active
    require(not active and len(decisions) == len(observed), "DREAM timed windows did not settle")
    clocks["ready_window_s"] = perf_counter() - begin
    clocks["window_rows"] = len(ordinals)
    return observed, decisions, dict(clocks)


def p95(values):
    position = (len(values)-1)*.95
    whole = int(position)
    return values[whole] + (position-whole)*(values[min(whole+1, len(values)-1)]-values[whole])


def lane_summary(rows):
    elapsed = sorted(row["ready_window_s"] for row in rows)
    return {"all_windows_wall_s": sum(elapsed), "median_window_wall_s": statistics.median(elapsed),
            "p95_window_wall_s": p95(elapsed), "summed_model_batch_s": sum(row["model_batch_s"] for row in rows),
            **{key: sum(row[key] for row in rows) for key in ("forwards", "physical_slots", "active_layouts", "window_rows")}}


def main_run(args, c, gpu, policy, reference_policy):
    import torch

    start_time = perf_counter()
    e350_reader, stock, base = c.inherit(args)
    common, engine, load, adapters = base.load_parent(args.e314)
    cfg = common.plan()
    engine.require_runtime(cfg, torch)
    assignment = base.assigned(cfg)
    names = tuple(common.model_key(item) for item in assignment)
    require(names == c.CHECKPOINTS and 0 <= args.slot < 7 and tuple(policy.VIEW_ORDER) == LAYOUTS
            and tuple(reference_policy.VIEW_ORDER) == LAYOUTS, "DREAM frozen runtime roles changed")
    receipt, _ = c.read_doc(args.blind / "reader-receipt.json", 65536, E361_LETTERS)
    c.validate_receipt(receipt, "letters", base.TOKENIZER_FILES)
    seal, _ = c.read_doc(args.source_qualification, 65536, E361_QUAL)
    require(seal["phase"] == "letters" and seal["gold_accessed"] is False and seal["native_rows"] == QUESTIONS
            and seal["reader_receipt_sha256"] == E361_LETTERS, "DREAM original letter numeric qualification changed")
    fitted, _ = c.read_doc(args.policy, 8192, args.policy_sha256)
    require(set(fitted) == {"study", "E371_manifest_sha256", "E371_grade_sha256", "E371_fit_sha256",
                            "E371_calibration_sha256", "reader_names", "betas", "radius", "fit_and_calibration_only"}
            and fitted["study"] == STUDY and fitted["E371_manifest_sha256"] == E371
            and fitted["E371_grade_sha256"] == E371_GRADE and fitted["E371_fit_sha256"] == E371_FIT
            and fitted["E371_calibration_sha256"] == E371_CAL and tuple(fitted["reader_names"]) == names
            and fitted["fit_and_calibration_only"] is True and len(fitted["betas"]) == 7,
            "frozen DREAM serving policy binding failed")
    beta, radius = Fraction(fitted["betas"][args.slot]), Fraction(fitted["radius"])
    require(Fraction(1, 4) <= beta <= 4 and radius >= 0, "DREAM fitted slope or radius outside exact scope")
    base.verify_tokenizer(args.model/"model", cfg["tokenizer_files"])
    old = seal["readers"][args.slot]
    require(old["model_key"] == names[args.slot] and old["slot"] == args.slot, "DREAM archived model row changed")
    model, tok, stack, actual = load.load_checkpoint(args.model, *assignment[args.slot])
    try:
        registry = common.pins(cfg)
        engine.authenticate_loaded(cfg, model, tok, actual, registry[names[args.slot]])
        require(actual["adapter_sha256"] == old["adapter_sha256"]
                and digest(actual["model_fingerprints"].encode()) == old["model_fingerprints_sha256"],
                "DREAM frozen reader differs from established E361 reader")
        reader = e350_reader.reader_class(stock)(model, stack, tok, torch, adapters.mixed_precision,
                                                   receipt["letter_token_ids"], base)
        memory = lambda: engine.memory(torch)
        torch.cuda.reset_peak_memory_stats()
        generated = gpu.generated(reader, stock, receipt, start_time, memory)
        projected_two = 2*generated["projected_s"] - generated["setup_s"] + 45
        require(generated["passed"] and projected_two <= PROJ_LIMIT, "DREAM generated two-arm admission failed")
        raw, _ = c.read_doc(args.blind/"blind-wire.json", c.MAX_WIRE, receipt["blind_wire_sha256"])
        c.validate_wire(raw, receipt, "letters", tok=tok)
        bins = row_plan(c, raw)
        choice = args.old_results / f"run-{args.slot:02d}" / "predictions.json"
        data, _ = c.read_doc(choice, 32*1024**2, old["predictions_sha256"])
        require(data["model_key"] == names[args.slot] and data["phase"] == "letters"
                and data["source_wire_sha256"] == receipt["blind_wire_sha256"] and len(data["rows"]) == 6*QUESTIONS,
                "DREAM archived score geometry changed")
        archive = {(row["ordinal"], row["mode"]): alignment(row["mode"], row["logits"]) for row in data["rows"]}
        require(set(archive) == set(bins), "DREAM archived selected-score roster changed")

        def time_guard():
            require(perf_counter() - start_time <= WALL_LIMIT and max(memory().values()) <= MEM_LIMIT,
                    "DREAM two-arm application resource guard")

        paired_windows, census = [], Counter()
        for window_idx, low in enumerate(range(0, QUESTIONS, WINDOW)):
            ordinals = tuple(range(low, min(low+WINDOW, QUESTIONS)))
            names_by_order = ("six", "staged") if (window_idx+args.slot)%2 == 0 else ("staged", "six")
            pair = {}
            for which in names_by_order:
                time_guard()
                torch.cuda.synchronize()
                pair[which] = evaluate(reader, bins, which, ordinals, policy, beta, radius)
            baseline_rows, baseline_actions, baseline_time = pair["six"]
            stage_rows, stage_actions, stage_time = pair["staged"]
            for i in ordinals:
                prior = [archive[i, mode] for mode in LAYOUTS]
                baseline, staged = baseline_rows[i], stage_rows[i]
                expected = reference_policy.act(lambda j: tuple(map(Fraction, prior[j])), beta, radius)
                census["reference_action_mismatches"] += int(stage_actions[i] != expected)
                census["baseline_choice_mismatches"] += int(baseline_actions[i] != (fully_pooled(prior),6))
                census["any_stage_vs_full_choice_mismatches"] += int(stage_actions[i][0] != baseline_actions[i][0])
                census["any_reference_vs_full_choice_mismatches"] += int(expected[0] != fully_pooled(prior))
                census["baseline_logit_triplets_checked"] += len(baseline)
                census["staged_logit_triplets_checked"] += len(staged)
                census["baseline_archived_bit_mismatches"] += sum(not exact_logits(a,b)
                                                                   for a,b in zip(baseline,prior,strict=True))
                census["staged_archived_bit_mismatches"] += sum(not exact_logits(a,b) for a,b in zip(staged,prior))
                census["staged_baseline_bit_mismatches"] += sum(not exact_logits(a,b) for a,b in zip(staged,baseline))
                census[f"layout_count_{stage_actions[i][1]}"] += 1
            paired_windows.append({"ordinal_window": window_idx, "clock_order": names_by_order,
                                   "six": baseline_time, "staged": stage_time})
        time_guard()
        summary = {key: lane_summary([row[key] for row in paired_windows]) for key in ("six", "staged")}
        require(summary["six"]["active_layouts"] == census["baseline_logit_triplets_checked"] == 6*QUESTIONS
                and summary["staged"]["active_layouts"] == census["staged_logit_triplets_checked"]
                and summary["six"]["window_rows"] == summary["staged"]["window_rows"] == QUESTIONS,
                "DREAM matched hardware clock denominator changed")
        fidelity = all(census[key] == 0 for key in ("reference_action_mismatches", "baseline_choice_mismatches",
                                                    "baseline_archived_bit_mismatches", "staged_archived_bit_mismatches",
                                                    "staged_baseline_bit_mismatches"))
        return {"study": STUDY, "stage_manifest_sha256": args.stage_sha256, "policy_sha256": args.policy_sha256,
                "policy_source_sha256": args.policy_source_sha256, "original_qualification_sha256": E361_QUAL,
                "original_predictions_sha256": old["predictions_sha256"], "E371_assessment_sha256": E371_GRADE,
                "slot": args.slot, "reader": names[args.slot], "questions": QUESTIONS,
                "physical_generated_admission_passes": True, "physical_projected_s": projected_two,
                "generated_source_delta_max": max(lane["reference_max_delta"] for lane in generated["cells"]),
                "wall_time_pair": summary, "clock_windows": paired_windows, "fidelity_counts": dict(census),
                "all_prespecified_fidelity_checks_pass": fidelity, "peak_memory": memory(),
                "application_s": perf_counter()-start_time, "native_key_opened_or_any_per_row_results_written": False}
    finally:
        stack.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("e361", "e350", "e346", "e334", "e314", "model", "blind", "source-qualification",
                 "old-results", "policy", "policy-source", "reference-source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("stage-sha256", "policy-sha256", "policy-source-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--slot", type=int, required=True)
    args = parser.parse_args()
    ensure_stage(HERE, "E384_STAGE.sha256", args.stage_sha256)
    parent = ensure_stage(args.e361, "E361_COMPUTE.sha256", E361_MANIFEST)
    common = checked_import(parent, "common_e361")
    gpu = checked_import(parent, "reader_e361")
    source = ensure_stage(args.policy_source, "E384_POLICY.sha256", args.policy_source_sha256)
    ref = ensure_stage(args.reference_source, "E371_STAGE.sha256", E371)
    policy = checked_import(source, "integer_stop_e384")
    reference = checked_import(ref, "policy_e371")
    raw = json.dumps(main_run(args, common, gpu, policy, reference), sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode() + b"\n"
    with args.output.open("xb") as output:
        output.write(raw)
    print(digest(raw))
