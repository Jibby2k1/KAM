"""Blind late-final-norm execution using the signed E232 operators."""
from collections import Counter
from math import fsum, isfinite, sqrt
from pathlib import Path

from causal_e225 import ACTIVE, CENTERS, MODES, mode_name, reduce
from common import checked, digest, read, require
from normalizer_e232 import (ARMS, HERE as E232_HERE, SITE, exact, forward, frozen_output,
                             gain_difference, pick, setup as e232_setup)
from symmetric_edit import GRID, apply, plan_edits, rms
from verify_e232 import EXPECTED_COUNTS, verify


HERE = Path(__file__).resolve().parent
METHODS = ("pre_recomputed", "pre_frozen_gain", "post")
DIRECTIONS = ("projected", "rotated")
WIDTH_STEPS = {64: 1, 96: 2, 128: 2, 192: 1}
RMS_FIELDS = ("raw_interaction_coefficient_rms", "projected_interaction_coefficient_rms",
              "rotated_interaction_coefficient_rms", "projected_realized_displacement",
              "rotated_realized_displacement", "projected_bf16_cast_rms", "rotated_bf16_cast_rms")


def setup():
    lock = read(HERE / "LOCK_E241.json")
    e232_lock, runtime_source, inputs = e232_setup()
    cfg, parent, e214, source, _, _, _, e225 = inputs
    require(digest(E232_HERE / "E232_STAGE.sha256") == lock["e232_stage_sha256"] and
            digest(E232_HERE / "PROTOCOL_E232.md") == lock["e232_protocol_sha256"] and
            digest(E232_HERE / "LOCK_E232.json") == lock["e232_lock_sha256"],
            "Pinned E232 source, protocol or lock changed")
    for line in (E232_HERE / "E232_STAGE.sha256").read_text().splitlines():
        pin, name = line.split("  ", 1)
        require(not name.startswith(("/", ".")) and "/" not in name and digest(E232_HERE / name) == pin,
                "Pinned E232 source closure changed")
    require(lock["checkpoint"] == e232_lock["model"] == e225["model"] == [0, "untouched", "pretrained"] and
            lock["site"] == "final_rms_norm_only" and lock["paired_draws"] == e232_lock["paired_draws"] and
            lock["preflight_generated_e232_seed"] == e232_lock["b8_cohort_generated_seed"] and
            lock["primary_nats_per_word"] == e232_lock["primary_nats_per_word"] == .1 and
            lock["words"] == source["rows"] == 256 and lock["target_steps"] == source["target_tokens"] == 283 and
            lock["b8_batches"] == source["b8_batches_per_mode"] == 33 and lock["batch"] == cfg["batch"] == 8 and
            lock["source_wire_sha256"] == source["held_wire_sha256"] == parent["source_wire_sha256"] and
            lock["historical_e200_score_seal_sha256"] == e225["e200_score_seal_sha256"] == e214["e200_score_seal_sha256"],
            "Frozen source, allocation, interpretation or historical scores changed")
    original = checked(HERE / "E232_GENERATED_ADMISSION.json", lock["e232_admission_sha256"])
    summary = checked(HERE / "E232_GENERATED_SUMMARY.json", lock["e232_summary_sha256"])
    rerun = verify(original, e232_lock, lock["e232_protocol_sha256"], lock["e232_lock_sha256"])
    require(summary == {**rerun, "admission_sha256": lock["e232_admission_sha256"]} and
            summary["generated_all_raw_and_numeric_gates_passed"] is True and
            original["runtime"] == cfg["runtime"] and
            original["e222_prerequisite"]["external_generated_e222_receipt_sha256"] == lock["e222_generated_sha256"],
            "E232 frozen generated gates did not independently replay")
    return lock, runtime_source, inputs


def nonnegative(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def movement_match(p, r, lock):
    limit = lock["within_method_normalized_movement"]
    require(nonnegative(p) and nonnegative(r), "Invalid realized movement")
    mean = (p + r) / 2.
    relative = abs(p-r) / mean if mean > 0. else None
    passed = (min(p, r) > limit["min_pair_rms_each"] and relative is not None and
              relative <= limit["max_relative_to_mean_mismatch"])
    return {"projected": p, "rotated": r, "relative_mismatch_to_mean": relative, "passed": passed}


def pooled_bf16(reports, weights, limits):
    require(all(r["positions"] == n and r["hidden_width"] == 4096 and
                0 <= r["pointwise_rounding_bound_max_abs_excess"] <= r["planned_effect_tolerance"] and
                0 <= r["planned_marginal_max_abs_error"] <= r["planned_effect_tolerance"]
                for r, n in zip(reports, weights, strict=True)), "Inherited E222 structural numerics did not replay")
    def aggregate(values):
        require(all(nonnegative(v) for v in values), "Invalid aggregate RMS input")
        return sqrt(fsum(n*v*v for n,v in zip(weights, values, strict=True))/sum(weights))
    z = {k: aggregate([r[k] for r in reports]) for k in RMS_FIELDS}
    drift = [aggregate([r[key][i] for r in reports]) for i in range(3)
             for key in ("projected_intercept_first_second_rms_drift", "rotated_intercept_first_second_rms_drift")]
    raw = z["raw_interaction_coefficient_rms"]
    p, s = z["projected_realized_displacement"], z["rotated_realized_displacement"]
    checks = {"live": raw > limits["minimum_live_interaction_rms"],
              "suppression": z["projected_interaction_coefficient_rms"] <= raw*limits["max_projected_fraction"],
              "movement": max(abs(p-raw), abs(s-raw)) <= raw*limits["max_displacement_drift_ratio"],
              "matched": abs(p-s) <= raw*limits["max_displacement_mismatch_ratio"],
              "marginals": max(drift) <= raw*limits["max_marginal_and_anchor_drift_ratio"]}
    return {**z, "checks": checks, "passed": all(checks.values()), "max_marginal_drift": max(drift),
            "batch_gate_misses": sum(not t["live_numerical_gate_passed"] for t in reports)}


def pool(batches, lock, limits, source):
    weights = [r["target_steps"] for r in batches]
    expect_widths = {x["ceiling"]: (x["rows"] + 7)//8 for x in source["width_buckets"]}
    expected_word_counts = {x["ceiling"]: tuple(min(8, x["rows"] - i) for i in range(0, x["rows"], 8))
                            for x in source["width_buckets"]}
    require(len(batches) == lock["b8_batches"] and sum(weights) == lock["target_steps"] and
            [r["index"] for r in batches] == list(range(len(batches))) and
            Counter(r["width"] for r in batches) == Counter(expect_widths) and
            all(tuple(r["full_shape"][0] for r in batches if r["width"] == w) == counts
                for w, counts in expected_word_counts.items()) and
            all(r["full_shape"][1] == r["width"] and r["hidden_width"] == 4096 and
                r["parity_counts"] == EXPECTED_COUNTS and set(r["by_blind_center"]) == set(CENTERS) and
                0 < r["target_steps"] <= r["full_shape"][0]*WIDTH_STEPS[r["width"]] and
                r["target_steps"] >= r["full_shape"][0] and nonnegative(r["seconds"]) and r["seconds"] > 0
                for r in batches), "Physical, target-predecessor or raw exact census changed")
    out = {}
    for c in CENTERS:
        reports = [r["by_blind_center"][c] for r in batches]
        geometry = {k: pooled_bf16([r[k] for r in reports], weights, limits) for k in ("pre", "post")}
        normalized = {}
        gain = {}
        def pooled(values):
            require(all(nonnegative(v) for v in values), "Invalid pooled post-head-input movement")
            return sqrt(fsum(n*v*v for n,v in zip(weights, values, strict=True))/sum(weights))
        for m in METHODS:
            common = [r["head_input_movements"][m] for r in reports]
            p, s = (pooled([x[d] for x in common]) for d in DIRECTIONS)
            normalized[m] = {**movement_match(p, s, lock),
                             "batch_movement_misses": sum(not movement_match(x["projected"], x["rotated"], lock)["passed"]
                                                        for x in common)}
        for d in DIRECTIONS:
            cells = [r["gain_diagnostics"][d] for r in reports]
            require(all(len(x) == 4 for x in cells), "Incomplete gain cell diagnostic")
            gain[d] = {k: pooled([sqrt(fsum(q[k]**2 for q in x)/4) for x in cells])
                       for k in ("gain_ratio_minus_one_rms", "actual_normalized_gain_change_rms",
                                 "ideal_after_gamma_gain_change_rms", "actual_minus_ideal_bf16_pipeline_rms")}
            gain[d]["raw_frozen_recomputed_changed"] = sum(q["raw_frozen_recomputed_changed"] for x in cells for q in x)
            gain[d]["gain_ratio_min"] = min(q["gain_ratio_min"] for x in cells for q in x)
            gain[d]["gain_ratio_max"] = max(q["gain_ratio_max"] for x in cells for q in x)
            require(0 < gain[d]["gain_ratio_min"] <= gain[d]["gain_ratio_max"] and
                    0 <= gain[d]["raw_frozen_recomputed_changed"] <= 4*lock["target_steps"]*4096,
                    "Pooled original-vs-frozen gain diagnostic changed denominator")
        out[c] = {"factorial_geometry": geometry, "normalized_head_input_movements": normalized,
                  "gain_diagnostics": gain,
                  "passed": all(x["passed"] for x in (*geometry.values(), *normalized.values()))}
    return {"by_blind_center": out, "target_steps": sum(weights), "batches": len(batches),
            "all_passed": all(q["passed"] for q in out.values())}


def suite(dec, b, limits, observe=None):
    torch = dec.torch
    norm = dec.model.model.norm
    head = dec.model.lm_head
    require(type(head) is torch.nn.Linear and head.bias is None and head.weight.dtype == torch.bfloat16 and
            norm.weight.dtype == torch.bfloat16 and norm.variance_epsilon > 0 and not dec.model.training,
            "Untouched final gamma or bias-free BF16 head is unavailable")
    baseline, output = {}, {k: {} for k in ARMS}
    checks = dict.fromkeys(("live_full_norm_raw", "live_gathered_head_raw", "no_hook_raw",
                            "pre_noop_raw", "post_noop_raw", "e225_recomputed_raw",
                            "e225_recomputed_scores", "altered_full_norm_raw"), 0)
    for mode in MODES:
        observed, trace = forward(dec, b, mode)
        stock = dec.logits(b, mode)
        require(exact(torch, observed, stock), "Capture-only changed unhooked raw logits")
        prior_values = pick(trace.inputs, b)
        post_values = pick(trace.stock, b)
        pre_noop, _ = apply(dec, SITE, b, mode, "exact_noop", prior_values)
        post_noop, _ = forward(dec, b, mode, patch_out=post_values.float().to(torch.bfloat16),
                               expected_inputs=trace.inputs)
        require(exact(torch, stock, pre_noop) and exact(torch, stock, post_noop),
                "Physical no-op changed raw full vocabulary")
        for key in ("live_full_norm_raw", "live_gathered_head_raw", "no_hook_raw", "pre_noop_raw", "post_noop_raw"):
            checks[key] += 1
        output["no_op"][mode] = reduce(dec, b, stock)
        if observe is not None:
            observe("no_op", mode, stock)
        baseline[mode] = (trace.inputs, trace.old_gain, prior_values, post_values)
    numerics = {}
    for center in CENTERS:
        modes = {g: mode_name(center, g) for g in GRID}
        before = {g: baseline[m][2] for g, m in modes.items()}
        after = {g: baseline[m][3] for g, m in modes.items()}
        pre = plan_edits(torch, before, limits)
        post = plan_edits(torch, after, limits)
        directions = {}
        motion = {m: {} for m in METHODS}
        for which in ("projected", "rotated"):
            gains = []
            d2 = {method: [] for method in METHODS}
            for g, m in modes.items():
                x, g0, pre_x, post_x = baseline[m]
                pre_patch = getattr(pre, which)[g]
                original_e225, _ = apply(dec, SITE, b, m, pre_patch, pre_x)
                recomputed, new = forward(dec, b, m, pre_values=pre_patch, pre_expected=pre_x)
                require(exact(torch, original_e225, recomputed) and exact(torch, pick(new.inputs, b), pre_patch),
                        "Raw E225 recomputed pre-RMS branch differs")
                q = reduce(dec, b, recomputed)
                require(q == reduce(dec, b, original_e225), "Original E225 generated NLL and greedy components changed")
                output["pre_recomputed_" + which][m] = q
                if observe is not None:
                    observe("pre_recomputed_" + which, m, recomputed)
                checks["e225_recomputed_raw"] += 1
                checks["e225_recomputed_scores"] += 1
                checks["altered_full_norm_raw"] += 1

                frozen = frozen_output(dec, b, x, g0, pre_patch)
                f_logits, _ = forward(dec, b, m, patch_out=frozen, expected_inputs=x)
                output["pre_frozen_gain_" + which][m] = reduce(dec, b, f_logits)
                post_patch = getattr(post, which)[g]
                p_logits, _ = forward(dec, b, m, patch_out=post_patch, expected_inputs=x)
                output["post_" + which][m] = reduce(dec, b, p_logits)
                if observe is not None:
                    observe("pre_frozen_gain_" + which, m, f_logits)
                    observe("post_" + which, m, p_logits)
                with torch.inference_mode(), dec.precision():
                    for method, actual in zip(METHODS, (pick(new.stock, b), frozen, post_patch), strict=True):
                        d2[method].append(rms(actual.double() - post_x.double()) ** 2)
                    gains.append(gain_difference(torch, pre_patch, norm.weight, pick(g0, b), pick(new.old_gain, b),
                                                 frozen, pick(new.stock, b)))
            directions[which] = gains
            for method, values in d2.items():
                motion[method][which] = sqrt(fsum(values)/len(GRID))
        numerics[center] = {"pre": pre.telemetry, "post": post.telemetry, "gain_diagnostics": directions,
                            "head_input_movements": motion}
    require(set(output["no_op"]) == set(MODES) and all(set(output[a]) == set(ACTIVE) for a in ARMS[1:]) and
            all(len(rows) == len(b.counts) for arm in output.values() for rows in arm.values()) and
            all(v == (10 if k in ("live_full_norm_raw", "live_gathered_head_raw", "no_hook_raw", "pre_noop_raw", "post_noop_raw")
                       else 16) for k, v in checks.items()), "Incomplete blind arm, predecessor or exact-check denominator")
    return output, {"target_steps": len(b.gold), "hidden_width": norm.weight.numel(), "full_shape": list(b.ids.shape),
                    "all_numeric_gates": all(n[q]["live_numerical_gate_passed"] for n in numerics.values() for q in ("pre", "post")),
                    "parity_counts": checks, "by_blind_center": numerics}
