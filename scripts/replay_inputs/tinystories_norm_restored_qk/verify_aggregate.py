"""Verify E229's public aggregates without reading corpus data or model state."""

from hashlib import sha256
import json
from math import exp, isclose, isfinite, log
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent
RECEIPTS = ROOT / "receipts"
SOURCE = ROOT / "source"
PINNED = {
    RECEIPTS / "fit-release.json": "2c6cf921fb555c91c99513d24b6f4e6848bdb69603fd719123a50bc892525bb9",
    RECEIPTS / "held-aggregate.json": "b307a0365aef619faa77eda6990eaac443e14da2024c93e65492bcca31627c7f",
    RECEIPTS / "source-qualification.json": "0eab1c6e8bfc966b6fd4c8c48f8c7a2844793e7137571395c56510d67986aa18",
    RECEIPTS / "generated-timing-admission.json": "85d91e296966ab2355f18875d3fc1818beb2d95bdd715ad35e0a0cacbac4c3ce",
    SOURCE / "FIT_LOCK.json": "5ee6ad90121cfa3628c598cfd69a916fedc361078abfb3819375db4301b3ae7a",
    SOURCE / "SOURCE_TIMING_LOCK.json": "6aadde353523b8c354faff111ddc9935b1b7ea7beccaeee06ef8852433dc16ac",
}
CONTRASTS = {
    "identity_minus_both": {"identity": 1, "both": -1},
    "identity_minus_query": {"identity": 1, "query": -1},
    "identity_minus_key": {"identity": 1, "key": -1},
    "query_minus_both": {"query": 1, "both": -1},
    "key_minus_both": {"key": 1, "both": -1},
    "signed_factorial_loss_interaction": {"identity": 1, "query": -1, "key": -1, "both": 1},
}
PRIVATE_STAGE_FILES = {
    "FIT_HANDOFF.md", "STAGE_HANDOFF.md", "e229_fit.sbatch", "e229_fit_custody.sbatch",
    "e229_fit_env.sh", "e229_held.sbatch", "e229_source.sbatch", "e229_timing.sbatch",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(measured, expected, label):
    require(isclose(measured, expected, rel_tol=1e-12, abs_tol=1e-12), label)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify_provenance():
    for path, expected in PINNED.items():
        require(digest(path) == expected, "Unexpected SHA-256 for " + path.name)

    for manifest in ("E229_STAGE.sha256", "E229_FIT_STAGE.sha256"):
        covered = set()
        for line in (SOURCE / manifest).read_text().splitlines():
            expected, name = line.split()
            if name not in PRIVATE_STAGE_FILES:
                require(digest(SOURCE / name) == expected, "Archived stage mismatch for " + name)
                covered.add(name)
        if manifest == "E229_FIT_STAGE.sha256":
            require(
                covered | {manifest} == {path.name for path in SOURCE.iterdir() if path.is_file()},
                "Unaccounted stage copies",
            )


def count_correct(metrics, labels):
    require(metrics["labels"] == labels, "Scored denominator changed")
    nll = metrics["nll"]
    accuracy = metrics["accuracy"]
    require(isfinite(nll) and nll >= 0 and 0 <= accuracy <= 1, "Invalid byte metric")
    close(metrics["byte_perplexity"], exp(nll), "Byte perplexity mismatch")
    close(metrics["bits_per_byte"], nll / log(2), "Bits per byte mismatch")
    correct = accuracy * labels
    require(correct.is_integer(), "Non-integral number of correct bytes")
    return int(correct)


def verify_readiness(cfg, lock, source, timing, labels):
    require(source["archive_corpus_pins"] == cfg["corpus"], "Corpus commitment mismatch")
    require(source["old_registries_and_complete_ld02_roles_verified"], "Historical exclusions")
    require(source["ld02_panel_commitments_match"], "LD02 commitments did not match")
    require(source["source_roles_fit_dev_custodian_separated"], "Role separation")
    require(not source["held_model_readable_array_written"], "Held was materialized too early")
    require(not source["story_text_or_sample_ids_in_receipt"], "Unsafe source receipt")
    require(
        source["source_and_timing_lock_sha256"] == timing["lock_sha256"] == lock["source_timing_lock_sha256"],
        "Source/timing lock mismatch",
    )
    roles = source["fresh_role_counts_and_commits"]
    require(set(roles) == {"development", "held"}, "Panel roles changed")
    for role, row in roles.items():
        require(row["capacity_gate_met"] and row["new_complete_stories_selected"] == cfg["stories_per_panel"]
                and row["scored_labels"] == labels, "Bad panel accounting for " + role)
    require(roles["development"]["ordered_uint8_rows_sha256"] != roles["held"]["ordered_uint8_rows_sha256"],
            "Panel commitments collide")
    require(timing["all_fit_corpus_and_evaluation_data_remained_closed"]
            and not timing["real_model_checkpoint_opened"], "Generated timing touched native data")
    limits = cfg["timing"]
    require(timing["synchronized_flash_sdpa_pytorch_backend"] == limits["force_sdpa_backend"],
            "Timing backend mismatch")
    require(timing["runtime"] == {name: limits[name] for name in ("gpu", "torch", "cuda")},
            "Timing runtime mismatch")
    require(set(timing["cells"]) == set(cfg["cells"]), "Generated timing roster")

    projections = {}
    minimum_rates = {}
    peak_bytes = 0
    worst_norm_error = 0.0
    for cell, lanes in timing["cells"].items():
        require(set(lanes) == {"resident", "streamed"}, "Generated lanes incomplete")
        probe = lanes["streamed"]["canary"]
        require(all(probe[key] for key in (
            "causal_future_mutation_bitwise_exact", "untreated_projection_bits_exact",
            "visible_past_mutation_control_changed",
        )), "Generated L4 canary failed")
        worst_norm_error = max(worst_norm_error, probe["max_active_relative_bf16_post_round_norm_error"])
        for lane in lanes.values():
            peak_bytes = max(peak_bytes, *lane["peak"].values())
            require(lane["warm_steps"] == limits["warmup"] and len(lane["intervals"]) == limits["intervals"],
                    "Generated timing count mismatch")
            for interval in lane["intervals"]:
                require(interval["steps"] == limits["steps_per_interval"]
                        and interval["labels"] == interval["steps"] * cfg["batch"] * (cfg["story_window_bytes"] - 1),
                        "Generated interval exposure mismatch")
                close(interval["labels"] / interval["wall_seconds"], interval["labels_per_wall_second"],
                      "Generated throughput units mismatch")
        stream = lanes["streamed"]
        slowest_step = max(row["wall_seconds"] / row["steps"] for row in stream["intervals"])
        overhead = stream["evaluation_shape_probe"]["wall_seconds"] + stream["generated_synced_optimizer_closeout"]["wall_seconds"]
        projections[cell] = stream["startup_seconds"] + slowest_step * cfg["fit_steps"] + limits["checkpoint_writes_per_arm"] * overhead
        minimum_rates[cell] = min(row["labels_per_wall_second"] for row in stream["intervals"])
        booked = timing["resource"]["by_cell"][cell]
        close(projections[cell], booked["conservative_projected_seconds_before_headroom"], "Projection mismatch")
        close(minimum_rates[cell], booked["minimum_streamed_labels_per_s"], "Minimum timing rate mismatch")

    total_projection = limits["closeout_s"] + limits["headroom"] * sum(projections.values())
    close(total_projection, timing["resource"]["full_serial_four_cell_seed_projection_s"], "Serial projection mismatch")
    require(peak_bytes == timing["resource"]["peak_allocator_bytes"], "Allocator peak mismatch")
    admitted = (total_projection <= limits["max_projected_s"]
                and peak_bytes <= limits["peak_allocated_or_reserved_bytes"]
                and min(minimum_rates.values()) >= limits["min_streamed_labels_per_s"]
                and worst_norm_error <= limits["norm_relative_gate"])
    require(admitted and timing["resource"]["generated_admitted"], "Generated timing did not qualify")
    return {"projection_seconds": total_projection, "peak_bytes": peak_bytes,
            "minimum_streamed_labels_per_second": minimum_rates, "max_post_bf16_relative_norm_error": worst_norm_error}


def verify_fits(cfg, lock, fit, held, source, labels, exposure):
    seeds = [str(seed) for seed in cfg["seeds"]]
    cells = cfg["cells"]
    roster = [seed + "-" + cell for seed in seeds for cell in cells]
    rows = {row["tag"]: row for row in fit["ordered_cells"]}
    require(len(rows) == len(fit["ordered_cells"]) == lock["required_terminal_count"], "Fit count mismatch")
    require(list(rows) == roster == held["exact_ordered_fits"], "Canonical roster mismatch")
    ages = lock["checkpoints"]
    require(ages == cfg["fit_checkpoints"] and held["held_evaluated_only_at_final_age"] == fit["final_age"] == ages[-1],
            "Fixed endpoint mismatch")
    require(fit["checkpoint_files_verified"] == len(roster) * len(ages) == lock["required_checkpoint_count"],
            "Checkpoint count mismatch")
    require(fit["serialized_states_verified"] and fit["no_held_opened_at_fit_audit"], "Fit custody check failed")
    require(fit["same_held_offset_plan_sha256"] == source["held_private_offset_plan_commitment"], "Held plan mismatch")
    require(not held["held_rows_scores_or_weights_persisted"], "Unsafe held receipt")
    require(set(held["per_checkpoint_runtime_checks"]) == set(roster), "Held reload roster mismatch")
    require(all(row["exact_final_state_reloaded"] for row in held["per_checkpoint_runtime_checks"].values()),
            "Exact final state reload missing")

    train_by_seed = {}
    dev_by_seed = {}
    init_digests = set()
    for seed in seeds:
        train = {}
        development = {}
        first_weights = set()
        source_commit = source["fit_ordered_train_stream_commitments"][seed]
        require(source_commit["steps"] == cfg["fit_steps"] and source_commit["next_byte_labels"] == exposure,
                "Source tape exposure differs")
        for cell in cells:
            tag = seed + "-" + cell
            row = rows[tag]
            require(str(row["seed"]) == seed and row["cell"] == cell, "Mislabeled cell " + tag)
            first_weights.add(row["initial_tensor_sha256"])
            match = {"train_starts_sha256": source_commit["ordered_starts_file_sha256"],
                     "development_raw_sha256": source["fresh_role_counts_and_commits"]["development"]["ordered_uint8_rows_sha256"],
                     **fit["pins"]}
            require(row["pins"] == match and row["final_prefix_sha256"] == source_commit["ordered_train_window_stream_sha256"],
                    "Matched source commitment differs for " + tag)
            curve = row["development_curve"]
            require([point["step"] for point in curve] == ages, "Development ages differ")
            for point in curve:
                count_correct(point, labels)
                require(point["training_labels"] == point["step"] * cfg["batch"] * (cfg["story_window_bytes"] - 1),
                        "Development exposure differs")
            base = rows[seed + "-identity"]["train_labels_per_loop_second"]
            rate = row["train_labels_per_loop_second"]
            require(isfinite(rate) and rate > 0, "Invalid measured fit throughput")
            ratio = rate / base
            close(ratio, fit["training_throughput_ratio_to_same_seed_identity"][tag], "Paired speed ratio mismatch")
            train[cell] = {"labels_per_second": rate, "loop_seconds": exposure / rate,
                           "rate_ratio_to_same_seed_identity": ratio, "loop_time_overhead_fraction": 1 / ratio - 1,
                           "peak_allocated_bytes": row["peak"]["allocated_bytes"],
                           "peak_reserved_bytes": row["peak"]["reserved_bytes"]}
            development[cell] = curve
        require(len(first_weights) == 1, "Initial model tensors differed within " + seed)
        init_digests.update(first_weights)
        train_by_seed[seed] = train
        dev_by_seed[seed] = development
    require(len(init_digests) == len(seeds), "Repeated initialization across seeds")
    return rows, train_by_seed, dev_by_seed


def summarize_held(cfg, gate, held, labels):
    cells = cfg["cells"]
    seeds = [str(seed) for seed in cfg["seeds"]]
    absolutes = held["held_absolute_by_fixed_fit"]
    require(set(absolutes) == set(seeds) and all(set(row) == set(cells) for row in absolutes.values()),
            "Held absolutes roster mismatch")
    require(held["bootstrap_resampling_unit"] == "one complete story per held window", "Bootstrap unit changed")
    stored = held["held_fixed_seed_effects"]
    require(set(stored) == set(CONTRASTS), "Held contrasts differ")
    correct = {seed: {cell: count_correct(absolutes[seed][cell], labels) for cell in cells} for seed in seeds}
    results = {}
    for name, terms in CONTRASTS.items():
        stat = stored[name]
        require(set(stat["by_seed"]) == set(seeds), "Contrast seed roster differs")
        by_seed = {seed: sum(weight * absolutes[seed][cell]["nll"] for cell, weight in terms.items())
                   for seed in seeds}
        for seed in seeds:
            close(by_seed[seed], stat["by_seed"][seed], name + " seed effect differs")
        point = mean(by_seed.values())
        close(point, stat["fixed_seed_mean"], name + " fixed-seed mean differs")
        positive = sum(value > 0 for value in by_seed.values())
        require(positive == stat["positive_seed_count"], name + " sign count differs")
        interval = stat["shared_story_bootstrap95_conditional_on_fixed_seeds"]
        require(len(interval) == 2 and all(map(isfinite, interval)) and interval[0] <= interval[1],
                name + " invalid released interval")
        results[name] = {"by_seed": by_seed, "fixed_seed_mean": point, "positive_seed_count": positive,
                         "reported_shared_story_bootstrap95_conditional_on_fixed_seeds": interval}

    primary = results["identity_minus_both"]
    passes_parts = {
        "point_at_least_material_floor": primary["fixed_seed_mean"] >= gate["minimum_positive_nll_gain"],
        "sealed_interval_above_zero": primary["reported_shared_story_bootstrap95_conditional_on_fixed_seeds"][0] > 0,
        "enough_favorable_seed_pairs": primary["positive_seed_count"] >= gate["minimum_positive_seed_count"],
    }
    passed = all(passes_parts.values())
    require(passed == held["primary_material_gate_passed"], "Frozen primary decision differs")
    table = {}
    for cell in cells:
        nll = mean(absolutes[seed][cell]["nll"] for seed in seeds)
        correct_count = sum(correct[seed][cell] for seed in seeds)
        table[cell] = {"mean_nll_nats_per_byte": nll, "pooled_byte_perplexity": exp(nll),
                       "bits_per_byte": nll / log(2), "exact_correct_bytes": correct_count,
                       "labels": labels * len(seeds), "pooled_byte_accuracy": correct_count / (labels * len(seeds))}
    return table, correct, results, {**passes_parts, "pass": passed}


def replay():
    verify_provenance()
    cfg, lock = (read(SOURCE / name) for name in ("SOURCE_TIMING_LOCK.json", "FIT_LOCK.json"))
    source, timing, fit, held = (read(RECEIPTS / name) for name in (
        "source-qualification.json", "generated-timing-admission.json", "fit-release.json", "held-aggregate.json"))
    inputs = {"fit_lock_sha256": PINNED[SOURCE / "FIT_LOCK.json"],
              "source_receipt_sha256": PINNED[RECEIPTS / "source-qualification.json"],
              "timing_receipt_sha256": PINNED[RECEIPTS / "generated-timing-admission.json"]}
    require(held["pins"] == fit["pins"] == inputs, "Held/fit provenance differs")
    require(held["fit_release_sha256"] == PINNED[RECEIPTS / "fit-release.json"], "Fit release digest differs")
    require(held["frozen_primary_gate"] == lock["primary"], "Held primary gate differs")
    labels = cfg["stories_per_panel"] * (cfg["story_window_bytes"] - 1)
    require(held["held_stories"] == cfg["stories_per_panel"] and held["held_labels_per_fit"] == labels,
            "Held source counts differ")
    exposure = cfg["fit_steps"] * cfg["batch"] * (cfg["story_window_bytes"] - 1)
    require(exposure == cfg["fit_label_exposure"], "Exposure arithmetic differs")
    admission = verify_readiness(cfg, lock, source, timing, labels)
    rows, train, dev = verify_fits(cfg, lock, fit, held, source, labels, exposure)
    held_table, correct, effects, gate = summarize_held(cfg, lock["primary"], held, labels)

    train_table = {}
    for cell in cfg["cells"]:
        values = [seed[cell] for seed in train.values()]
        seconds = sum(row["loop_seconds"] for row in values)
        train_table[cell] = {"pooled_labels_per_second": len(values) * exposure / seconds,
                             "mean_loop_seconds": seconds / len(values),
                             "mean_paired_rate_ratio": mean(row["rate_ratio_to_same_seed_identity"] for row in values),
                             "mean_paired_loop_time_overhead_fraction": mean(row["loop_time_overhead_fraction"] for row in values),
                             "max_allocated_bytes": max(row["peak_allocated_bytes"] for row in values),
                             "max_reserved_bytes": max(row["peak_reserved_bytes"] for row in values)}
    return {"study": lock["fit_study"], "fixed_seeds": cfg["seeds"], "cells": cfg["cells"],
            "parameter_count": cfg["model"][-1], "fit_count": len(rows), "verified_checkpoint_commitment_count": fit["checkpoint_files_verified"],
            "training_labels_per_fit": exposure, "development_ages_updates": lock["checkpoints"],
            "development_stories": cfg["stories_per_panel"], "development_labels_per_evaluation": labels,
            "held_scoring_age": held["held_evaluated_only_at_final_age"], "held_stories": held["held_stories"],
            "held_labels_per_fit": labels, "held_by_cell": held_table, "held_exact_correct_counts_by_seed": correct,
            "held_fixed_seed_effects": effects, "primary_gate": gate, "generated_admission": admission,
            "training_by_cell": train_table, "training_by_seed": train, "development_by_seed": dev,
            "story_bootstrap_interval_source": "sealed aggregate, conditional on fits from the three fixed seeds"}


if __name__ == "__main__":
    try:
        print(json.dumps(replay(), indent=2, sort_keys=True, allow_nan=False))
    except (KeyError, ValueError) as error:
        sys.exit(f"E229 verification failed: {error}")
