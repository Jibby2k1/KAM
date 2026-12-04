"""Authenticate and grade the frozen three-fact WikiSQL stock reader."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np

import qualify_triad as source


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "wikisql_edge_bundle"))
import reduce_layer_band as band  # noqa: E402


STUDY = "kam-wikisql-three-fact-stock-owner-grade-v1"
WORKER_STUDY = "kam-wikisql-three-fact-stock-worker-v1"
PROTOCOL_PIN = "d89d922efb921535633a0ef27572301e96c8a45ae9628111ae7e32e1d9bcee91"
HANDOFF_PIN = "ad5580c6439a00cdd72f7e376060f613b3ad8dc756fec1f1ab6eb1cd8a7e04c0"
SOURCE_CAPACITY_PIN = "85f98c3439327c9b97dfcc8ec55f4d66c25475814bcd4d62cc145e855de4d0fd"
QUALIFIER_PIN = "faa427faa4514cbcb00e247414ff2c7b8ae4393c46b9cf6e3b474829f135eff8"
RESERVATION_PIN = "ea76826ef78b953a8727cdd8139645dfb79ab5d42391fc615666fae9b8f73477"
DEVELOPMENT_PIN = "41fd39c9610127383844bf697282f488dddb9868c52affc50ae792da9623eb4a"
TOKENIZER_PIN = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
SEEDS, CASES = (731201, 731211, 731221), 48
CHOICES = (32, 33, 34)
LETTERS = ("A", "B", "C")
ROLES = tuple(source.ROLES)
ORDERS = source.ORDERS
CANARY_SEED, DRAWS, DRAW_SEED = SEEDS[0], 20_000, 805927
MIN_ALL_FITS = 20
NATIVE_FLAGS = {"native_projection_exact": True, "full_flash_unchanged": True,
                "finite_score_words": True, "owner_orientation_opened": False}


def tape_name(seed):
    return f"triad-stock-{seed}.private.json"


def read_manifest(path, pin):
    source.reserve.owner_path(path)
    raw = path.read_bytes()
    band.require(band.is_hash(pin) and sha256(raw).hexdigest() == pin, "the triad-stock tape manifest changed")
    required = {tape_name(seed) for seed in SEEDS}
    entries = {}
    for line in raw.decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        band.require(match is not None and match[2] in required and match[2] not in entries,
                     "malformed, repeated or unapproved triad-stock tape commitment")
        entries[match[2]] = match[1]
    band.require(set(entries) == required and len(set(entries.values())) == len(required),
                 "all three distinct triad-stock fit tapes are required")
    return entries


def fit_authority(args):
    band.require(band.file_pin(args.protocol) == PROTOCOL_PIN, "the exact frozen triad stock protocol is required")
    band.require(band.file_pin(Path(source.__file__)) == QUALIFIER_PIN, "the original triad source authenticator changed")
    development = band.pinned_json(args.development_receipt, DEVELOPMENT_PIN)
    edge = band.pinned_json(args.edge_development_receipt, band.DEVELOPMENT_PIN)
    band.require(development["study"] == band.STUDY and development["nominee"] == "9-16"
                 and development["decision"] == "one_band_nominated" and development["eligible_bands"] == ["9-16"]
                 and development["development_receipt_sha256"] == band.DEVELOPMENT_PIN
                 and development["tokenizer_sha256"] == TOKENIZER_PIN and tuple(development["fixed_seeds"]) == SEEDS
                 and edge["study"] == band.LEGACY_STUDY and tuple(edge["seeds"]) == SEEDS,
                 "triad reader does not bind the prior three fixed native fits and tokenizer")
    endpoints = {seed: {"adapter_sha256": edge["references_sha256_by_seed"][str(seed)]["adapter_sha256"],
                        "source_checkpoint_sha256": development["worker_source_checkpoint_sha256_by_seed"][str(seed)]}
                 for seed in SEEDS}
    band.require(all(band.is_hash(pin) for fit in endpoints.values() for pin in fit.values()),
                 "missing exact adapter or checkpoint fingerprint for a triad fit")
    return endpoints


def expected_worker(seed, manifest, fit, phase, cases):
    files = manifest["files_sha256"]
    return {"study": WORKER_STUDY, "phase": phase, "seed": seed, "array_index": SEEDS.index(seed),
            "paired_components": cases, "worlds_per_case": len(ROLES), "orders_per_world": len(ORDERS),
            "choices_per_order": len(CHOICES), "choice_token_ids": list(CHOICES),
            "stock_protocol_sha256": PROTOCOL_PIN, "handoff_sha256": HANDOFF_PIN,
            "source_qualification_sha256": SOURCE_CAPACITY_PIN, "reservation_manifest_sha256": RESERVATION_PIN,
            "source_protocol_sha256": manifest["source_protocol_sha256"], "wire_sha256": files[source.WORKER_WIRE],
            "geometry_sha256": files[source.WORKER_GEOMETRY], "owner_orientation_sha256": files[source.OWNER_ORIENTATION],
            "development_receipt_sha256": DEVELOPMENT_PIN, "edge_development_receipt_sha256": band.DEVELOPMENT_PIN,
            "tokenizer_sha256": TOKENIZER_PIN, **fit, **NATIVE_FLAGS}


def worker_identity(payload, expected, extras):
    band.require(set(payload) == {*expected, *extras, "job_id"}
                 and all(payload.get(name) == value and type(payload[name]) is type(value) for name, value in expected.items()),
                 "the triad worker changed its fixed source, reader, exact native flags or array identity")
    job = payload["job_id"]
    band.require(type(job) is str and re.fullmatch(r"[1-9][0-9]*", job) is not None,
                 "triad worker requires an authenticated Slurm task job ID")
    return job


def authenticate_canary(args, manifest, cases, fit):
    canary = band.pinned_json(args.canary, args.canary_sha256)
    expected = expected_worker(CANARY_SEED, manifest, fit, "canary", 2)
    job = worker_identity(canary, expected, {"canary_widths", "repeated_stock_words_exact", "repeated_score_word_count"})
    expected_widths = [min(row["width"] for row in cases), max(row["width"] for row in cases)]
    band.require(expected_widths[0] < expected_widths[1] and canary["canary_widths"] == expected_widths
                 and all(type(width) is int for width in canary["canary_widths"])
                 and canary["repeated_stock_words_exact"] is True and type(canary["repeated_score_word_count"]) is int
                 and canary["repeated_score_word_count"] == 2 * len(ROLES) * len(ORDERS) * len(CHOICES),
                 "triad preflight did not verify repeated finite score words at both native width extremes")
    return {"job_id": job, "seed": CANARY_SEED, "widths": expected_widths,
            "repeated_score_word_count": canary["repeated_score_word_count"], "repeated_stock_words_exact": True}


def finite_row(scores):
    band.require(type(scores) is list and len(scores) == len(ROLES)
                 and all(type(world) is list and len(world) == len(ORDERS) for world in scores)
                 and all(type(order) is list and len(order) == len(CHOICES) for world in scores for order in world)
                 and all(type(logit) in (float, int) and math.isfinite(logit) for world in scores for order in world for logit in order),
                 "triad stock is missing a finite genuine A, B or C score in a registered world/order")
    native = np.asarray(scores, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        words = native.astype(np.float32).astype(np.float64)
    band.require(np.array_equal(native, words) and np.array_equal(np.signbit(native), np.signbit(words)),
                 "a raw triad score did not preserve its exact float32 word")
    return native


def collect_tape(tape, expected, cases, scores):
    job = worker_identity(tape, expected, {"records"})
    band.require(type(tape["records"]) is list and len(tape["records"]) == CASES,
                 "triad stock requires the whole frozen family roster")
    for index, (row, case) in enumerate(zip(tape["records"], cases, strict=True)):
        band.require(set(row) == {"id", "width", "scores"} and row["id"] == case["id"]
                     and type(row["width"]) is int and row["width"] == case["width"],
                     "triad tape changed family order, width, or blind record schema")
        scores[index] = finite_row(row["scores"])
    return job


def orient_scores(logits, labels):
    """Resolve role and option-order axes without returning answer values."""
    aligned = np.empty_like(logits)
    for index, row in enumerate(labels):
        roles = [world["role"] for world in row["worlds"]]
        worlds = [roles.index(role) for role in ROLES]
        order_index = {tuple(order): index for index, order in enumerate(row["option_orders"])}
        orders = [order_index[order] for order in ORDERS]
        aligned[index] = np.take(np.take(logits[index], worlds, axis=1), orders, axis=2)
    gold_slots = np.array([[order.index(source.ROLES[role]) for order in ORDERS] for role in ROLES])
    gold = np.take_along_axis(aligned, gold_slots[None, None, :, :, None], axis=-1)[..., 0]
    rival = np.where(np.arange(len(CHOICES)) == gold_slots[:, :, None], -np.inf, aligned).max(axis=-1)
    return gold - rival, gold_slots


def interval(samples):
    return np.quantile(samples, [.025, .975]).tolist()


def estimate(values, draws):
    family = values.mean(axis=1)
    return {"mean": float(family.mean()), "paired_95_interval": interval(family[draws].mean(axis=1)),
            "mean_by_seed": {str(seed): float(value) for seed, value in zip(SEEDS, values.mean(axis=0), strict=True)}}


def count(indicator):
    per_fit = indicator.reshape(len(indicator), len(SEEDS), -1)
    totals = per_fit.sum(axis=(0, 2))
    return {"correct": int(totals.sum()), "denominator": int(indicator.size),
            "correct_by_seed": {str(seed): int(total) for seed, total in zip(SEEDS, totals, strict=True)},
            "denominator_per_seed": int(indicator.size // len(SEEDS))}


def accuracy(indicator, draws):
    values = indicator.reshape(len(indicator), len(SEEDS), -1).mean(axis=-1)
    return count(indicator) | estimate(values, draws)


def views(margins, draws):
    geometry = margins.reshape(len(margins), len(SEEDS), -1)
    return {"accuracy": accuracy(geometry > 0, draws), "mean_gold_margin": estimate(geometry.mean(axis=-1), draws),
            "ties_at_gold_vs_best_rival": int((geometry == 0).sum())}


def summarize(margins, gold_slots):
    n = len(margins)
    band.require(margins.shape == (n, len(SEEDS), len(ROLES), len(ORDERS)) and np.isfinite(margins).all(),
                 "every genuine and same-answer margin must be finite on the complete stock panel")
    draws = np.random.Generator(np.random.PCG64(DRAW_SEED)).integers(n, size=(DRAWS, n))
    strict = (margins > 0).all(axis=-1)
    joint = strict[:, :, :3].all(axis=-1)
    all_fits = joint.all(axis=-1)
    statuses = {role: {"strict_all_six_orders": accuracy(strict[:, :, i], draws),
                       **views(margins[:, :, i], draws),
                       "by_option_order": {str(o): views(margins[:, :, i, j], draws) for j, o in enumerate(ORDERS)},
                       "by_gold_option_word": {letter: views(margins[:, :, i, gold_slots[i] == label], draws)
                                                for label, letter in enumerate(LETTERS)}}
                for i, role in enumerate(ROLES)}
    joint_score = accuracy(joint, draws)
    thresholds = {"pooled_joint_at_least_60_percent": 100 * joint_score["correct"] >= 60 * joint_score["denominator"],
                  "joint_each_fit_at_least_50_percent": all(2 * total >= joint_score["denominator_per_seed"]
                                                           for total in joint_score["correct_by_seed"].values()),
                  "joint_all_three_fits_at_least_20_families": int(all_fits.sum()) >= MIN_ALL_FITS}
    for role in ROLES[:3]:
        row = statuses[role]["strict_all_six_orders"]
        thresholds[f"{role}_pooled_strict_at_least_60_percent"] = 100 * row["correct"] >= 60 * row["denominator"]
    control_before, control_after = strict[:, :, 0], strict[:, :, 3]
    before_margin, after_margin = [margins[:, :, i].mean(axis=-1) for i in (0, 3)]
    return {"paired_families": n, "fixed_seeds": list(SEEDS), "world_roles": list(ROLES), "orders_per_world": len(ORDERS),
            "scores": {"worlds": statuses, "genuine_worlds_joint": {
                "strict_all_three_worlds_all_six_orders": joint_score,
                "mean_gold_margin": estimate(margins[:, :, :3].mean(axis=(2, 3)), draws),
                "families_jointly_correct_in_all_three_fits": {"correct": int(all_fits.sum()), "denominator": n,
                    "rate": float(all_fits.mean()), "paired_95_interval": interval(all_fits[draws].mean(axis=1))}}},
            "same_answer_control": {"comparison": "late same-answer world minus native old-answer world",
                "strict_all_orders_change": estimate(control_after.astype(np.int8) - control_before, draws),
                "mean_gold_margin_change": estimate(after_margin - before_margin, draws),
                "strict_transitions": {"both_correct": count(control_before & control_after),
                    "old_answer_only": count(control_before & ~control_after), "late_control_only": count(~control_before & control_after),
                    "neither_correct": count(~control_before & ~control_after)}},
            "stock_competence": {**thresholds, "passed": all(thresholds.values())},
            "decision": "triad_stock_competence_pass" if all(thresholds.values()) else "triad_stock_competence_miss",
            "bootstrap": {"paired_whole_family_draws": DRAWS, "seed": DRAW_SEED, "rng": "NumPy PCG64",
                          "interval": "pointwise percentile 95%", "fits_fixed": True, "shared_draws": True},
            "option_order_encoding": {"slots": list(LETTERS), "answer_value_indices": list(ROLES[:3]),
                                      "order_key_meaning": "value indices occupying A, B and C, respectively"}}


def reduce(args):
    fits = fit_authority(args)
    source.reserve.owner_path(args.stage, directory=True)
    source_pins = {"reservation_manifest_sha256": RESERVATION_PIN, "expected": CASES}
    manifest = source.admit_handoff(args.handoff, HANDOFF_PIN, **source_pins)
    band.require(manifest["source_qualification_sha256"] == SOURCE_CAPACITY_PIN,
                 "the source capacity receipt differs from the frozen admitted triad cohort")
    receipt = source.reserve.read_pinned(args.handoff / source.QUALIFICATION, SOURCE_CAPACITY_PIN)
    band.require(receipt["tokenizer_sha256"] == TOKENIZER_PIN, "the source tokenizer differs from the frozen reader tokenizer")
    cases = source.load_worker(args.handoff, HANDOFF_PIN, **source_pins)
    canary = authenticate_canary(args, manifest, cases, fits[CANARY_SEED])
    entries = read_manifest(args.tape_manifest, args.tape_manifest_sha256)
    authentic = {seed: band.pinned_json(args.stage / tape_name(seed), entries[tape_name(seed)], private=True) for seed in SEEDS}
    scores = np.empty((CASES, len(SEEDS), len(ROLES), len(ORDERS), len(CHOICES)), dtype=np.float64)
    jobs = {}
    for i, seed in enumerate(SEEDS):
        expected = expected_worker(seed, manifest, fits[seed], "stock_only", CASES)
        jobs[str(seed)] = collect_tape(authentic.pop(seed), expected, cases, scores[:, i])
    band.require(len({*jobs.values(), canary["job_id"]}) == len(SEEDS) + 1,
                 "the preflight and all three fixed stock fits require distinct Slurm task IDs")
    band.require(args.job_ids is None or tuple(args.job_ids) == tuple(jobs.values()),
                 "triad stock workers differ from the externally expected Slurm task IDs")

    labels = source.load_owner(args.handoff, HANDOFF_PIN, [row["id"] for row in cases], **source_pins)
    margins, gold_slots = orient_scores(scores, labels)
    result = summarize(margins, gold_slots)
    return {"study": STUDY, **result, "stock_protocol_sha256": PROTOCOL_PIN, "handoff_sha256": HANDOFF_PIN,
            "source_qualification_sha256": SOURCE_CAPACITY_PIN, "reservation_manifest_sha256": RESERVATION_PIN,
            "source_protocol_sha256": manifest["source_protocol_sha256"], "source_file_sha256": manifest["files_sha256"],
            "qualifier_sha256": QUALIFIER_PIN,
            "development_receipt_sha256": DEVELOPMENT_PIN, "edge_development_receipt_sha256": band.DEVELOPMENT_PIN,
            "tokenizer_sha256": TOKENIZER_PIN, "choice_token_ids": list(CHOICES), "fit_identity": fits,
            "canary_sha256": args.canary_sha256, "canary": canary, "tape_manifest_sha256": args.tape_manifest_sha256,
            "tape_sha256_by_seed": {str(seed): entries[tape_name(seed)] for seed in SEEDS}, "job_ids_by_seed": jobs,
            "job_ids_matched_external_roster": args.job_ids is not None,
            "all_three_tapes_authenticated_before_owner_orientation": True,
            "scope": "unchanged native full Flash stock competence only",
            "grader_sha256": band.file_pin(Path(__file__))}


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("handoff", "stage", "protocol", "development-receipt", "edge-development-receipt", "canary", "tape-manifest", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("canary", "tape-manifest"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--job-ids", nargs=len(SEEDS), help="exact Slurm task job IDs in 731201/731211/731221 order")
    args = parser.parse_args()
    source.reserve.owner_path(args.out.parent, directory=True)
    band.require(not args.out.exists() and not args.out.is_symlink(), "the triad aggregate requires a fresh owner output")
    result = reduce(args)
    with TemporaryDirectory(prefix=".pending-triad-stock-grade-", dir=args.out.parent) as temporary:
        ready = Path(temporary) / args.out.name
        source.reserve.write_private(ready, result)
        os.link(ready, args.out)


if __name__ == "__main__":
    main()
