"""Owner-grade the four registered WikiSQL half-band contrasts after exact parent replay."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "wikisql_edge_bundle"))
import reduce_layer_band as band  # noqa: E402


STUDY = "kam-wikisql-development-flash-half-band-owner-grade-v1"
WORKER_STUDY = "kam-wikisql-development-flash-half-bands-v1"
PROTOCOL_PIN = "92a04c2d8bb2bce3615be4f475785d9250a9320e085df6354e6f26684d26dd0e"
NOMINATION_PIN = "41fd39c9610127383844bf697282f488dddb9868c52affc50ae792da9623eb4a"
HELD_CONFIRMATION_PIN = "2a03ba8b62edc0c967edd1e4e545ba52253b4fab5303b87265acbd5e7ff50fef"
SEEDS, CASES, WORLDS, LAYERS = band.SEEDS, band.CASES, band.WORLDS, band.LAYERS
PARENT = "9-16"
HALVES = ("9-12", "13-16")
STOCK, ALL_CUT, ALL_ROTATION = tuple(band.GLOBAL_ACTIONS)
REFERENCES = (*band.GLOBAL_ACTIONS, *(f"{PARENT}.{name}" for name in band.BAND_ARMS))
ARMS = REFERENCES + tuple(f"{half}.{name}" for half in HALVES for name in band.BAND_ARMS)
DRAWS, DRAW_SEED, TARGET = 20_000, 738211, .20
SOURCE_FIELDS = ("layout_manifest_sha256", "layout_key_sha256", "layout_wire_sha256", "parent_layout_sha256",
                 "gate_sha256", "boundary_sha256", "tokenizer_sha256")
NEW_CHECKS = ("stock_logits_exact", "stock_margins_exact", "archived_global_margins_exact",
              "archived_parent_margins_exact", "all_reference_margins_verified_before_half_arms",
              "same_value_replay_exact", "all_head_flash_only")
OLD_CHECKS = ("stock_logits_exact", "stock_margins_exact", "archived_global_margins_exact",
              "same_value_replay_exact", "all_head_flash_only")


def tape_name(seed):
    return f"half-band-{seed}.private.json"


def old_tape_name(seed):
    return f"layer-band-{seed}.private.json"


def tape_manifest(path, pin):
    band.check_owner_path(path)
    raw = path.read_bytes()
    band.require(band.is_hash(pin) and sha256(raw).hexdigest() == pin, "half-band tape manifest commitment changed")
    entries = {}
    for line in raw.decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](half-band-\d+\.private\.json)", line)
        band.require(match is not None and match[2] not in entries, "invalid or duplicate half-band tape commitment")
        entries[match[2]] = match[1]
    band.require(set(entries) == {tape_name(seed) for seed in SEEDS} and len(set(entries.values())) == len(SEEDS),
                 "the three distinct half-band tapes are required")
    return entries


def authority(args):
    band.require(band.file_pin(args.protocol) == PROTOCOL_PIN, "the frozen half-band prospect changed")
    dev = band.pinned_json(args.development_receipt, NOMINATION_PIN)
    held = band.pinned_json(args.held_band_receipt, HELD_CONFIRMATION_PIN)
    edge_dev = band.pinned_json(args.edge_development_receipt, band.DEVELOPMENT_PIN)
    band.require(dev["study"] == band.STUDY and dev["nominee"] == PARENT and dev["eligible_bands"] == [PARENT]
                 and dev["decision"] == "one_band_nominated" and dev["bands"][PARENT]["gate"]["passes"] is True
                 and dev["sources_paired"] == CASES and tuple(dev["fixed_seeds"]) == SEEDS
                 and dev["protocol_sha256"] == band.PROTOCOL_PIN and dev["public_held_gate_sha256"] == band.HELD_PIN
                 and dev["development_receipt_sha256"] == band.DEVELOPMENT_PIN
                 and dev["audit"]["held_worlds_used_in_selection"] is False
                 and edge_dev["study"] == band.LEGACY_STUDY and tuple(edge_dev["seeds"]) == SEEDS,
                 "authority does not bind the original development nomination and all-layer comparison")
    effects = held["band"]["primary"]
    band.require(held["study"] == "kam-wikisql-held-band-confirmation-owner-grade-v1"
                 and held["decision"] == "held_band_pass" and held["nominee"] == PARENT
                 and held["paired_families"] == CASES and tuple(held["fixed_seeds"]) == SEEDS
                 and held["development_nomination_sha256"] == NOMINATION_PIN
                 and held["prospect_sha256"] == band.PROTOCOL_PIN and held["prior_held_receipt_sha256"] == band.HELD_PIN
                 and held["stock_gate"]["passed"] is True and held["all_layer"]["gate"]["passed"] is True
                 and held["band"]["positive_recovery_over_all_cut"] is True
                 and set(effects) == {"rotated_cut_minus_cut", "retain_minus_rotated_add_back"}
                 and all(row["gate"]["passed"] is True for row in effects.values()),
                 "the independent complete-band confirmation did not authorize the half screen")
    return dev, edge_dev


def admit_layout(args, dev, edge_dev):
    for root in (args.stage, args.archived_band_stage, args.layout_stage):
        band.check_owner_path(root, directory=True)
    entries = tape_manifest(args.tape_manifest, args.tape_manifest_sha256)
    for seed in SEEDS:
        name, old = tape_name(seed), old_tape_name(seed)
        band.require(band.file_pin(args.stage / name, private=True) == entries[name]
                     and band.file_pin(args.archived_band_stage / old, private=True) ==
                         dev["worker_tape_sha256_by_seed"][str(seed)],
                     "new or archived blinded tape failed authentication before opening orientation")
    layout_stage = args.layout_stage
    layout = band.pinned_json(layout_stage / "short.safe.json", dev["layout_manifest_sha256"])
    parent = band.pinned_json(layout_stage / "layout.safe.json", dev["parent_layout_sha256"])
    gate = band.pinned_json(layout_stage / "short_competence.safe.json", dev["gate_sha256"])
    boundary = band.pinned_json(args.boundary_receipt, dev["boundary_sha256"])
    band.require(layout["study"] == band.LAYOUT_STUDY and layout["held_groups"] == parent["held_groups"] == CASES
                 and layout["wire_sha256"] == dev["layout_wire_sha256"] and layout["key_sha256"] == dev["layout_key_sha256"]
                 and layout["parent_layout_sha256"] == dev["parent_layout_sha256"]
                 and layout["tokenizer_sha256"] == dev["tokenizer_sha256"]
                 and all(layout[name] == parent[name] and band.is_hash(layout[name])
                         for name in ("source_receipt_sha256", "source_wire_sha256", "source_key_sha256"))
                 and all(dev[name] == edge_dev[name] for name in band.SOURCE_FIELDS),
                 "half-band source geometry lost its original published owner lineage")
    band.require(gate["protocol"] == "kam-wikisql-compact-flash-v1" and gate["short_oracle_replay_authorized"] is True
                 and gate["layout_manifest_sha256"] == dev["layout_manifest_sha256"]
                 and tuple(gate["seeds"]) == SEEDS and gate["held_pairs"] == CASES,
                 "the original exact development native competence gate is missing")
    band.require(boundary["protocol"] == "kam-wikisql-preoption-boundary-v1"
                 and boundary["layout_manifest_sha256"] == dev["layout_manifest_sha256"]
                 and boundary["tokenizer_sha256"] == dev["tokenizer_sha256"] and boundary["paired_components"] == CASES
                 and boundary["mirrored_option_prefix_exact"] is True and boundary["cuda_model_scoring_performed"] is False,
                 "the historical CPU receiver-boundary receipt changed")
    band.require(band.file_pin(layout_stage / "short.wire.private.json", private=True) == dev["layout_wire_sha256"],
                 "the historical wire differs from the exact development inputs")
    key = band.pinned_json(layout_stage / "short.key.private.json", dev["layout_key_sha256"], private=True)
    rows = key["rows"]
    band.require(key["study"] == band.LAYOUT_STUDY and len(rows) == CASES
                 and len({row["id"] for row in rows}) == len({row["family"] for row in rows}) == CASES,
                 "source orientation does not contain exactly the complete 48-family development role")
    return entries, rows, boundary


def setup_fit(new, old, dev, edge_dev, seed):
    reference = edge_dev["references_sha256_by_seed"][str(seed)]
    identity = {name: dev[name] for name in SOURCE_FIELDS}
    identity.update({"seed": seed, "paired_components": CASES, "worlds_per_case": 3, "mirrors_per_world": 2,
                     "layers": list(LAYERS), "development_receipt_sha256": band.DEVELOPMENT_PIN,
                     "adapter_sha256": reference["adapter_sha256"],
                     "public_held_gate_sha256": band.HELD_PIN,
                     "flash_reference_sha256": reference["flash_reference_sha256"],
                     "legacy_edge_reference_sha256": edge_dev["private_tape_sha256_by_seed"][str(seed)],
                     "source_checkpoint_sha256": dev["worker_source_checkpoint_sha256_by_seed"][str(seed)],
                     "same_value_replay_components": 1, "held_worlds_accessed": False})
    for field in ("adapter_sha256", "source_checkpoint_sha256"):
        band.require(band.is_hash(identity[field]), "historical endpoint or source checkpoint is unbound")
    new_claims = {**identity, "study": WORKER_STUDY, "phase": "full", "protocol_sha256": PROTOCOL_PIN,
                  "development_nomination_sha256": NOMINATION_PIN, "held_confirmation_sha256": HELD_CONFIRMATION_PIN,
                  "parent_band_tape_sha256": dev["worker_tape_sha256_by_seed"][str(seed)], "band_arms": list(ARMS),
                  **dict.fromkeys(NEW_CHECKS, True)}
    old_claims = {**identity, "study": band.WORKER_STUDY, "phase": "full", "protocol_sha256": band.PROTOCOL_PIN,
                  "band_arms": list(band.ARMS),
                  **dict.fromkeys(OLD_CHECKS, True)}
    job = new["job_id"]
    band.require(set(new) == set(new_claims) | {"job_id", "records"}
                 and all(new[key] == value and type(new[key]) is type(value) for key, value in new_claims.items())
                 and isinstance(job, str) and job.isascii() and job.isdecimal() and int(job) > 0
                 and len(new["records"]) == CASES,
                 "half-band tape lost its frozen source, fit, arm or native fidelity identity")
    band.require(all(old[key] == value and type(old[key]) is type(value) for key, value in old_claims.items())
                 and len(old["records"]) == CASES, "archived eight-layer and global control tape changed lineage")
    return job


def collect(new, old, labels, panels, doses, fit):
    geometry = []
    for case, (row, parent, source) in enumerate(zip(new["records"], old["records"], labels, strict=True)):
        width, question, senders, roles, expected = band.source_record(source)
        receivers = row["receivers"]
        band.require(set(row) == {"id", "width", "senders", "receivers", "worlds"}
                     and row["id"] == parent["id"] == source["id"] and row["width"] == parent["width"] == width
                     and row["senders"] == parent["senders"] == senders and type(receivers) is int
                     and 0 < receivers < width - question and receivers == parent["receivers"]
                     and len(row["worlds"]) == len(parent["worlds"]) == 3,
                     "half-band data no longer aligns with the exact archived source and receiver geometry")
        geometry.append((width, senders, receivers))
        for role, world, old_world in zip(roles, row["worlds"], parent["worlds"], strict=True):
            band.require(set(world) == {"margins", "audit"} and set(world["margins"]) == set(world["audit"]) == set(ARMS)
                         and set(REFERENCES) <= set(old_world["margins"]), "missing or unregistered half-band arms")
            sign = 2 * np.asarray(expected[role]) - 1
            where = (fit, case, WORLDS.index(role))
            for arm in ARMS:
                margin = world["margins"][arm]
                words = band.signed_words(margin)
                if arm in REFERENCES:
                    band.require(words == band.signed_words(old_world["margins"][arm]),
                                 "stock, all-layer or parent eight-layer margin words do not match the archived fit")
                panels[arm][where] = sign * margin
                audit = world["audit"][arm]
                band.require(type(audit) is list and len(audit) == len(LAYERS),
                             "half-band worker omitted complete 32-layer schedule and receiver proof")
                for layer, step in enumerate(audit):
                    dose = band.verify_dose(step, band.action_for(arm, layer), receivers)
                    if dose is not None:
                        doses[arm][(*where, layer)] = np.asarray(dose, dtype=np.float64).T
    return geometry


def compare(panels, draws):
    def pairs(left, right):
        return band.contrast(panels, left, right, draws)[0]

    def quartet(which):
        return {name: f"{which}.{name}" for name in band.BAND_ARMS}

    baseline = quartet(PARENT)
    references = {"all_layer_rotated_minus_cut": pairs(ALL_ROTATION, ALL_CUT),
                  "all_layer_stock_minus_cut": pairs(STOCK, ALL_CUT),
                  "parent_rotated_cut_minus_cut": pairs(baseline["rotated_band_cut"], baseline["cut_band"]),
                  "parent_retain_minus_rotated_add_back": pairs(baseline["retain_band"], baseline["rotated_band_add_back"]),
                  "parent_retain_minus_all_cut": pairs(baseline["retain_band"], ALL_CUT),
                  "parent_retain_minus_stock": pairs(baseline["retain_band"], STOCK)}
    results, centered = {}, []
    for half in HALVES:
        arms = quartet(half)
        cut, c = band.contrast(panels, arms["rotated_band_cut"], arms["cut_band"], draws)
        retain, k = band.contrast(panels, arms["retain_band"], arms["rotated_band_add_back"], draws)
        centered.extend((c, k))
        results[half] = {"rotated_cut_minus_cut": cut, "retain_minus_rotated_add_back": retain,
                         "retain_minus_all_cut": pairs(arms["retain_band"], ALL_CUT),
                         "retain_minus_stock": pairs(arms["retain_band"], STOCK),
                         "retain_minus_parent_retain": pairs(arms["retain_band"], baseline["retain_band"]),
                         "stock_minus_half_cut": pairs(STOCK, arms["cut_band"])}
    half_width = float(np.quantile(np.max(np.abs(centered), axis=0), .95))
    eligible = []
    for half, report in results.items():
        gates, effects = {}, []
        for name in ("rotated_cut_minus_cut", "retain_minus_rotated_add_back"):
            primary = report[name]["factual_changed"]
            mean = primary["mean"]
            primary["simultaneous_95_interval"] = [mean - half_width, mean + half_width]
            gates[name] = {"point_at_least_0p20_logits": mean >= TARGET,
                           "simultaneous_lower_positive": mean - half_width > 0,
                           "positive_in_every_fixed_fit": min(primary["mean_by_seed"]) > 0}
            effects.append(mean)
        recover = report["retain_minus_all_cut"]["factual_changed"]["mean"] > 0
        passes = recover and all(all(direction.values()) for direction in gates.values())
        report["gate"] = {**gates, "retain_minus_all_cut_positive": recover, "passed": passes}
        report["nomination_score_minimum_primary_effect"] = min(effects)
        if passes:
            eligible.append(half)
    # The order of HALVES gives the earlier half an exact tie.
    winner = max(eligible, key=lambda half: results[half]["nomination_score_minimum_primary_effect"], default=None)
    return references, results, half_width, eligible, winner


def summarize_dose(doses):
    per_arm = {}
    for arm, data in doses.items():
        active = np.isfinite(data[..., 0])
        per_arm[arm] = {"all_active": band.summarize_dose(data[active]),
                        "by_layer": {str(layer + 1): band.summarize_dose(data[:, :, :, layer][active[:, :, :, layer]])
                                     for layer in LAYERS if band.action_for(arm, layer) != "native"}}
    pairings = {"all_layer_removal": (ALL_ROTATION, ALL_CUT, "rotate_removal")}
    for ro in (PARENT, *HALVES):
        pairings[f"{ro}.removal"] = (f"{ro}.rotated_band_cut", f"{ro}.cut_band", "rotate_removal")
        pairings[f"{ro}.retention_shared_complement"] = (f"{ro}.rotated_band_add_back", f"{ro}.retain_band", "cut")
    cross = {}
    for name, (arm, control, action) in pairings.items():
        layers = [layer for layer in LAYERS if band.action_for(arm, layer) == action]
        a, b = (doses[which][:, :, :, layers, :, 1] for which in (arm, control))
        band.require(np.isfinite(a).all() and np.isfinite(b).all(), "paired issued dose lacks an active layer")
        ratio = np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)
        cross[name] = {"layers_one_based": [layer + 1 for layer in layers], "issued_dose_ratio": band.numeric_summary(ratio),
                       "within_one_percent": int((np.abs(a - b) <= .01 * b).sum()), "mirror_writes": int(a.size)}
    return {"by_arm": per_arm, "cross_arm": cross, "active_cases_never_excluded_by_norm_mismatch": True}


def reduce(args):
    dev, edge_dev = authority(args)
    entries, labels, boundary = admit_layout(args, dev, edge_dev)
    shape = (len(SEEDS), CASES, len(WORLDS))
    panels = {arm: np.empty((*shape, 2)) for arm in ARMS}
    doses = {arm: np.full((*shape, len(LAYERS), 2, len(band.DOSE_FIELDS)), np.nan) for arm in ARMS}
    job_ids = {}
    locations = None
    for fit, seed in enumerate(SEEDS):
        name, old_name = tape_name(seed), old_tape_name(seed)
        new = band.pinned_json(args.stage / name, entries[name], private=True)
        old = band.pinned_json(args.archived_band_stage / old_name,
                               dev["worker_tape_sha256_by_seed"][str(seed)], private=True)
        job_ids[str(seed)] = setup_fit(new, old, dev, edge_dev, seed)
        located = collect(new, old, labels, panels, doses, fit)
        band.require(locations is None or locations == located, "one fit differs from the historical source geometry")
        locations = located
        del new, old
    band.require(len(set(job_ids.values())) == len(SEEDS), "the three fixed fit jobs must be distinct")
    prefixes = [width - suffix for width, _, suffix in locations]
    sender_counts = [senders for _, senders, _ in locations]
    receiver_counts = [suffix for _, _, suffix in locations]
    band.require([min(prefixes), max(prefixes)] == boundary["causal_prefix_length_range"]
                 and [min(receiver_counts), max(receiver_counts)] == boundary["tokens_after_boundary_range"],
                 "one fit differs from the historical causal receiver boundary")
    draws = np.random.Generator(np.random.PCG64(DRAW_SEED)).integers(CASES, size=(DRAWS, CASES))
    references, halves, half_width, eligible, winner = compare(panels, draws)
    return {"study": STUDY, "protocol_sha256": PROTOCOL_PIN, "development_nomination_sha256": NOMINATION_PIN,
            "held_confirmation_sha256": HELD_CONFIRMATION_PIN, "development_edge_receipt_sha256": band.DEVELOPMENT_PIN,
            **{name: dev[name] for name in SOURCE_FIELDS},
            "grader_sha256": band.file_pin(Path(__file__)), "worker_manifest_sha256": args.tape_manifest_sha256,
            "worker_tape_sha256_by_seed": {str(seed): entries[tape_name(seed)] for seed in SEEDS},
            "archived_parent_tape_sha256_by_seed": dev["worker_tape_sha256_by_seed"],
            "jobs_by_seed": job_ids, "paired_families": CASES, "fixed_seeds": SEEDS, "parent_band": PARENT,
            "worlds": WORLDS, "mirrors_per_world": 2, "layers_one_based": tuple(range(1, 33)),
            "geometry": {"sender_token_count_range": [min(sender_counts), max(sender_counts)],
                         "receiver_token_count_range": [min(receiver_counts), max(receiver_counts)]},
            "fidelity": {"all_new_and_archived_tape_hashes_verified_before_owner_orientation": True,
                         "all_seven_archived_reference_margins_reproduced_as_signed_words": True,
                         "exact_schedules_and_unregistered_receiver_words_checked": True,
                         "ordinary_hooked_native_stock_and_same_value_replay_attested": True,
                         "held_worlds_used_in_selection": False},
            "bootstrap": {"paired_family_draws": DRAWS, "seed": DRAW_SEED, "rng": "NumPy PCG64",
                          "unit": "whole family with all three fixed fits", "simultaneous_95_half_width": half_width,
                          "method": "maximum absolute centered deviation over four primary contrasts",
                          "primary_contrasts": [f"{half}.{test}" for half in HALVES for test in
                                                ("rotated_cut_minus_cut", "retain_minus_rotated_add_back")]},
            "scores": {arm: band.score(data, draws) for arm, data in panels.items()}, "references": references,
            "halves": halves, "dose": summarize_dose(doses), "eligible_halves": eligible, "nominee": winner,
            "decision": "one_half_nominated" if winner is not None else "no_half_passed",
            "scope": "development selection only; any nominee needs fresh disjoint confirmation"}


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("stage", "archived-band-stage", "layout-stage", "boundary-receipt", "development-receipt",
                 "held-band-receipt", "protocol", "tape-manifest", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--tape-manifest-sha256", required=True)
    parser.add_argument("--edge-development-receipt", type=Path,
                        default=HERE.parent / "wikisql_edge_bundle/edge-bundle.safe.json")
    args = parser.parse_args()
    band.check_owner_path(args.out.parent, directory=True)
    band.require(not args.out.exists() and not args.out.is_symlink(), "half-band aggregate requires a new output path")
    result = reduce(args)
    with TemporaryDirectory(prefix=".pending-half-band-owner-", dir=args.out.parent) as folder:
        buffered = Path(folder) / args.out.name
        buffered.write_text(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")
        os.link(buffered, args.out)


if __name__ == "__main__":
    main()
