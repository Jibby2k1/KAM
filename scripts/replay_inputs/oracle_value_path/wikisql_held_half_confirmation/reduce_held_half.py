"""Owner-side grading for the independent WikiSQL blocks 9–12 confirmation."""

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
sys.path.insert(0, str(HERE.parent / "wikisql_held_band_confirmation"))
import reduce_confirmation as prior  # noqa: E402


band = prior.band
STUDY = "kam-wikisql-held-half-confirmation-owner-grade-v1"
WORKER_STUDY = "kam-wikisql-held-half-confirmation-worker-v1"
PROTOCOL_PIN = "b544ee0dd5db0ff87fba6ddb0aef952dd6eaf94876e59ba9850cd07183abceef"
HALF_DEVELOPMENT_PIN = "672a59d6af94e4d9873ca368ac7fd8a59c7a7ed4844a7de78fa7520dc9bc88f5"
HELD_PARENT_PIN = "2a03ba8b62edc0c967edd1e4e545ba52253b4fab5303b87265acbd5e7ff50fef"
SECOND_CAPACITY_PIN = "5a8fb26b1f23d609ad71844f9c9309be03f7c61ef97d98108e0b837f6fd5bec4"
HALF_SCREEN_PROTOCOL_PIN = "92a04c2d8bb2bce3615be4f475785d9250a9320e085df6354e6f26684d26dd0e"
NOMINEE, PARENT = "9-12", prior.NOMINEE
SEEDS, CASES, WORLDS, LAYERS = prior.SEEDS, prior.CASES, prior.WORLDS, prior.LAYERS
STOCK, ALL_CUT, ALL_ROTATED = prior.STOCK, prior.ALL_CUT, prior.ALL_ROTATED
STOCK_PHASE, ALL_LAYER_PHASE, PARENT_PHASE, HALF_PHASE = "stock", "all_layer", "parent_band", "nominated_half"
DRAWS, DRAW_SEED = 20_000, 738223
PAGE_FIELDS = prior.PAGE_FIELDS | {"half_development_receipt_sha256", "held_parent_confirmation_sha256", "parent_band"}


def local_arms(interval):
    return tuple(f"{interval}.{arm}" for arm in ("cut_band", "rotated_band_cut", "retain_band", "rotated_band_add_back"))


PHASE_ARMS = {STOCK_PHASE: (STOCK,), ALL_LAYER_PHASE: (ALL_CUT, ALL_ROTATED),
              PARENT_PHASE: local_arms(PARENT), HALF_PHASE: local_arms(NOMINEE)}
PREDECESSOR = dict(zip(PHASE_ARMS, (None, STOCK_PHASE, ALL_LAYER_PHASE, PARENT_PHASE), strict=True))


def near_reference(gap, admitted):
    flags = {"margin_lower_exceeds_minus_0p20": gap["factual_changed"]["paired_95_interval"][0] > prior.NEAR_STOCK_MARGIN,
             "strict_accuracy_lower_exceeds_minus_5_points":
                 gap["strict_both_worlds_both_orders_change"]["paired_95_interval"][0] > prior.NEAR_STOCK_ACCURACY}
    return {**flags, "both_lower_bounds_passed": all(flags.values()), "claim_authorized": admitted and all(flags.values())}


def local_gate(panels, interval, draws):
    cut, cut_rotation, retain, retain_rotation = local_arms(interval)
    cut_effect, cut_centered = band.contrast(panels, cut_rotation, cut, draws)
    retain_effect, retain_centered = band.contrast(panels, retain, retain_rotation, draws)
    contrasts = {"rotated_cut_minus_cut": cut_effect, "retain_minus_rotated_add_back": retain_effect}
    half_width = float(np.quantile(np.maximum(np.abs(cut_centered), np.abs(retain_centered)), .95))
    for row in contrasts.values():
        effect = row["factual_changed"]
        mean = effect["mean"]
        effect["simultaneous_95_interval"] = [mean - half_width, mean + half_width]
        row["gate"] = prior.direction_gate(effect, "simultaneous_95_interval")
    recovery = band.contrast(panels, retain, ALL_CUT, draws)[0]
    positive_recovery = recovery["factual_changed"]["mean"] > 0
    admitted = all(row["gate"]["passed"] for row in contrasts.values()) and positive_recovery
    stock_gap = band.contrast(panels, retain, STOCK, draws)[0]
    return {"interval": interval, "primary": contrasts, "simultaneous_95_half_width": half_width,
            "stock_minus_band_cut": band.contrast(panels, STOCK, cut, draws)[0], "retain_minus_all_cut": recovery,
            "positive_recovery_over_all_cut": positive_recovery, "passed": admitted,
            "retain_minus_stock": stock_gap, "near_stock": near_reference(stock_gap, admitted)}


def summarize_phases(load_page, pairs, provenance):
    """Read phase bodies in gate order, with one common resample of families."""
    draws = np.random.Generator(np.random.PCG64(DRAW_SEED)).integers(pairs, size=(DRAWS, pairs))
    opened, panels, scores, dose = [], {}, {}, {}

    def read(phase):
        values, dose[phase] = load_page(phase)
        band.require(set(values) == set(PHASE_ARMS[phase]) and all(
            data.shape == (len(SEEDS), pairs, len(WORLDS), 2) and np.isfinite(data).all() for data in values.values()),
            "an opened phase lost one of its registered full panels")
        panels.update(values)
        scores.update({arm: band.score(data, draws) for arm, data in values.items()})
        opened.append(phase)

    result = {"study": STUDY, **provenance, "nominee": NOMINEE, "parent_band_interval": PARENT, "paired_families": pairs,
              "fixed_seeds": SEEDS, "worlds": WORLDS, "mirrors_per_world": 2, "scores": scores, "dose": dose,
              "opened_phases": opened,
              "native_fidelity": {"unhooked_and_hooked_stock_logits_exact": True,
                                  "unhooked_and_hooked_stock_margins_exact": True,
                                  "same_value_replay_exact_first_case_all_worlds": True,
                                  "exact_once_layer_schedule_checked_on_opened_pages": True},
              "bootstrap": {"paired_whole_family_draws": DRAWS, "seed": DRAW_SEED, "rng": "NumPy PCG64",
                            "training_seeds": "three fixed fits", "all_layer_interval": "paired pointwise percentile 95%",
                            "band_intervals": "95th percentile maximum absolute centered deviation within each two-contrast band",
                            "retention_reference_intervals": "paired pointwise percentile 95%"}}
    read(STOCK_PHASE)
    result["stock_gate"] = prior.stock_gate(scores[STOCK])
    if not result["stock_gate"]["passed"]:
        return result | {"decision": "stop_held_stock_competence"}

    read(ALL_LAYER_PHASE)
    all_layer = band.contrast(panels, ALL_ROTATED, ALL_CUT, draws)[0]
    result["all_layer"] = {"rotated_minus_cut": all_layer, "stock_minus_cut": band.contrast(panels, STOCK, ALL_CUT, draws)[0],
                           "gate": prior.direction_gate(all_layer["factual_changed"], "paired_95_interval")}
    if not result["all_layer"]["gate"]["passed"]:
        return result | {"decision": "stop_held_all_layer_control"}

    read(PARENT_PHASE)
    result["parent_band"] = local_gate(panels, PARENT, draws)
    if not result["parent_band"]["passed"]:
        return result | {"decision": "stop_held_parent_band_control"}

    read(HALF_PHASE)
    half = local_gate(panels, NOMINEE, draws)
    parent_gap = band.contrast(panels, local_arms(NOMINEE)[2], local_arms(PARENT)[2], draws)[0]
    half["retain_minus_parent_retain"] = parent_gap
    half["near_parent_retain"] = near_reference(parent_gap, half["passed"])
    result["half_band"] = half
    return result | {"decision": "held_half_band_pass" if half["passed"] else "held_half_band_miss"}


def page_name(seed, phase):
    return f"held-half-{seed}/{phase.replace('_', '-')}.private.json"


def read_page_manifest(path, pin):
    band.check_owner_path(path)
    raw = path.read_bytes()
    band.require(band.is_hash(pin) and sha256(raw).hexdigest() == pin, "held-half page-manifest hash changed")
    required = {page_name(seed, phase) for seed in SEEDS for phase in PHASE_ARMS}
    entries = {}
    for line in raw.decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        band.require(match is not None and match[2] in required and match[2] not in entries,
                     "held-half page commitments contain a malformed, unapproved or duplicate entry")
        entries[match[2]] = match[1]
    band.require(set(entries) == required and len(set(entries.values())) == len(required),
                 "all twelve distinct held-half score pages are required")
    return entries


def authenticate_page_bytes(stage, entries):
    band.check_owner_path(stage, directory=True)
    for seed in SEEDS:
        band.check_owner_path(stage / f"held-half-{seed}", directory=True)
        for phase in PHASE_ARMS:
            name = page_name(seed, phase)
            band.require(band.file_pin(stage / name, private=True) == entries[name],
                         "a blind held-half score page changed before owner orientation")


def nomination_authority(args):
    band.require(args.protocol_sha256 == PROTOCOL_PIN and band.file_pin(args.protocol) == PROTOCOL_PIN,
                 "the exact preregistered held-half protocol is required")
    dev = band.pinned_json(args.nomination_receipt, prior.SELECTOR_PIN)
    half = band.pinned_json(args.half_development_receipt, HALF_DEVELOPMENT_PIN)
    held = band.pinned_json(args.held_parent_confirmation, HELD_PARENT_PIN)
    source_checkpoints = {str(seed): source for seed, (_, source) in prior.FITS.items()}
    band.require(dev["study"] == band.STUDY and dev["nominee"] == PARENT and dev["decision"] == "one_band_nominated"
                 and dev["eligible_bands"] == [PARENT] and dev["bands"][PARENT]["gate"]["passes"] is True
                 and dev["sources_paired"] == CASES and tuple(dev["fixed_seeds"]) == SEEDS
                 and dev["protocol_sha256"] == prior.PROSPECT_PIN and dev["public_held_gate_sha256"] == prior.PRIOR_HELD_PIN
                 and dev["development_receipt_sha256"] == prior.DEVELOPMENT_ALL_LAYER_PIN
                 and dev["worker_source_checkpoint_sha256_by_seed"] == source_checkpoints
                 and dev["audit"]["held_worlds_used_in_selection"] is False,
                 "the parent nomination and its original native fit authority did not match")
    band.require(held["study"] == prior.STUDY and held["decision"] == "held_band_pass" and held["nominee"] == PARENT
                 and held["paired_families"] == CASES and tuple(held["fixed_seeds"]) == SEEDS
                 and held["development_nomination_sha256"] == prior.SELECTOR_PIN
                 and held["all_nine_blinded_pages_authenticated_before_owner_orientation"] is True
                 and held["stock_gate"]["passed"] is True and held["all_layer"]["gate"]["passed"] is True
                 and held["band"]["positive_recovery_over_all_cut"] is True
                 and all(row["gate"]["passed"] is True for row in held["band"]["primary"].values()),
                 "the original independent parent-band confirmation did not authorize this half trial")
    band.require(half["study"] == "kam-wikisql-development-flash-half-band-owner-grade-v1"
                 and half["protocol_sha256"] == HALF_SCREEN_PROTOCOL_PIN
                 and half["development_nomination_sha256"] == prior.SELECTOR_PIN and half["held_confirmation_sha256"] == HELD_PARENT_PIN
                 and half["parent_band"] == PARENT and half["decision"] == "one_half_nominated" and half["nominee"] == NOMINEE
                 and half["eligible_halves"] == [NOMINEE] and half["paired_families"] == CASES
                 and tuple(half["fixed_seeds"]) == SEEDS and half["halves"][NOMINEE]["gate"]["passed"] is True
                 and half["fidelity"]["held_worlds_used_in_selection"] is False,
                 "the exact original development screen did not nominate only blocks 9–12")


def expected_page_identity(manifest, args, seed):
    identity = prior.expected_page_identity(manifest, args, seed)
    return identity | {"protocol_sha256": PROTOCOL_PIN, "nominee": [9, 12], "parent_band": [9, 16],
                       "half_development_receipt_sha256": HALF_DEVELOPMENT_PIN, "held_parent_confirmation_sha256": HELD_PARENT_PIN}


def collect_page(page, phase, identity, predecessor, jobs, fit, cases, orientation, panels, doses):
    seed, job = identity["seed"], page["job_id"]
    band.require(set(page) == PAGE_FIELDS and page["study"] == WORKER_STUDY and page["phase"] == phase
                 and page["prior_page_sha256"] == predecessor
                 and all(page[name] == value and type(page[name]) is type(value) for name, value in identity.items())
                 and type(job) is str and re.fullmatch(r"[1-9][0-9]*", job) is not None
                 and type(page["records"]) is list and len(page["records"]) == CASES,
                 "an opened page has invalid source, fit, phase, predecessor or native fidelity")
    band.require(jobs.setdefault(seed, job) == job and len(set(jobs.values())) == len(jobs),
                 "opened pages must preserve three distinct fixed fit jobs across phases")
    arms = PHASE_ARMS[phase]
    for index, (case, key, row) in enumerate(zip(cases, orientation, page["records"], strict=True)):
        receivers = case["width"] - case["receiver"]
        band.require(set(row) == {"id", "width", "worlds"} and row["id"] == case["id"]
                     and type(row["width"]) is int and row["width"] == case["width"]
                     and type(row["worlds"]) is list and len(row["worlds"]) == len(WORLDS),
                     "an opened page changed blind family order, width or world roster")
        for world, (world_index, signs) in zip(row["worlds"], key, strict=True):
            band.require(set(world) == {"margins", "audit"} and set(world["margins"]) == set(world["audit"]) == set(arms),
                         "an opened page lacked required arms or introduced unapproved outcomes")
            where = (fit, index, world_index)
            for arm in arms:
                panels[arm][where] = np.asarray(band.finite_pair(world["margins"][arm])) * signs
                trace = world["audit"][arm]
                band.require(type(trace) is list and len(trace) == len(LAYERS), "an opened arm changed its exact layer schedule")
                for layer, item in enumerate(trace):
                    measured = band.verify_dose(item, band.action_for(arm, layer), receivers)
                    if measured is not None:
                        doses[arm][(*where, layer)] = np.asarray(measured, dtype=np.float64).T


def dose_report(doses, phase):
    if phase in (STOCK_PHASE, ALL_LAYER_PHASE):
        prior_phase = prior.STOCK_PHASE if phase == STOCK_PHASE else prior.ALL_LAYER_PHASE
        return prior.phase_dose(doses, prior_phase)
    cut, rotation, retain, add_back = PHASE_ARMS[phase]
    # The previous reducer's audited schedule and aggregation apply to either
    # band when its registered arm keys and controlled layer range agree.
    aggregate = {}
    for arm, data in doses.items():
        active = np.isfinite(data[..., 0])
        aggregate[arm] = {"all_active": band.summarize_dose(data[active]),
                          "by_layer": {str(layer + 1): band.summarize_dose(data[:, :, :, layer][active[:, :, :, layer]])
                                       for layer in LAYERS if band.action_for(arm, layer) != "native"}}
    cross = {}
    for first, second, action in ((rotation, cut, "rotate_removal"), (add_back, retain, "cut")):
        layers = [layer for layer in LAYERS if band.action_for(first, layer) == action]
        left, right = (doses[arm][:, :, :, layers, :, 1] for arm in (first, second))
        band.require(np.isfinite(left).all() and np.isfinite(right).all(), "the paired band doses lost registered active rows")
        ratios = np.divide(left, right, out=np.full(left.shape, np.nan), where=right > 0)
        cross[f"{first}_vs_{second}"] = {"layers_one_based": [layer + 1 for layer in layers],
                                        "issued_norm_ratio": band.numeric_summary(ratios),
                                        "within_one_percent": int((np.abs(left - right) <= .01 * right).sum()),
                                        "mirror_writes": int(left.size)}
    return {"by_arm": aggregate, "cross_arm": cross, "kept_all_families_regardless_of_local_dose": True}


def reducer(args):
    import half_confirmation_source as source

    nomination_authority(args)
    source_pins = {"protocol_sha256": PROTOCOL_PIN, "prefix_manifest_sha256": args.prefix_manifest_sha256}
    manifest = source.admit_handoff(args.handoff, args.handoff_sha256, **source_pins)
    band.require(manifest["second_capacity_sha256"] == SECOND_CAPACITY_PIN and band.is_hash(manifest["pool_partition_sha256"])
                 and manifest["development_receipt_sha256"] == prior.SELECTOR_PIN
                 and manifest["half_development_receipt_sha256"] == HALF_DEVELOPMENT_PIN
                 and manifest["held_parent_confirmation_sha256"] == HELD_PARENT_PIN
                 and manifest["parent_band"] == PARENT and manifest["nominee"] == NOMINEE,
                 "the source handoff lost a required prior capacity, cohort partition or band authority")
    cases = source.load_worker(args.handoff, args.handoff_sha256, **source_pins)
    entries = read_page_manifest(args.page_manifest, args.page_manifest_sha256)
    authenticate_page_bytes(args.stage, entries)
    orientation = source.load_owner(args.handoff, args.handoff_sha256, [case["id"] for case in cases], **source_pins)
    orientation = prior.validate_orientation(cases, orientation)
    jobs, phase_shape = {}, (len(SEEDS), CASES, len(WORLDS))

    def load_page(phase):
        arms = PHASE_ARMS[phase]
        panels = {arm: np.empty((*phase_shape, 2)) for arm in arms}
        doses = {arm: np.full((*phase_shape, len(LAYERS), 2, len(band.DOSE_FIELDS)), np.nan) for arm in arms}
        for fit, seed in enumerate(SEEDS):
            name, predecessor = page_name(seed, phase), PREDECESSOR[phase]
            page = band.pinned_json(args.stage / name, entries[name], private=True)
            collect_page(page, phase, expected_page_identity(manifest, args, seed),
                         entries[page_name(seed, predecessor)] if predecessor else None,
                         jobs, fit, cases, orientation, panels, doses)
        if args.job_ids is not None:
            band.require(tuple(jobs[seed] for seed in SEEDS) == tuple(args.job_ids),
                         "the opened worker pages differ from externally supplied Slurm task IDs")
        return panels, dose_report(doses, phase)

    provenance = {"confirmation_protocol_sha256": PROTOCOL_PIN, "development_nomination_sha256": prior.SELECTOR_PIN,
                  "half_development_receipt_sha256": HALF_DEVELOPMENT_PIN, "held_parent_confirmation_sha256": HELD_PARENT_PIN,
                  "handoff_sha256": args.handoff_sha256, "prefix_manifest_sha256": args.prefix_manifest_sha256,
                  "source_capacity_sha256": manifest["source_qualification_sha256"],
                  "prior_capacity_sha256": manifest["prior_capacity_sha256"], "second_capacity_sha256": SECOND_CAPACITY_PIN,
                  "pool_partition_sha256": manifest["pool_partition_sha256"], "source_file_sha256": manifest["files_sha256"],
                  "grader_sha256": band.file_pin(Path(__file__)), "page_manifest_sha256": args.page_manifest_sha256,
                  "page_sha256": entries, "all_twelve_blinded_pages_authenticated_before_owner_orientation": True,
                  "other_bands_closed": True, "jobs_by_seed": jobs, "job_ids_matched_external_roster": args.job_ids is not None}
    return summarize_phases(load_page, CASES, provenance)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("handoff", "stage", "protocol", "nomination-receipt", "half-development-receipt", "held-parent-confirmation",
                 "page-manifest", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("handoff", "protocol", "prefix-manifest", "page-manifest"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--job-ids", nargs=len(SEEDS), help="exact Slurm task job IDs in 731201/731211/731221 order")
    args = parser.parse_args()
    band.check_owner_path(args.out.parent, directory=True)
    band.require(not args.out.exists() and not args.out.is_symlink(), "use a fresh owner aggregate output")
    result = reducer(args)
    with TemporaryDirectory(prefix=".pending-held-half-grade-", dir=args.out.parent) as staging:
        draft = Path(staging) / args.out.name
        draft.write_text(json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
        os.link(draft, args.out)


if __name__ == "__main__":
    main()
