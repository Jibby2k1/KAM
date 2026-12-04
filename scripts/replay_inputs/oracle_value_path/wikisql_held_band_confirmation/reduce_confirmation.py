"""Owner-only, sequentially opened held WikiSQL confirmation for decoder blocks 9–16."""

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


STUDY = "kam-wikisql-held-band-confirmation-owner-grade-v1"
SELECTOR_PIN = "41fd39c9610127383844bf697282f488dddb9868c52affc50ae792da9623eb4a"
PROSPECT_PIN = band.PROTOCOL_PIN
DEVELOPMENT_ALL_LAYER_PIN = band.DEVELOPMENT_PIN
PRIOR_HELD_PIN = band.HELD_PIN
NOMINEE = "9-16"
SEEDS = band.SEEDS
CASES = band.CASES
WORLDS = band.WORLDS
LAYERS = band.LAYERS
STOCK = "native_stock"
ALL_CUT = "all_layer_cut"
ALL_ROTATED = "all_layer_rotated_removal"
CUT = f"{NOMINEE}.cut_band"
CUT_ROTATED = f"{NOMINEE}.rotated_band_cut"
RETAIN = f"{NOMINEE}.retain_band"
RETAIN_ROTATED = f"{NOMINEE}.rotated_band_add_back"
STOCK_PHASE, ALL_LAYER_PHASE, BAND_PHASE = "stock", "all-layer", "band"
PHASE_ARMS = {STOCK_PHASE: (STOCK,), ALL_LAYER_PHASE: (ALL_CUT, ALL_ROTATED),
              BAND_PHASE: (CUT, CUT_ROTATED, RETAIN, RETAIN_ROTATED)}
DRAWS, DRAW_SEED = 20_000, 738173
PRACTICAL = .20
NEAR_STOCK_MARGIN, NEAR_STOCK_ACCURACY = -.20, -.05
FITS = {
    731201: ("b77731adf8af396e224e9ea54d04a17210d9cc9e9ad22ffdf431ff255db5ff16",
             "7583054f8ca37b2235ec6e74ee3ee07e4e505f5cefc038aa94d8fbc57bcd2a67"),
    731211: ("769708984aa8ae1254383f9980c2abf12c7553ef0752cadb27d6025da8d5f091",
             "8ee3b7f2d0ddf3e9869596a7eb08b620a66c2db897b1a766d27092fbdd313d4b"),
    731221: ("9304721ba330aa5b91d65abdede8da76bd63080a8f922c2acf7b95fb1acae984",
             "4968a8d202f11293c2b7667b0c03b34394c40da817fbc841d96e1c7648cf1e19"),
}


def stock_gate(scores):
    joint = scores["strict_both_worlds_both_orders"]
    flags = {"joint_pooled_at_least_60_percent": 100 * joint["correct"] >= 60 * joint["denominator"],
             "joint_each_fit_at_least_50_percent": all(2 * value >= joint["denominator_per_seed"]
                                                      for value in joint["correct_by_seed"])}
    for role in WORLDS[:2]:
        score = scores["worlds"][role]["both_orders"]
        flags[f"{role}_pooled_at_least_60_percent"] = 100 * score["correct"] >= 60 * score["denominator"]
    return flags | {"passed": all(flags.values())}


def direction_gate(effect, interval_name):
    flags = {"point_at_least_0p20": effect["mean"] >= PRACTICAL,
             "lower_bound_positive": effect[interval_name][0] > 0,
             "all_three_fixed_fits_positive": all(x > 0 for x in effect["mean_by_seed"])}
    return flags | {"passed": all(flags.values())}


def summarize_phases(load_page, pairs, provenance):
    """The loader is called for a phase only after earlier decisions pass."""
    draws = np.random.Generator(np.random.PCG64(DRAW_SEED)).integers(pairs, size=(DRAWS, pairs))
    stock, stock_dose = load_page(STOCK_PHASE)
    scores = {STOCK: band.score(stock[STOCK], draws)}
    result = {"study": STUDY, **provenance, "nominee": NOMINEE, "paired_families": pairs,
              "fixed_seeds": SEEDS, "worlds": WORLDS, "mirrors_per_world": 2,
              "scores": scores, "dose": {STOCK_PHASE: stock_dose},
              "native_fidelity": {"unhooked_and_hooked_stock_logits_exact": True,
                                  "unhooked_and_hooked_stock_margins_exact": True,
                                  "same_value_replay_exact_first_case_all_worlds": True,
                                  "exact_once_layer_schedule_checked_on_opened_pages": True},
              "bootstrap": {"paired_whole_family_draws": DRAWS, "seed": DRAW_SEED, "rng": "NumPy PCG64",
                            "training_seeds": "three fixed fits", "all_layer_interval": "percentile 95%",
                            "nominee_interval": "95th percentile maximum absolute centered deviation over two contrasts",
                            "near_stock_intervals": "paired pointwise percentile 95%"}}
    result["stock_gate"] = stock_gate(scores[STOCK])
    if not result["stock_gate"]["passed"]:
        return result | {"decision": "stop_held_stock_competence", "opened_phases": [STOCK_PHASE]}

    all_layer, all_dose = load_page(ALL_LAYER_PHASE)
    stock.update(all_layer)
    scores.update({arm: band.score(data, draws) for arm, data in all_layer.items()})
    result["dose"][ALL_LAYER_PHASE] = all_dose
    global_effect, _ = band.contrast(stock, ALL_ROTATED, ALL_CUT, draws)
    result["all_layer"] = {"rotated_minus_cut": global_effect,
                           "stock_minus_cut": band.contrast(stock, STOCK, ALL_CUT, draws)[0],
                           "gate": direction_gate(global_effect["factual_changed"], "paired_95_interval")}
    if not result["all_layer"]["gate"]["passed"]:
        return result | {"decision": "stop_held_all_layer_control", "opened_phases": [STOCK_PHASE, ALL_LAYER_PHASE]}

    local, band_dose = load_page(BAND_PHASE)
    stock.update(local)
    scores.update({arm: band.score(data, draws) for arm, data in local.items()})
    result["dose"][BAND_PHASE] = band_dose
    cut, centered_cut = band.contrast(stock, CUT_ROTATED, CUT, draws)
    retain, centered_retain = band.contrast(stock, RETAIN, RETAIN_ROTATED, draws)
    half_width = float(np.quantile(np.maximum(np.abs(centered_cut), np.abs(centered_retain)), .95))
    primary = {"rotated_cut_minus_cut": cut, "retain_minus_rotated_add_back": retain}
    for contrast in primary.values():
        effect = contrast["factual_changed"]
        mean = effect["mean"]
        effect["simultaneous_95_interval"] = [mean - half_width, mean + half_width]
        contrast["gate"] = direction_gate(effect, "simultaneous_95_interval")
    recovery = band.contrast(stock, RETAIN, ALL_CUT, draws)[0]
    gap = band.contrast(stock, RETAIN, STOCK, draws)[0]
    positive_recovery = recovery["factual_changed"]["mean"] > 0
    confirmed = all(row["gate"]["passed"] for row in primary.values()) and positive_recovery
    near_flags = {"margin_lower_exceeds_minus_0p20": gap["factual_changed"]["paired_95_interval"][0] > NEAR_STOCK_MARGIN,
                  "strict_accuracy_lower_exceeds_minus_5_points":
                      gap["strict_both_worlds_both_orders_change"]["paired_95_interval"][0] > NEAR_STOCK_ACCURACY}
    result["band"] = {"primary": primary, "simultaneous_95_half_width": half_width,
                      "stock_minus_band_cut": band.contrast(stock, STOCK, CUT, draws)[0],
                      "retain_minus_all_cut": recovery, "positive_recovery_over_all_cut": positive_recovery,
                      "retain_minus_stock": gap, "near_stock": near_flags | {
                          "both_lower_bounds_passed": all(near_flags.values()),
                          "claim_authorized": confirmed and all(near_flags.values())}}
    return result | {"decision": "held_band_pass" if confirmed else "held_band_miss",
                     "opened_phases": [STOCK_PHASE, ALL_LAYER_PHASE, BAND_PHASE]}


WORKER_STUDY = "kam-wikisql-held-band-confirmation-worker-v1"
CONFIRMATION_PIN = "8c669c52e9132d3966d2065a4ecddc861835b339d1bcadff83974b38a41247bb"
COMMON_FIELDS = {"seed", "array_index", "job_id", "paired_components", "source_capacity_sha256",
                 "prior_capacity_sha256", "prefix_manifest_sha256", "handoff_sha256", "wire_sha256", "geometry_sha256",
                 "development_receipt_sha256", "protocol_sha256", "adapter_sha256", "source_checkpoint_sha256",
                 "worlds_per_case", "mirrors_per_world", "layers", "nominee", "stock_logits_exact",
                 "stock_margins_exact", "same_value_replay_exact", "same_value_replay_components"}
PAGE_FIELDS = COMMON_FIELDS | {"study", "phase", "prior_page_sha256", "records"}
PREDECESSOR = {STOCK_PHASE: None, ALL_LAYER_PHASE: STOCK_PHASE, BAND_PHASE: ALL_LAYER_PHASE}


def page_name(seed, phase):
    return f"held-band-{seed}/{phase}.private.json"


def read_page_manifest(path, pin):
    band.check_owner_path(path)
    content = path.read_bytes()
    band.require(band.is_hash(pin) and sha256(content).hexdigest() == pin, "confirmation page-manifest hash changed")
    entries = {}
    for line in content.decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](held-band-\d+/(?:stock|all-layer|band)\.private\.json)", line)
        band.require(match is not None and match[2] not in entries, "malformed or duplicate confirmation page commitment")
        entries[match[2]] = match[1]
    required = {page_name(seed, phase) for seed in SEEDS for phase in PHASE_ARMS}
    band.require(set(entries) == required and len(set(entries.values())) == len(required),
                 "all nine distinct sealed score pages are required")
    return entries


def verify_page_hashes(stage, entries):
    band.check_owner_path(stage, directory=True)
    for seed in SEEDS:
        band.check_owner_path(stage / f"held-band-{seed}", directory=True)
        for phase in PHASE_ARMS:
            name = page_name(seed, phase)
            band.require(band.file_pin(stage / name, private=True) == entries[name],
                         "a blinded score page differs from its externally committed digest")


def nomination_authority(args):
    band.require(args.protocol_sha256 == CONFIRMATION_PIN
                 and band.file_pin(args.protocol) == CONFIRMATION_PIN,
                 "confirmation is closed without the exact committed one-band protocol")
    dev = band.pinned_json(args.nomination_receipt, SELECTOR_PIN)
    band.require(dev["study"] == band.STUDY and dev["nominee"] == NOMINEE
                 and dev["decision"] == "one_band_nominated" and dev["eligible_bands"] == [NOMINEE]
                 and dev["bands"][NOMINEE]["gate"]["passes"] is True
                 and dev["sources_paired"] == CASES and tuple(dev["fixed_seeds"]) == SEEDS
                 and dev["protocol_sha256"] == PROSPECT_PIN and dev["public_held_gate_sha256"] == PRIOR_HELD_PIN
                 and dev["development_receipt_sha256"] == DEVELOPMENT_ALL_LAYER_PIN
                 and dev["worker_source_checkpoint_sha256_by_seed"] == {str(seed): source for seed, (_, source) in FITS.items()}
                 and dev["audit"]["held_worlds_used_in_selection"] is False,
                 "the exact development and prior-held commitments do not authorize blocks 9–16")


def validate_orientation(cases, orientation):
    band.require(len(cases) == len(orientation) == CASES
                 and len({case["id"] for case in cases}) == len({row["family"] for row in orientation}) == CASES,
                 "source lost its exact roster of independent confirmation families")
    orientations = []
    for case, row in zip(cases, orientation, strict=True):
        worlds = row["worlds"]
        band.require(row["id"] == case["id"] and len(worlds) == 3 and {item["role"] for item in worlds} == set(WORLDS),
                     "owner key lost opaque case or registered world order")
        expected = {item["role"]: item["expected"] for item in worlds}
        band.require(all(pair in ([0, 1], [1, 0]) and all(type(n) is int for n in pair)
                         for pair in expected.values())
                     and expected["factual"] == expected["sham"] == expected["changed"][::-1],
                     "answer labels must mirror and only the factual change may reverse orientation")
        orientations.append([(WORLDS.index(item["role"]), [2 * n - 1 for n in item["expected"]]) for item in worlds])
    return orientations


def expected_page_identity(manifest, args, seed):
    adapter, source = FITS[seed]
    files = manifest["files_sha256"]
    return {"seed": seed, "array_index": SEEDS.index(seed), "paired_components": CASES,
            "source_capacity_sha256": manifest["source_qualification_sha256"],
            "prior_capacity_sha256": manifest["prior_capacity_sha256"],
            "prefix_manifest_sha256": args.prefix_manifest_sha256,
            "handoff_sha256": args.handoff_sha256, "wire_sha256": files["aligned-token-wire.private.json"],
            "geometry_sha256": files["edge-geometry.private.json"], "development_receipt_sha256": SELECTOR_PIN,
            "protocol_sha256": CONFIRMATION_PIN, "adapter_sha256": adapter, "source_checkpoint_sha256": source,
            "worlds_per_case": 3, "mirrors_per_world": 2, "layers": list(LAYERS), "nominee": [9, 16],
            "stock_logits_exact": True, "stock_margins_exact": True,
            "same_value_replay_exact": True, "same_value_replay_components": 1}


def collect_page(page, phase, page_identity, prior, jobs, fit, cases, orientation, panels, doses):
    seed = page_identity["seed"]
    job = page["job_id"]
    band.require(set(page) == PAGE_FIELDS and page["study"] == WORKER_STUDY
                 and page["phase"] == phase.replace("-", "_") and page["prior_page_sha256"] == prior
                 and all(page[key] == value and type(page[key]) is type(value) for key, value in page_identity.items())
                 and isinstance(job, str) and job.isascii() and job.isdecimal() and int(job) > 0,
                 "closed page lacks exact frozen fit, source, predecessor or stock fidelity")
    band.require(jobs.setdefault(seed, job) == job and len(set(jobs.values())) == len(jobs),
                 "confirmation pages do not belong to the same three distinct fit jobs")
    arms = PHASE_ARMS[phase]
    band.require(len(page["records"]) == CASES, "confirmation page omitted source families")
    for row_idx, (case, key, row) in enumerate(zip(cases, orientation, page["records"], strict=True)):
        receivers = case["width"] - case["receiver"]
        band.require(set(row) == {"id", "width", "worlds"} and row["id"] == case["id"]
                     and row["width"] == case["width"] and len(row["worlds"]) == 3,
                     "confirmation page differs from the sealed order, input width or world roster")
        for world, (world_index, sign) in zip(row["worlds"], key, strict=True):
            band.require(set(world) == {"margins", "audit"}
                         and set(world["margins"]) == set(world["audit"]) == set(arms),
                         "a closed page lacks registered arms or includes unapproved outcomes")
            where = (fit, row_idx, world_index)
            for arm in arms:
                panels[arm][where] = np.asarray(band.finite_pair(world["margins"][arm])) * sign
                layers = world["audit"][arm]
                band.require(type(layers) is list and len(layers) == len(LAYERS),
                             "a blind arm lacks exact-once layer validation")
                for layer, item in enumerate(layers):
                    action = band.action_for(arm, layer)
                    measured = band.verify_dose(item, action, receivers)
                    if measured is not None:
                        doses[arm][(*where, layer)] = np.asarray(measured, dtype=np.float64).T


def phase_dose(doses, phase):
    aggregate = {}
    for arm, data in doses.items():
        active = np.isfinite(data[..., 0])
        aggregate[arm] = {"all_active": band.summarize_dose(data[active]),
                          "by_layer": {str(layer + 1): band.summarize_dose(data[:, :, :, layer][active[:, :, :, layer]])
                                       for layer in LAYERS if band.action_for(arm, layer) != "native"}}
    pairings = {STOCK_PHASE: (), ALL_LAYER_PHASE: ((ALL_ROTATED, ALL_CUT, "rotate_removal"),),
                BAND_PHASE: ((CUT_ROTATED, CUT, "rotate_removal"), (RETAIN_ROTATED, RETAIN, "cut"))}
    cross = {}
    for candidate, control, action in pairings[phase]:
        layers = [layer for layer in LAYERS if band.action_for(candidate, layer) == action]
        a, b = (doses[arm][:, :, :, layers, :, 1] for arm in (candidate, control))
        band.require(np.isfinite(a).all() and np.isfinite(b).all(), "matched phase dose lacks active-layer records")
        ratio = np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)
        cross[f"{candidate}_vs_{control}"] = {"layers_one_based": [layer + 1 for layer in layers],
                                              "issued_norm_ratio": band.numeric_summary(ratio),
                                              "within_one_percent": int((np.abs(a - b) <= .01 * b).sum()),
                                              "mirror_writes": int(a.size)}
    return {"by_arm": aggregate, "cross_arm": cross, "kept_all_families_regardless_of_local_dose": True}


def reducer(args):
    nomination_authority(args)
    band.require(band.is_hash(args.handoff_sha256) and band.is_hash(args.prefix_manifest_sha256),
                 "the owner must authenticate the qualified handoff and source reservation prefix")
    sys.path.insert(0, str(HERE.parents[1] / "wikisql_held_edge_source"))
    import confirm_source  # noqa: PLC0415

    source_pins = {"protocol_sha256": CONFIRMATION_PIN, "prefix_manifest_sha256": args.prefix_manifest_sha256}
    manifest = confirm_source.admit_handoff(args.handoff, args.handoff_sha256, **source_pins)
    cases = confirm_source.load_worker(args.handoff, args.handoff_sha256, **source_pins)
    entries = read_page_manifest(args.page_manifest, args.page_manifest_sha256)
    verify_page_hashes(args.stage, entries)
    # Every page authenticates before the orientation is opened. Later pages
    # are parsed only when summarize_phases authorizes that phase.
    orientation = confirm_source.load_owner(args.handoff, args.handoff_sha256, [case["id"] for case in cases], **source_pins)
    orientation = validate_orientation(cases, orientation)
    jobs = {}
    phase_shape = (len(SEEDS), CASES, len(WORLDS))

    def load_page(phase):
        arms = PHASE_ARMS[phase]
        panels = {arm: np.empty((*phase_shape, 2)) for arm in arms}
        doses = {arm: np.full((*phase_shape, len(LAYERS), 2, len(band.DOSE_FIELDS)), np.nan) for arm in arms}
        for index, seed in enumerate(SEEDS):
            name, older = page_name(seed, phase), PREDECESSOR[phase]
            page = band.pinned_json(args.stage / name, entries[name], private=True)
            identity = expected_page_identity(manifest, args, seed)
            collect_page(page, phase, identity, entries[page_name(seed, older)] if older else None,
                         jobs, index, cases, orientation, panels, doses)
            del page
        return panels, phase_dose(doses, phase)

    provenance = {"confirmation_protocol_sha256": CONFIRMATION_PIN, "prospect_sha256": PROSPECT_PIN,
                  "development_nomination_sha256": SELECTOR_PIN, "prior_held_receipt_sha256": PRIOR_HELD_PIN,
                  "handoff_sha256": args.handoff_sha256, "prefix_manifest_sha256": args.prefix_manifest_sha256,
                  "source_capacity_sha256": manifest["source_qualification_sha256"],
                  "prior_capacity_sha256": manifest["prior_capacity_sha256"],
                  "source_file_sha256": manifest["files_sha256"], "grader_sha256": band.file_pin(Path(__file__)),
                  "page_manifest_sha256": args.page_manifest_sha256, "page_sha256": entries,
                  "all_nine_blinded_pages_authenticated_before_owner_orientation": True,
                  "other_bands_closed": True, "jobs_by_seed": jobs}
    return summarize_phases(load_page, CASES, provenance)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("handoff", "stage", "protocol", "nomination-receipt", "page-manifest", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("handoff", "protocol", "prefix-manifest", "page-manifest"):
        parser.add_argument(f"--{name}-sha256", required=True)
    args = parser.parse_args()
    band.check_owner_path(args.out.parent, directory=True)
    band.require(not args.out.exists() and not args.out.is_symlink(), "confirmation aggregate requires a fresh output")
    result = reducer(args)
    with TemporaryDirectory(prefix=".pending-band-confirmation-", dir=args.out.parent) as temp:
        pending = Path(temp) / args.out.name
        pending.write_text(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")
        os.link(pending, args.out)


if __name__ == "__main__":
    main()
