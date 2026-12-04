"""Owner-only grading of the frozen, development-only WikiSQL source contrasts."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

import select_mass_match as mass
import source_geometry as geometry


band = mass.band
HERE = Path(__file__).resolve().parent
STUDY = "kam-wikisql-development-band-source-specificity-owner-grade-v1"
WORKER_STUDY = "kam-wikisql-development-band-source-specificity-worker-v1"
PROTOCOL_PIN, SELECTOR_PIN = mass.PROTOCOL_PIN, mass.SELECTOR_PIN
SEEDS, CASES, LAYERS = mass.SEEDS, mass.CASES, mass.LAYERS
WORLDS = band.WORLDS
DRAWS, DRAW_SEED = 20_000, 738197
STOCK = "native_stock"
UNION = "band_combined_cut"
ANCHOR = "band_anchor_cut"
EVIDENCE = "band_nonanchor_cut"
DISTANCE = "band_distance_background_cut"
MASS = "band_mass_background_cut"
ARMS = (STOCK, UNION, ANCHOR, EVIDENCE, DISTANCE, MASS)
TAPE_FIELDS = {"study", "phase", "seed", "array_index", "job_id", "paired_components", "nominee", "layers",
               "worlds_per_case", "mirrors_per_world", "protocol_sha256", "geometry_manifest_sha256", "wire_sha256",
               "development_receipt_sha256", "archived_worker_tape_sha256", "adapter_sha256", "source_checkpoint_sha256",
               "mass_match_receipt_sha256", "mass_match_roster_sha256", "stock_profile_manifest_sha256",
               "stock_logits_exact", "stock_margins_exact", "archived_stock_margins_exact",
               "archived_combined_cut_margins_exact", "same_value_replay_exact", "same_value_replay_components",
               "outside_receiver_words_exact", "records"}
CHECK_FLAGS = ("stock_logits_exact", "stock_margins_exact", "archived_stock_margins_exact",
               "archived_combined_cut_margins_exact", "same_value_replay_exact", "outside_receiver_words_exact")


def tape_name(seed):
    return f"source-specificity-{seed}.private.json"


def tape_manifest(path, pin):
    band.check_owner_path(path)
    raw = path.read_bytes()
    band.require(band.is_hash(pin) and sha256(raw).hexdigest() == pin, "edited tape manifest commitment changed")
    entries = {}
    for line in raw.decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](source-specificity-[0-9]+\.private\.json)", line)
        band.require(match is not None and match[2] not in entries, "malformed or duplicated edited tape commitment")
        entries[match[2]] = match[1]
    band.require(set(entries) == {tape_name(seed) for seed in SEEDS} and len(set(entries.values())) == len(SEEDS),
                 "exactly three distinct originally committed edited fit tapes are required")
    return entries


def authority(args):
    band.require(band.file_pin(args.protocol) == PROTOCOL_PIN, "development source-specificity prospect changed")
    dev = band.pinned_json(args.development_receipt, SELECTOR_PIN)
    parent = band.pinned_json(args.edge_development_receipt, band.DEVELOPMENT_PIN)
    band.require(dev["study"] == band.STUDY and dev["nominee"] == "9-16" and dev["eligible_bands"] == ["9-16"]
                 and dev["decision"] == "one_band_nominated" and dev["bands"]["9-16"]["gate"]["passes"] is True
                 and dev["audit"]["held_worlds_used_in_selection"] is False and dev["sources_paired"] == CASES
                 and tuple(dev["fixed_seeds"]) == SEEDS and dev["development_receipt_sha256"] == band.DEVELOPMENT_PIN
                 and parent["study"] == band.LEGACY_STUDY and tuple(parent["seeds"]) == SEEDS,
                 "source specificity requires the authenticated exact development nomination and parent fits")
    return dev, parent


def read_mass_roster(root, pin, source, source_pin, cases):
    band.check_owner_path(root, directory=True)
    receipt = band.pinned_json(root / mass.SAFE_FILENAME, pin, private=True)
    roster_pin = receipt["private_roster_sha256"]
    roster = band.pinned_json(root / mass.PRIVATE_FILENAME, roster_pin, private=True)
    shared = {"geometry_manifest_sha256": source_pin, "geometry_roster_sha256": source["roster_sha256"],
              "wire_sha256": source["wire_sha256"], "protocol_sha256": PROTOCOL_PIN,
              "development_receipt_sha256": SELECTOR_PIN, "edge_development_receipt_sha256": band.DEVELOPMENT_PIN,
              "families": CASES}
    band.require(receipt["study"] == mass.STUDY and roster["study"] == mass.ROSTER_STUDY
                 and all(receipt[name] == value and roster[name] == value for name, value in shared.items())
                 and receipt["answer_orientation_opened"] is False and receipt["edited_outcomes_read"] is False
                 and receipt["held_input_used"] is False
                 and band.is_hash(receipt["stock_profile_manifest_sha256"])
                 and receipt["stock_profile_manifest_sha256"] == roster["stock_profile_manifest_sha256"]
                 and receipt["stock_profile_tape_sha256_by_seed"] == roster["stock_profile_tape_sha256_by_seed"]
                 and set(receipt["stock_profile_tape_sha256_by_seed"]) == set(map(str, SEEDS))
                 and all(map(band.is_hash, receipt["stock_profile_tape_sha256_by_seed"].values()))
                 and receipt["chooser_sha256"] == roster["chooser_sha256"] == band.file_pin(Path(mass.__file__))
                 and len(roster["rows"]) == len(cases) == CASES,
                 "the earlier stock-only matching manifest does not bind the exact source and selected families")
    counts = Counter()
    for row, case in zip(roster["rows"], cases, strict=True):
        band.require(set(row) == {"id", "distance_status", "nearest_distance_rank", "mass_match_status",
                                  "best_mass_distance_rank", "selected_mass_distance_rank"}
                     and row["id"] == case["id"] and row["distance_status"] == case["match_status"],
                     "mass-selection roster order or source feasibility differs")
        count = len(case["backgrounds"])
        nearest, best, chosen = (row[name] for name in ("nearest_distance_rank", "best_mass_distance_rank", "selected_mass_distance_rank"))
        status = row["mass_match_status"]
        if count:
            band.require(type(nearest) is int and nearest == 0 and type(best) is int and 0 <= best < count
                         and status in ("matched", "zero_evidence_mass", "mass_error_above_20_percent")
                         and ((type(chosen) is int and chosen == best) if status == "matched" else chosen is None),
                         "mass roster chose an invalid frozen background candidate")
        else:
            band.require(nearest is None and best is None and chosen is None and status == case["match_status"],
                         "distance-infeasible family acquired a mass candidate")
        counts[status] += 1
    band.require(dict(counts) == receipt["mass_match_status_counts"]
                 and counts["matched"] == receipt["mass_matched_families"]
                 and CASES - counts["matched"] == receipt["mass_unmatched_families"],
                 "private matches no longer reproduce the safe pre-outcome feasibility counts")
    return receipt, roster["rows"], roster_pin


def read_orientation(layout_stage, source, dev, cases):
    """After edited-tape authentication, read only the original key, never the token wire."""
    band.check_owner_path(layout_stage, directory=True)
    key_pin = source["key_sha256"]
    band.require(key_pin == dev["layout_key_sha256"], "owner orientation differs from the historical development input")
    key = band.pinned_json(layout_stage / "short.key.private.json", key_pin, private=True)
    labels = key["rows"]
    band.require(key["study"] == band.LAYOUT_STUDY and len(labels) == len(cases) == CASES
                 and len({row["family"] for row in labels}) == CASES,
                 "development orientation lacks the complete independent family roster")
    orientations = []
    for case, label in zip(cases, labels, strict=True):
        width, question, senders, roles, expected = band.source_record(label)
        historical = label["geometries"]["aligned_short"]
        original = {position for block in set(historical["evidence_blocks"])
                    for position in range(max(1, block * band.BLOCK), min(question, (block + 1) * band.BLOCK))}
        edited = set(range(*historical["gold_span"])) | set(range(*historical["sham_span"]))
        band.require(case["id"] == label["id"] and case["width"] == width and case["question_start"] == question
                     and set(case["anchor"]) | set(case["evidence"]) == original and len(original) == senders
                     and all(edited.isdisjoint(background["positions"]) for background in case["backgrounds"]),
                     "frozen source geometry differs from the original causal sender set or its masked edit spans")
        orientations.append([(WORLDS.index(role), np.asarray(expected[role]) * 2 - 1) for role in roles])
    return orientations


def expected_counts(case, selection):
    anchors = len(case["anchor"])
    evidence = len(case["evidence"])
    return {STOCK: 0, UNION: anchors + evidence, ANCHOR: anchors, EVIDENCE: evidence or None,
            DISTANCE: evidence if selection["nearest_distance_rank"] is not None else None,
            MASS: evidence if selection["selected_mass_distance_rank"] is not None else None}


def fits_claims(seed, dev, parent, shared):
    claims = {"seed": seed, "array_index": SEEDS.index(seed), "study": WORKER_STUDY, "phase": "edited",
              "nominee": list(mass.NOMINEE), "layers": list(LAYERS), "paired_components": CASES,
              "worlds_per_case": 3, "mirrors_per_world": 2, "protocol_sha256": PROTOCOL_PIN,
              "development_receipt_sha256": SELECTOR_PIN, "same_value_replay_components": CASES,
              "archived_worker_tape_sha256": dev["worker_tape_sha256_by_seed"][str(seed)],
              "source_checkpoint_sha256": dev["worker_source_checkpoint_sha256_by_seed"][str(seed)],
              "adapter_sha256": parent["references_sha256_by_seed"][str(seed)]["adapter_sha256"],
              **dict.fromkeys(CHECK_FLAGS, True), **shared}
    band.require(all(band.is_hash(claims[key]) for key in ("adapter_sha256", "source_checkpoint_sha256",
                                                          "archived_worker_tape_sha256")),
                 "historical adapter, source checkpoint, or archived edited fit digest missing")
    return claims


def collect_tape(tape, claims, cases, selection, orientation, panels, doses, fit):
    job = tape["job_id"]
    band.require(set(tape) == TAPE_FIELDS and all(tape[key] == value and type(tape[key]) is type(value)
                                                for key, value in claims.items())
                 and isinstance(job, str) and job.isascii() and job.isdecimal() and int(job) > 0
                 and type(tape["records"]) is list and len(tape["records"]) == CASES,
                 "edited worker failed the registered complete stock, source, native fidelity or fit contract")
    for i, (case, choice, labels, row) in enumerate(zip(cases, selection, orientation, tape["records"], strict=True)):
        receivers = case["width"] - case["receiver"]
        counts = expected_counts(case, choice)
        scoped = {name: choice[name] for name in ("distance_status", "mass_match_status", "nearest_distance_rank",
                                                  "selected_mass_distance_rank")}
        band.require(set(row) == {"id", "width", "receivers", "sender_counts", "worlds", *scoped}
                     and row["id"] == case["id"] and row["width"] == case["width"] and row["receivers"] == receivers
                     and len(row["worlds"]) == 3
                     and all(row[name] == value and type(row[name]) is type(value) for name, value in scoped.items())
                     and row["sender_counts"] == counts
                     and all(type(row["sender_counts"][arm]) is type(value) for arm, value in counts.items()),
                     "edited row differs from frozen source scope, count or comparator rank")
        for world, (world_idx, sign) in zip(row["worlds"], labels, strict=True):
            band.require(set(world) == {"margins", "audit"} and set(world["margins"]) == set(world["audit"]) == set(ARMS),
                         "private edited page lost an arm or added an unregistered outcome")
            where = (fit, i, world_idx)
            for arm in ARMS:
                pair, audit = world["margins"][arm], world["audit"][arm]
                if counts[arm] is None:
                    band.require(pair is None and audit is None, "an unavailable comparator emitted edited outcomes")
                    continue
                panels[arm][where] = np.asarray(band.finite_pair(pair), dtype=np.float64) * sign
                if arm == STOCK:
                    band.require(audit == [], "native stock unexpectedly contained edit audits")
                    continue
                band.require(type(audit) is list and len(audit) == len(LAYERS),
                             "an edited comparator did not log the exact eight registered layer writes")
                for layer_offset, item in enumerate(audit):
                    measured = band.verify_dose(item, "cut", receivers)
                    doses[arm][(*where, layer_offset)] = np.asarray(measured, dtype=np.float64).T
    return job


def receipt_contrasts(panels, cohorts, draws_for):
    specs = {
        "distance_background_minus_nonanchor": (DISTANCE, EVIDENCE, "distance_matched"),
        "mass_background_minus_nonanchor": (MASS, EVIDENCE, "mass_matched"),
        "stock_minus_anchor": (STOCK, ANCHOR, "all"),
        "stock_minus_combined": (STOCK, UNION, "all"),
        "stock_minus_nonanchor": (STOCK, EVIDENCE, "nonanchor_present"),
        "stock_minus_distance_background": (STOCK, DISTANCE, "distance_matched"),
        "stock_minus_mass_background": (STOCK, MASS, "mass_matched"),
    }
    result = {}
    for name, (left, right, role) in specs.items():
        roster = cohorts[role]
        base = {"compared_families": len(roster), "unavailable_families": CASES - len(roster), "cohort": role,
                "first_arm": left, "subtracted_arm": right, "available": bool(len(roster))}
        if len(roster):
            sliced = {arm: panels[arm][:, roster] for arm in (left, right)}
            draws = draws_for(roster)
            effect, _ = band.contrast(sliced, left, right, draws)
            base |= effect
            base["matched_arm_counts"] = {arm: band.score(values, draws)["strict_both_worlds_both_orders"]
                                          for arm, values in sliced.items()}
        result[name] = base

    roster = cohorts["nonanchor_present"]
    interaction = {"compared_families": len(roster), "unavailable_families": CASES - len(roster),
                   "cohort": "nonanchor_present", "available": bool(len(roster)),
                   "formula": "margin(stock) − margin(anchor cut) − margin(non-anchor cut) + margin(combined cut)",
                   "positive_means": "joint loss is smaller than sum of separate losses"}
    if len(roster):
        stock, anchor, evidence, union = (panels[arm][:, roster] for arm in (STOCK, ANCHOR, EVIDENCE, UNION))
        value = stock - anchor - evidence + union
        draws = draws_for(roster)
        interaction["factual_changed"] = band.estimate(value[:, :, :2].mean(axis=(2, 3)), draws)[0]
        interaction["worlds"] = {role: band.estimate(value[:, :, i].mean(axis=2), draws)[0]
                                 for i, role in enumerate(WORLDS)}
    result["anchor_nonanchor_margin_interaction"] = interaction
    return result


def summarize(cases, selection, panels, doses, pins):
    cohort_by_arm = {STOCK: "all", UNION: "all", ANCHOR: "all", EVIDENCE: "nonanchor_present",
                     DISTANCE: "distance_matched", MASS: "mass_matched"}
    cohorts = {"all": np.arange(CASES),
               "nonanchor_present": np.flatnonzero([bool(case["evidence"]) for case in cases]),
               "distance_matched": np.flatnonzero([row["nearest_distance_rank"] is not None for row in selection]),
               "mass_matched": np.flatnonzero([row["selected_mass_distance_rank"] is not None for row in selection])}
    draw_tapes = {}

    def draws_for(roster):
        key = tuple(roster)
        if key not in draw_tapes:
            n = len(roster)
            draw_tapes[key] = np.random.Generator(np.random.PCG64(DRAW_SEED)).integers(n, size=(DRAWS, n))
        return draw_tapes[key]

    scores, geometry_dose = {}, {}
    for arm, role in cohort_by_arm.items():
        roster = cohorts[role]
        scores[arm] = {"compared_families": len(roster), "unavailable_families": CASES - len(roster),
                       "available": bool(len(roster)), "cohort": role}
        if len(roster):
            panel = panels[arm][:, roster]
            band.require(np.isfinite(panel).all(), "a registered family is missing a fixed-fit mirror score")
            scores[arm].update(band.score(panel, draws_for(roster)))
            if arm != STOCK:
                matrix = doses[arm][:, roster]
                band.require(np.isfinite(matrix[..., 0]).all(), "a registered local cut audit is missing")
                geometry_dose[arm] = {"all": band.summarize_dose(matrix.reshape(-1, len(band.DOSE_FIELDS))),
                                      "by_layer": {str(layer + 1): band.summarize_dose(
                                          matrix[:, :, :, offset].reshape(-1, len(band.DOSE_FIELDS)))
                                          for offset, layer in enumerate(LAYERS)}}
    contrasts = receipt_contrasts(panels, cohorts, draws_for)
    return {"study": STUDY, **pins, "source_families": CASES, "fixed_seeds": SEEDS, "nominee": mass.NOMINEE,
            "frozen_cohort_sizes": {role: len(roster) for role, roster in cohorts.items()},
            "distance_status_counts": dict(Counter(row["distance_status"] for row in selection)),
            "mass_match_status_counts": dict(Counter(row["mass_match_status"] for row in selection)),
            "scores": scores, "contrasts": contrasts, "dose": geometry_dose,
            "scope": "development only, factual and answer-changing worlds in both option orders",
            "primary_contrast": "distance_background_minus_nonanchor",
            "same_answer_world": "secondary preserved-answer source edit; evaluated independently for each available arm",
            "same_answer_world_key": "sham",
            "held_input_opened": False, "answer_orientation_opened_only_after_three_tapes_authenticated": True,
            "fidelity": {"exact_stock_and_archived_stock_margin_words_attested_by_worker": True,
                         "exact_archived_combined_band_cut_margin_words_attested_by_worker": True,
                         "same_value_replay_all_cases_and_unregistered_rows_exact_attested_by_worker": True,
                         "every_issued_cut_dose_checked_by_owner": True},
            "bootstrap": {"draws": DRAWS, "seed": DRAW_SEED, "rng": "NumPy PCG64", "interval": "pointwise percentile 95%",
                          "unit": "paired whole family within fixed cohort, all fits fixed",
                          "draws_shared_within_same_frozen_cohort": True}}


def reduce(args):
    dev, parent = authority(args)
    band.check_owner_path(args.stage, directory=True)
    entries = tape_manifest(args.edit_manifest, args.edit_manifest_sha256)
    for name, pin in entries.items():
        band.require(band.file_pin(args.stage / name, private=True) == pin,
                     "an edited tape failed external digest authentication before orientation")
    band.check_owner_path(args.geometry_stage, directory=True)
    source, cases = geometry.admit_roster(args.geometry_stage, args.geometry_manifest_sha256)
    inherited = {"strict_layout_sha256": "layout_manifest_sha256", "wire_sha256": "layout_wire_sha256",
                 "key_sha256": "layout_key_sha256", "boundary_receipt_sha256": "boundary_sha256",
                 "tokenizer_sha256": "tokenizer_sha256"}
    band.require(all(band.is_hash(source[name]) and source[name] == dev[parent_name]
                     for name, parent_name in inherited.items())
                 and source["protocol_sha256"] == PROTOCOL_PIN and source["development_receipt_sha256"] == SELECTOR_PIN,
                 "the blind source geometry is incompatible with the original development custody")
    profile, selection, mass_pin = read_mass_roster(args.mass_stage, args.mass_manifest_sha256, source,
                                                    args.geometry_manifest_sha256, cases)
    # No source token wire, source prose or held materials are needed for owner grading.
    orientation = read_orientation(args.layout_stage, source, dev, cases)
    shared = {"geometry_manifest_sha256": args.geometry_manifest_sha256, "wire_sha256": source["wire_sha256"],
              "mass_match_receipt_sha256": args.mass_manifest_sha256, "mass_match_roster_sha256": mass_pin,
              "stock_profile_manifest_sha256": profile["stock_profile_manifest_sha256"]}
    dims = (len(SEEDS), CASES, len(WORLDS))
    panels = {arm: np.full((*dims, 2), np.nan) for arm in ARMS}
    doses = {arm: np.full((*dims, len(LAYERS), 2, len(band.DOSE_FIELDS)), np.nan) for arm in ARMS[1:]}
    jobs = {}
    for fit, seed in enumerate(SEEDS):
        name = tape_name(seed)
        tape = band.pinned_json(args.stage / name, entries[name], private=True)
        jobs[str(seed)] = collect_tape(tape, fits_claims(seed, dev, parent, shared), cases, selection,
                                      orientation, panels, doses, fit)
        del tape
    band.require(len(set(jobs.values())) == len(SEEDS), "the three fixed fit tapes must come from distinct edited jobs")
    pins = {**shared, "protocol_sha256": PROTOCOL_PIN, "development_receipt_sha256": SELECTOR_PIN,
            "edge_development_receipt_sha256": band.DEVELOPMENT_PIN, "edited_tape_manifest_sha256": args.edit_manifest_sha256,
            "edited_tape_sha256_by_seed": {str(seed): entries[tape_name(seed)] for seed in SEEDS},
            "geometry_roster_sha256": source["roster_sha256"], "owner_key_sha256": source["key_sha256"],
            "grader_sha256": band.file_pin(Path(__file__)), "jobs_by_seed": jobs}
    return summarize(cases, selection, panels, doses, pins)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for arg in ("stage", "edit-manifest", "geometry-stage", "mass-stage", "layout-stage", "development-receipt",
                "protocol", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    for name in ("edit-manifest", "geometry-manifest", "mass-manifest"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--edge-development-receipt", type=Path,
                        default=HERE.parent / "wikisql_edge_bundle" / "edge-bundle.safe.json")
    args = parser.parse_args()
    band.check_owner_path(args.out.parent, directory=True)
    band.require(not args.out.exists() and not args.out.is_symlink(), "use a fresh owner aggregate output")
    result = reduce(args)
    with TemporaryDirectory(prefix=".pending-specificity-grade-", dir=args.out.parent) as folder:
        draft = Path(folder) / args.out.name
        draft.write_bytes(mass.encoded(result))
        os.link(draft, args.out)


if __name__ == "__main__":
    main()
