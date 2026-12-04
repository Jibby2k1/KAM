"""Freeze a held-outcome-blind WikiSQL development roster from stock attention mass."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "wikisql_edge_bundle"))
import reduce_layer_band as band  # noqa: E402


STUDY = "kam-wikisql-development-band-mass-match-v1"
ROSTER_STUDY = "kam-wikisql-development-band-mass-match-roster-v1"
WORKER_STUDY = "kam-wikisql-development-band-stock-attention-mass-v1"
SELECTOR_PIN = "41fd39c9610127383844bf697282f488dddb9868c52affc50ae792da9623eb4a"
PROTOCOL_PIN = "08af147971d23ec67ed126e1a3e7acd3093af6c5ccb976d9ae5709292738030d"
NOMINEE = (9, 16)
LAYERS = tuple(range(8, 16))
HEADS = 32
SEEDS, CASES = band.SEEDS, band.CASES
TAPE_FIELDS = {"study", "phase", "seed", "array_index", "job_id", "paired_components", "nominee", "layers",
               "query_heads", "worlds_per_case", "mirrors_per_world", "protocol_sha256", "geometry_manifest_sha256",
               "wire_sha256", "development_receipt_sha256", "archived_worker_tape_sha256", "adapter_sha256",
               "source_checkpoint_sha256", "stock_logits_exact", "stock_margins_exact", "archived_stock_margins_exact",
               "records"}
GEOMETRY_FAILURES = ("empty_nonanchor", "insufficient_pool", "no_caliper_assignment")
PRIVATE_FILENAME = "mass-match-roster.private.json"
SAFE_FILENAME = "mass-match.safe.json"


def tape_name(seed):
    return f"stock-mass-{seed}.private.json"


def read_tape_manifest(path, pin):
    band.check_owner_path(path)
    data = path.read_bytes()
    band.require(band.is_hash(pin) and sha256(data).hexdigest() == pin, "stock profile roster commitment differs")
    entries = {}
    for line in data.decode("ascii").splitlines():
        record = re.fullmatch(r"([0-9a-f]{64}) [ *](stock-mass-[0-9]+\.private\.json)", line)
        band.require(record is not None and record[2] not in entries, "malformed or repeated stock profile commitment")
        entries[record[2]] = record[1]
    band.require(set(entries) == {tape_name(seed) for seed in SEEDS} and len(set(entries.values())) == len(SEEDS),
                 "the three exact fixed-fit stock profile files are required")
    return entries


def profile(value):
    band.require(type(value) is list and len(value) == len(LAYERS)
                 and all(type(row) is list and len(row) == HEADS for row in value)
                 and all(type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1 for row in value for x in row),
                 "a stock-only attention mass profile is not finite [8,32] data in [0,1]")
    return np.asarray(value, dtype=np.float64)


def admit_tape(tape, seed, rows, shared, nomination, adapter):
    claims = {"study": WORKER_STUDY, "phase": "stock_only", "seed": seed, "array_index": SEEDS.index(seed),
              "paired_components": CASES, "nominee": list(NOMINEE), "layers": list(LAYERS), "query_heads": HEADS,
              "worlds_per_case": 3, "mirrors_per_world": 2, "protocol_sha256": PROTOCOL_PIN,
              "development_receipt_sha256": SELECTOR_PIN,
              "archived_worker_tape_sha256": nomination["worker_tape_sha256_by_seed"][str(seed)],
              "source_checkpoint_sha256": nomination["worker_source_checkpoint_sha256_by_seed"][str(seed)],
              "adapter_sha256": adapter, "stock_logits_exact": True, "stock_margins_exact": True,
              "archived_stock_margins_exact": True, **shared}
    job = tape["job_id"]
    band.require(set(tape) == TAPE_FIELDS and all(tape[key] == value and type(tape[key]) is type(value)
                                                for key, value in claims.items())
                 and isinstance(job, str) and job.isascii() and job.isdecimal() and int(job) > 0
                 and type(tape["records"]) is list and len(tape["records"]) == len(rows) == CASES,
                 "stock profile tape changed fixed fits, stock fidelity, source authority, or roster")
    profiles = []
    for native, source in zip(tape["records"], rows, strict=True):
        band.require(set(native) == {"id", "width", "receivers", "match_status", "group_profiles"}
                     and native["id"] == source["id"] and native["width"] == source["width"]
                     and native["receivers"] == source["width"] - source["receiver"]
                     and native["match_status"] == source["match_status"],
                     "stock profile row differs from the sealed case order, source geometry or feasibility")
        contents = native["group_profiles"]
        band.require(set(contents) == {"anchor", "evidence", "backgrounds"}
                     and (contents["evidence"] is not None) == bool(source["evidence"])
                     and type(contents["backgrounds"]) is list and len(contents["backgrounds"]) == len(source["backgrounds"]),
                     "stock group profile roster differs from the frozen source and distance ranks")
        profiles.append({"anchor": profile(contents["anchor"]),
                         "evidence": profile(contents["evidence"]) if source["evidence"] else None,
                         "backgrounds": [profile(item) for item in contents["backgrounds"]]})
    return profiles


def preflight(args):
    band.require(band.file_pin(args.protocol) == PROTOCOL_PIN, "source specificity prospect changed")
    nomination = band.pinned_json(args.development_receipt, SELECTOR_PIN)
    stock_parent = band.pinned_json(args.edge_development_receipt, band.DEVELOPMENT_PIN)
    band.require(nomination["study"] == band.STUDY and nomination["nominee"] == "9-16"
                 and nomination["eligible_bands"] == ["9-16"] and nomination["decision"] == "one_band_nominated"
                 and nomination["bands"]["9-16"]["gate"]["passes"] is True
                 and nomination["audit"]["held_worlds_used_in_selection"] is False
                 and tuple(nomination["fixed_seeds"]) == SEEDS and nomination["sources_paired"] == CASES
                 and nomination["development_receipt_sha256"] == band.DEVELOPMENT_PIN
                 and stock_parent["study"] == band.LEGACY_STUDY and tuple(stock_parent["seeds"]) == SEEDS,
                 "the frozen development authority does not admit this single stock-only diagnostic")
    band.check_owner_path(args.stage, directory=True)
    entries = read_tape_manifest(args.stock_manifest, args.stock_manifest_sha256)
    for name, pin in entries.items():
        band.require(band.file_pin(args.stage / name, private=True) == pin, "a stock-only worker failed its sealed digest")
    return nomination, stock_parent, entries


def average_profiles(by_fit):
    # Each fit already averaged equally over all mirrors, worlds and complete
    # receiver suffix. Fit-average each [layer, head] before taking L1 distance.
    anchor = np.mean([item["anchor"] for item in by_fit], axis=0)
    evidence = None if by_fit[0]["evidence"] is None else np.mean([item["evidence"] for item in by_fit], axis=0)
    candidates = [np.mean(background, axis=0) for background in zip(*(item["backgrounds"] for item in by_fit), strict=True)]
    return anchor, evidence, candidates


def pick(evidence, candidates):
    if not candidates:
        return None, None, None
    # Rank is the original order, so min preserves it on an exact tie.
    errors = np.array([np.abs(item - evidence).mean() for item in candidates])
    best = min(range(len(errors)), key=lambda i: (errors[i], i))
    mean_evidence = float(evidence.mean())
    return best, errors, mean_evidence


def relative_or_none(error, evidence):
    return None if evidence == 0. else float(error / evidence)


def compare_row(source, fitted):
    anchor, evidence, candidates = average_profiles(fitted)
    status = source["match_status"]
    row = {"id": source["id"], "distance_status": status, "nearest_distance_rank": 0 if candidates else None,
           "mass_match_status": status, "best_mass_distance_rank": None, "selected_mass_distance_rank": None}
    diagnostics = {"anchor_profile_mean": float(anchor.mean()),
                   "evidence_profile_mean": None if evidence is None else float(evidence.mean()),
                   "candidate_count": len(candidates)}
    if status in GEOMETRY_FAILURES:
        band.require(not candidates and (evidence is None) == (status == "empty_nonanchor"),
                     "distance-infeasible case must not contain a background candidate")
        return row, diagnostics
    band.require(status == "matched" and evidence is not None and bool(candidates),
                 "a source geometry match requires existing evidence and a candidate")
    best, errors, mean_evidence = pick(evidence, candidates)
    distances = source["backgrounds"]
    row["best_mass_distance_rank"] = best
    diagnostics.update({"nearest_absolute_mass_error": float(errors[0]), "best_absolute_mass_error": float(errors[best]),
                        "nearest_relative_mass_error": relative_or_none(errors[0], mean_evidence),
                        "best_relative_mass_error": relative_or_none(errors[best], mean_evidence),
                        "nearest_token_distance_l1": distances[0]["total_distance"],
                        "best_token_distance_l1": distances[best]["total_distance"],
                        "nearest_within_64": distances[0]["within_64"], "best_within_64": distances[best]["within_64"],
                        "nearest_background_mean": float(candidates[0].mean()),
                        "best_background_mean": float(candidates[best].mean()),
                        "mass_match_tied_ranks": int((errors == errors[best]).sum())})
    if mean_evidence == 0.:
        row["mass_match_status"] = "zero_evidence_mass"
    elif 5 * errors[best] > mean_evidence:
        row["mass_match_status"] = "mass_error_above_20_percent"
    else:
        row["mass_match_status"] = "matched"
        row["selected_mass_distance_rank"] = best
    return row, diagnostics


def summary(values):
    valid = np.asarray([value for value in values if value is not None], dtype=np.float64)
    return {"n": int(valid.size), "mean": float(valid.mean()) if valid.size else None,
            "median": float(np.median(valid)) if valid.size else None,
            "min_max": [float(valid.min()), float(valid.max())] if valid.size else None}


def distance_and_mass(diagnostics):
    names = ("nearest_absolute_mass_error", "best_absolute_mass_error", "nearest_relative_mass_error",
             "best_relative_mass_error", "nearest_token_distance_l1", "best_token_distance_l1",
             "nearest_within_64", "best_within_64", "nearest_background_mean", "best_background_mean")
    change = {"best_minus_nearest_absolute_mass_error": ("best_absolute_mass_error", "nearest_absolute_mass_error"),
              "best_minus_nearest_relative_mass_error": ("best_relative_mass_error", "nearest_relative_mass_error"),
              "best_minus_nearest_token_distance_l1": ("best_token_distance_l1", "nearest_token_distance_l1"),
              "best_minus_nearest_within_64": ("best_within_64", "nearest_within_64")}
    return {name: summary(row[name] for row in diagnostics) for name in names} | {
        name: summary(row[a] - row[b] if row[a] is not None and row[b] is not None else None for row in diagnostics)
        for name, (a, b) in change.items()}


def summarize(rows, profile_tapes, provenance):
    band.require(len(rows) == CASES and len(profile_tapes) == len(SEEDS)
                 and len({row["id"] for row in rows}) == CASES,
                 "the chooser requires its complete distinct development-family roster")
    paired = [compare_row(row, fits) for row, fits in zip(rows, zip(*profile_tapes, strict=True), strict=True)]
    decisions, diagnostics = list(zip(*paired, strict=True))
    source_matched = [d for row, d in paired if row["distance_status"] == "matched"]
    selected = [(row, d) for row, d in paired if row["selected_mass_distance_rank"] is not None]
    mass_counts = Counter(row["mass_match_status"] for row in decisions)
    roster = {"study": ROSTER_STUDY, **provenance, "rank_convention": "zero-based original distance order",
              "families": CASES, "rows": decisions}
    report = {"study": STUDY, **provenance, "families": CASES, "geometry_matched_families": len(source_matched),
              "mass_matched_families": len(selected), "mass_unmatched_families": CASES - len(selected),
              "source_feasibility": dict(Counter(row["distance_status"] for row in decisions)),
              "mass_match_status_counts": dict(mass_counts),
              "selected_distance_rank_counts": dict(Counter(row["selected_mass_distance_rank"] for row, _ in selected)),
              "best_mass_rank_tied_families": sum(d["mass_match_tied_ranks"] > 1 for d in source_matched),
              "all_family_stock_mean_mass": {key: summary(d[key] for d in diagnostics)
                                            for key in ("anchor_profile_mean", "evidence_profile_mean")},
              "all_geometry_matches_nearest_vs_best_including_optional_misses": distance_and_mass(source_matched),
              "accepted_mass_matches_nearest_vs_selected": distance_and_mass([d for _, d in selected]),
              "selection": {"score": "mean absolute head-by-layer error after averaging all three fixed fits",
                            "maximum_error_fraction_of_evidence_mean": .2, "zero_evidence_is_unmatched": True,
                            "tie_break": "earlier rank in the frozen nearest-distance candidate list",
                            "profile_precision": "float64", "optional_nearest_distance_arm_kept_separately": True},
              "scope": "development unedited stock only", "answer_orientation_opened": False,
              "edited_outcomes_read": False, "held_input_used": False}
    return roster, report


def choose(args):
    nomination, parent, entries = preflight(args)
    import source_geometry

    band.check_owner_path(args.geometry_stage, directory=True)
    geometry, rows = source_geometry.admit_roster(args.geometry_stage, args.geometry_manifest_sha256)
    inherited = {"strict_layout_sha256": "layout_manifest_sha256", "wire_sha256": "layout_wire_sha256",
                 "boundary_receipt_sha256": "boundary_sha256", "tokenizer_sha256": "tokenizer_sha256"}
    band.require(geometry["nominee"] == "9-16" and geometry["protocol_sha256"] == PROTOCOL_PIN
                 and geometry["development_receipt_sha256"] == SELECTOR_PIN
                 and all(band.is_hash(geometry[name]) and geometry[name] == nomination[parent_name]
                         for name, parent_name in inherited.items())
                 and band.is_hash(geometry["wire_sha256"]) and band.is_hash(geometry["roster_sha256"]),
                 "source geometry does not bind the exact specificity study")
    shared = {"geometry_manifest_sha256": args.geometry_manifest_sha256, "wire_sha256": geometry["wire_sha256"]}
    profiles, jobs = [], {}
    for seed in SEEDS:
        name = tape_name(seed)
        tape = band.pinned_json(args.stage / name, entries[name], private=True)
        adapter = parent["references_sha256_by_seed"][str(seed)]["adapter_sha256"]
        band.require(all(band.is_hash(value) for value in (adapter,
                           nomination["worker_tape_sha256_by_seed"][str(seed)],
                           nomination["worker_source_checkpoint_sha256_by_seed"][str(seed)])),
                     "stock mass authority lacks the archived adapter, tape or parent checkpoint")
        profiles.append(admit_tape(tape, seed, rows, shared, nomination, adapter))
        jobs[str(seed)] = tape["job_id"]
    band.require(len(set(jobs.values())) == len(SEEDS), "stock-only worker jobs must be distinct across fixed fits")
    provenance = {**shared, "geometry_roster_sha256": geometry["roster_sha256"], "protocol_sha256": PROTOCOL_PIN,
                  "development_receipt_sha256": SELECTOR_PIN, "edge_development_receipt_sha256": band.DEVELOPMENT_PIN,
                  "stock_profile_manifest_sha256": args.stock_manifest_sha256,
                  "stock_profile_tape_sha256_by_seed": {str(seed): entries[tape_name(seed)] for seed in SEEDS},
                  "job_ids_by_seed": jobs, "fixed_seeds": SEEDS, "layers_one_based": tuple(layer + 1 for layer in LAYERS),
                  "query_heads": HEADS, "chooser_sha256": band.file_pin(Path(__file__))}
    return summarize(rows, profiles, provenance)


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def release(destination, roster, aggregate):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("mass-match release requires a fresh owner directory")
    band.check_owner_path(destination.parent, directory=True)
    roster_bytes = encoded(roster)
    receipt = aggregate | {"private_roster_sha256": sha256(roster_bytes).hexdigest()}
    with TemporaryDirectory(prefix=".pending-stock-mass-match-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "release"
        staging.mkdir(mode=0o700)
        for name, contents in ((PRIVATE_FILENAME, roster_bytes), (SAFE_FILENAME, encoded(receipt))):
            descriptor = os.open(staging / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(contents)
        staging.rename(destination)
    return receipt


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("geometry-stage", "stage", "stock-manifest", "development-receipt", "protocol", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--edge-development-receipt", type=Path,
                        default=HERE.parent / "wikisql_edge_bundle/edge-bundle.safe.json")
    parser.add_argument("--geometry-manifest-sha256", required=True)
    parser.add_argument("--stock-manifest-sha256", required=True)
    args = parser.parse_args()
    band.check_owner_path(args.out.parent, directory=True)
    roster, report = choose(args)
    release(args.out, roster, report)


if __name__ == "__main__":
    main()
