"""Release a stock-only convex attention-mass feasibility aggregate."""

from argparse import ArgumentParser, Namespace
from collections import Counter
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import scipy

from mass_mixture import solve_mass_mixture
import select_mass_match as hard
import source_geometry


HERE = Path(__file__).resolve().parent
PROSPECT_PIN = "159e4e35c0b9ffbe38657ab9b9e87773ab77139b0fc81f0a3a3df07167df4cd2"
HARD_PIN = "8ce9c026cf72dd912c379b5ab0fd8848167240ae42cf6ad6f32bbdcdb0ac4e88"
GEOMETRY_PIN = "4eaef35d5a7f9e58d333c2d6bed7111e8a1409009abacdda47ba38ff7ebe8c8e"
STOCK_MANIFEST_PIN = "861192cd918c056fd37f3e958d5a83da18c4f9f9a53a7998f10773bac22a2ae8"

METRICS = (
    "nearest_relative_error",
    "best_single_relative_error",
    "primal_relative_upper_bound",
    "dual_relative_lower_bound",
    "certified_relative_gap",
    "best_single_minus_primal_upper_bound",
)


def read_stock(stage, edge_development_receipt):
    band = hard.band
    band.require(band.file_pin(HERE / "MIXTURE_PROSPECT.md") == PROSPECT_PIN, "mixture prospect changed")
    band.check_owner_path(stage, directory=True)
    committed = band.pinned_json(stage / "mass-selection/mass-match.safe.json", HARD_PIN, private=True)
    band.require(committed["chooser_sha256"] == band.file_pin(Path(hard.__file__))
                 and committed["stock_profile_manifest_sha256"] == STOCK_MANIFEST_PIN
                 and committed["geometry_manifest_sha256"] == GEOMETRY_PIN,
                 "stock inputs differ from the frozen hard-mask selector")
    admission = Namespace(stage=stage, protocol=HERE / "PROTOCOL.md",
                          development_receipt=stage / "layer-band-development.safe.json",
                          edge_development_receipt=edge_development_receipt,
                          stock_manifest=stage / "stock-profile-tapes.sha256",
                          stock_manifest_sha256=STOCK_MANIFEST_PIN)
    nomination, parent, entries = hard.preflight(admission)
    geometry, rows = source_geometry.admit_roster(stage / "geometry", GEOMETRY_PIN)
    band.require(all(geometry[key] == committed[public_key] for key, public_key in
                     (("roster_sha256", "geometry_roster_sha256"), ("wire_sha256", "wire_sha256")))
                 and geometry["matched_families"] == committed["geometry_matched_families"],
                 "the blind source geometry changed")
    shared = {"geometry_manifest_sha256": GEOMETRY_PIN, "wire_sha256": geometry["wire_sha256"]}
    profiles = []
    for seed in hard.SEEDS:
        name = hard.tape_name(seed)
        seed_key = str(seed)
        tape = band.pinned_json(stage / name, entries[name], private=True)
        band.require(entries[name] == committed["stock_profile_tape_sha256_by_seed"][seed_key]
                     and tape["job_id"] == committed["job_ids_by_seed"][seed_key],
                     "worker identity changed from the sealed hard mask run")
        adapter = parent["references_sha256_by_seed"][seed_key]["adapter_sha256"]
        profiles.append(hard.admit_tape(tape, seed, rows, shared, nomination, adapter))
    return committed, rows, profiles


def compare_row(source, fits):
    _, evidence, candidates = hard.average_profiles(fits)
    status = source["match_status"]
    if status in hard.GEOMETRY_FAILURES:
        hard.band.require(not candidates, "a distance-infeasible source has a background candidate")
        return status, None
    hard.band.require(status == "matched" and evidence is not None and bool(candidates),
                      "a geometry match requires evidence and a candidate")
    if float(evidence.mean()) == 0.0:
        return "zero_evidence_mass", None
    optimized = solve_mass_mixture([candidate.ravel() for candidate in candidates], evidence.ravel())
    record = {name: optimized[name] for name in METRICS[:-1]}
    record[METRICS[-1]] = record["best_single_relative_error"] - record["primal_relative_upper_bound"]
    record["best_single_covered"] = optimized["best_single_covered"]
    return optimized["coverage_status"], record


def reduce_stock(committed, rows, profiles):
    hard.band.require(len(rows) == committed["families"] == hard.CASES
                      and len(profiles) == len(hard.SEEDS), "the study requires all sealed families and fits")
    statuses = Counter()
    numeric = []
    for source, fits in zip(rows, zip(*profiles, strict=True), strict=True):
        status, record = compare_row(source, fits)
        statuses[status] += 1
        if record is not None:
            numeric.append(record)
    hard.band.require(len(numeric) + statuses["zero_evidence_mass"] == committed["geometry_matched_families"],
                      "the diagnostic and sealed geometry cohorts differ")
    hard.band.require(sum(row["best_single_covered"] for row in numeric)
                      == committed["mass_matched_families"], "the hard comparison changed")
    return {
        "study": "kam-wikisql-development-fixed-stock-mass-mixture-v1",
        "scope": "finite convex hull of the frozen distance candidate profiles in unedited stock",
        "families": hard.CASES,
        "geometry_matched_families": committed["geometry_matched_families"],
        "single_group_match_families": committed["mass_matched_families"],
        "status_counts": dict(statuses),
        "finite_positive_target_profiles": len(numeric),
        "metrics": {key: hard.summary(row[key] for row in numeric) for key in METRICS},
        "comparison": {
            "relative_tolerance": 0.20, "decision_margin": 1e-8, "relative_gap_limit": 1e-7,
            "components": len(hard.LAYERS) * hard.HEADS, "scipy": scipy.__version__,
        },
        "provenance": {
            "prospect_sha256": PROSPECT_PIN,
            "hard_stock_receipt_sha256": HARD_PIN,
            "geometry_manifest_sha256": GEOMETRY_PIN,
            "stock_profile_manifest_sha256": STOCK_MANIFEST_PIN,
            "program_sha256": hard.band.file_pin(Path(__file__)),
            "solver_sha256": hard.band.file_pin(HERE / "mass_mixture.py"),
            "fixed_seeds": hard.SEEDS,
        },
    }


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("stock-stage", "edge-development-receipt", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    hard.band.check_owner_path(args.out.parent, directory=True)
    committed, rows, profiles = read_stock(args.stock_stage, args.edge_development_receipt)
    payload = hard.encoded(reduce_stock(committed, rows, profiles))
    with TemporaryDirectory(prefix=".pending-stock-mixture-", dir=args.out.parent) as work:
        pending = Path(work) / "receipt"
        pending.write_bytes(payload)
        os.link(pending, args.out)


if __name__ == "__main__":
    main()
