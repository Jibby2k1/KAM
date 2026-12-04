"""Grade calibrated WikiSQL donor effects after exact blinded dose replay."""

from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

import reduce_calibrated_fidelity as fidelity
import reduce_donor_exchange as prior


STUDY = "kam-wikisql-development-fixed-route-calibrated-effect-owner-grade-v1"
WORKER_STUDY = "kam-wikisql-development-fixed-route-calibrated-effect-worker-v1"
EFFECT_PROTOCOL_PIN = "f9777c127033e22bf200ae6ce5368f36924a0dbc8d05c44248948b0dd27d9231"
DOSE_RECEIPT_PIN = "b11a75aaef2082820df93e395ee749d0830d7c3760d3f2440876db195d93a0b9"
PRIOR_GRADER_PIN = "5ca3b7df81ea6594a54aa7bb39c11e7087af4448012ff44d226038611a218acb"
SCORER_PIN = "1cbf6e8baf0c6c80c3ff9af534329b756136ec3dbe8858a5bb389b6ae9f7e910"
SEEDS, CASES, WORLDS, MIRRORS, LAYERS = prior.SEEDS, prior.CASES, prior.WORLDS, prior.MIRRORS, prior.LAYERS
band, geometry, metrics = prior.band, prior.geometry, prior.metrics


def tape_name(seed):
    return f"calibrated-donor-effect-{seed}.private.json"


def tape_manifest(path, pin):
    geometry.owner_path(path)
    required = {tape_name(seed) for seed in SEEDS}
    entries = {}
    for line in fidelity.read_pinned(path, pin).decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        band.require(match is not None and match[2] in required and match[2] not in entries,
                     "calibrated-effect score commitments contain a malformed, repeated or unregistered file")
        entries[match[2]] = match[1]
    band.require(set(entries) == required and len(set(entries.values())) == len(required),
                 "three distinct calibrated-effect score tapes are required")
    return entries


def dose_authority(path):
    result = fidelity.strict_json(fidelity.read_pinned(path, DOSE_RECEIPT_PIN))
    band.require(result["study"] == fidelity.STUDY and result["decision"] == "calibrated_fidelity_pass"
                 and tuple(result["fixed_seeds"]) == SEEDS and result["answer_orientation_opened"] is False
                 and result["treatment_answer_projection_performed"] is False
                 and result["technical_stop_receipt_sha256"] == fidelity.TECHNICAL_STOP_PIN
                 and result["calibrated_protocol_sha256"] == fidelity.PROTOCOL_PIN
                 and result["calibrator_sha256"] == fidelity.CALIBRATOR_PIN
                 and result["fixed_route_core_sha256"] == fidelity.CORE_PIN and result["wire_sha256"] == fidelity.WIRE_PIN
                 and result["original_worker_sha256"] == fidelity.ORIGINAL_RUNNER_PIN
                 and result["checked_native_flags"] == fidelity.NATIVE_CHECKS
                 and result["thresholds"] == fidelity.THRESHOLDS and result["canary_sha256"] == fidelity.CANARY_PIN
                 and set(result["by_seed"]) == set(result["job_ids_by_seed"]) == set(map(str, SEEDS)),
                 "the frozen dose-only receipt does not authorize a calibrated effect release")
    for seed in SEEDS:
        fit = result["by_seed"][str(seed)]
        band.require(fit["seed"] == seed and fit["job_id"] == result["job_ids_by_seed"][str(seed)]
                     and fidelity.is_job(fit["job_id"]) and fit["stock_components"] == CASES
                     and fit["eligible_components"] * WORLDS * (WORLDS - 1) == fit["ordered_off_diagonal_cells"],
                     "the prior dose fit lost its fixed seed, job or source census")
        fidelity.validate_counts(fit["counts"])
    canary = result["canary"]
    band.require(canary["seed"] == SEEDS[0] and fidelity.is_job(canary["job_id"])
                 and canary["stock_components"] == canary["eligible_components"] == 2,
                 "the prior dose canary differs from its fixed fit and source size")
    fidelity.validate_counts(canary["counts"])
    counts = result["pooled"]["counts"]
    fidelity.validate_counts(counts)
    n = counts["nonzero_rows"]
    band.require(result["pooled"]["passed"] is True and all(result["pooled"]["fidelity_checks"].values())
                 and fidelity.sum_counts(row["counts"] for row in result["by_seed"].values()) == counts
                 and 100 * counts["both_norms_matched_rows"] >= 99 * n > 0
                 and 100 * counts["rotatable_rows"] >= 95 * n,
                 "the prior dose-only run did not pass both exact pooled thresholds")
    return result


def fit_authority(seed, dev, original, args, source, eligible, dose, phase="blind_exchange"):
    claims = prior.fit_authority(seed, dev, original, args, source, eligible)
    band.require(all(claims[name] == dose[name] for name in (*fidelity.ORIGIN, "wire_sha256"))
                 and all(claims[name] == dose[f"{name}_by_seed"][str(seed)] for name in fidelity.BY_SEED),
                 "effect worker source, adapter or archive diverges from the dose-only replay")
    return claims | {"study": WORKER_STUDY, "phase": phase, "protocol_sha256": EFFECT_PROTOCOL_PIN,
                     "original_protocol_sha256": prior.PROTOCOL_PIN, "dose_fidelity_receipt_sha256": DOSE_RECEIPT_PIN,
                     "calibrator_sha256": fidelity.CALIBRATOR_PIN}


def verify_worker_identity(tape, claims, extras):
    band.require(set(tape) == {*claims, *extras, "job_id"}
                 and all(tape.get(name) == value and type(tape[name]) is type(value) for name, value in claims.items())
                 and fidelity.is_job(tape["job_id"]),
                 "calibrated effect worker changed frozen source, fit, jobs, or native identity")
    return tape["job_id"]


def normalize_counts(raw, receiver_rows):
    band.require(type(raw) is dict and set(raw) == {*fidelity.COUNTS, "executed_rows"}
                 and type(raw["executed_rows"]) is int and raw["executed_rows"] == raw["rotatable_rows"]
                 and raw["receiver_rows"] == receiver_rows,
                 "calibrated sham census lost the exact receiver layout or executed rotation count")
    counts = {name: raw[name] for name in fidelity.COUNTS}
    # A failed calibrated rotation stays at base, so it cannot meet the
    # nonzero dose. The old uncalibrated collector instead issued the donor.
    fidelity.validate_counts(counts)
    band.require(counts["dose_matched_rows"] <= counts["nonzero_rows"] - counts["failed_rows"],
                 "a failed exact-base control cannot match the nonzero dose")
    return counts


def compare_counts(counts, expected, name):
    wrong = [field for field in fidelity.COUNTS if counts[field] != expected[field]]
    band.require(not wrong, f"{name} no longer exactly replays the dose-only counts for {', '.join(wrong)}")


def authenticate_canary(args, dose, claims, cases, eligibility):
    geometry.owner_path(args.canary)
    tape = fidelity.strict_json(fidelity.read_pinned(args.canary, args.canary_sha256))
    claims = claims | {"paired_components": 2, "eligible_components": 2}
    job = verify_worker_identity(tape, claims, {"canary_widths", "counts"})
    widths = sorted(case["width"] for case, admit in zip(cases, eligibility, strict=True) if admit["eligible"])
    band.require(len(widths) >= 2 and widths[0] < widths[-1] and tape["canary_widths"] == [widths[0], widths[-1]]
                 and all(type(value) is int for value in tape["canary_widths"])
                 and (args.canary_job_id is None or args.canary_job_id == job),
                 "calibrated effect canary changed exact width extremes or externally recorded job ID")
    expected = dose["canary"]["counts"]
    counts = normalize_counts(tape["counts"], expected["receiver_rows"])
    compare_counts(counts, expected, "calibrated effect canary")
    return {"job_id": job, "widths": tape["canary_widths"], "counts": counts, "all_dose_counts_exact": True}


def collect_tape(tape, claims, cases, eligibility, stock, true_panel, sham_panel):
    job = verify_worker_identity(tape, claims, {"records"})
    band.require(type(tape["records"]) is list and len(tape["records"]) == CASES,
                 "calibrated effect tape changed the fixed family roster")
    dose = dict.fromkeys(fidelity.COUNTS, 0)
    for family, (row, case, admit, reference) in enumerate(zip(tape["records"], cases, eligibility, stock, strict=True)):
        receivers = case["width"] - case["receiver"]
        band.require(set(row) == {"id", "width", "receivers", "eligible", "stock", "exchange"}
                     and row["id"] == case["id"] == admit["id"] and type(row["width"]) is int and row["width"] == case["width"]
                     and type(row["receivers"]) is int and row["receivers"] == receivers and row["eligible"] is admit["eligible"]
                     and type(row["stock"]) is list and len(row["stock"]) == WORLDS,
                     "calibrated effect worker changed blind family order, width, geometry or eligibility")
        band.require(all(band.signed_words(current) == band.signed_words(historical)
                         for current, historical in zip(row["stock"], reference, strict=True)),
                     "calibrated effect worker stock changed its exact archived margin words")
        exchange = row["exchange"]
        if not row["eligible"]:
            band.require(exchange is None, "an ineligible donor family acquired a calibrated outcome")
            continue
        band.require(type(exchange) is list and len(exchange) == WORLDS
                     and all(type(donors) is list and len(donors) == WORLDS for donors in exchange),
                     "calibrated effect worker did not score all ordered donor worlds")
        n = receivers * MIRRORS * len(LAYERS)
        for r, donors in enumerate(exchange):
            for d, cell in enumerate(donors):
                band.require(set(cell) == {"true", "sham", "post_projection"}, "unregistered calibrated donor cell fields")
                true, sham = [band.finite_pair(cell[arm]) for arm in ("true", "sham")]
                if r == d:
                    band.require(cell["post_projection"] is None
                                 and band.signed_words(true) == band.signed_words(sham) == band.signed_words(reference[r]),
                                 "calibrated same-world donor did not exactly replay archive stock")
                else:
                    for name, value in normalize_counts(cell["post_projection"], n).items():
                        dose[name] += value
                true_panel[family, r, d] = true
                sham_panel[family, r, d] = sham
    return job, dose


def fidelity_summary(dose, counts_by_seed):
    pooled = fidelity.sum_counts(counts_by_seed.values())
    compare_counts(pooled, dose["pooled"]["counts"], "pooled calibrated exchange")
    return {"passed": True, "all_prespecified_dose_counts_exact_by_seed": True, "pooled_counts": pooled,
            "pooled_rates_over_nonzero_rows": fidelity.rates(pooled), "counts_by_seed": counts_by_seed,
            "fidelity_checks": dose["pooled"]["fidelity_checks"],
            "dose_only_fallback_receiver_rows_by_method": dose["pooled"]["fallback_receiver_rows_by_method"],
            "dose_only_control_support_by_method": {
                name: {"receiver_rows": row["counts"]["receiver_rows"],
                       "measurements": {key: value for key, value in row["measurements"].items() if key in fidelity.SUPPORT},
                       "sham_to_donor_changed_coordinates": row["sham_to_donor_changed_coordinates"],
                       "support_intersection_to_union": row["support_intersection_to_union"]}
                for name, row in dose["pooled"]["method_strata"].items()}}


def reduce(args, *, score=metrics.score):
    band.require(band.file_pin(args.effect_protocol) == EFFECT_PROTOCOL_PIN,
                 "the exact prospective calibrated donor effect protocol is required")
    band.require(band.file_pin(Path(prior.__file__)) == PRIOR_GRADER_PIN and band.file_pin(Path(metrics.__file__)) == SCORER_PIN,
                 "the original authentication and frozen numerical scoring implementations changed")
    dev, original = prior.public_authority(args)
    dose = dose_authority(args.dose_fidelity_receipt)
    geometry.owner_path(args.stage, directory=True)
    geometry.owner_path(args.archived_band_stage, directory=True)
    band.require(len(args.job_ids) == len(SEEDS) and len(set(args.job_ids)) == len(SEEDS) and all(map(fidelity.is_job, args.job_ids)),
                 "provide three independently recorded calibrated effect job IDs in seed order")
    entries = tape_manifest(args.tape_manifest, args.tape_manifest_sha256)
    tapes = {}
    for seed in SEEDS:
        name = tape_name(seed)
        path = args.stage / name
        geometry.owner_path(path)
        tapes[seed] = fidelity.strict_json(fidelity.read_pinned(path, entries[name]))
    source, cases, eligibility = prior.source_authority(args, dev)
    eligible = np.array([row["eligible"] for row in eligibility], dtype=bool)
    canary = authenticate_canary(args, dose, fit_authority(SEEDS[0], dev, original, args, source, int(eligible.sum()),
                                                          dose, phase="canary"), cases, eligibility)
    stock = np.empty((CASES, len(SEEDS), WORLDS, MIRRORS), dtype=np.float64)
    shape = (CASES, len(SEEDS), WORLDS, WORLDS, MIRRORS)
    true, sham = np.full(shape, np.nan), np.full(shape, np.nan)
    jobs, counts_by_seed = {}, {}
    for fit, seed in enumerate(SEEDS):
        key = str(seed)
        previous = dose["by_seed"][key]
        band.require(previous["eligible_components"] == int(eligible.sum()), "the frozen donor eligibility denominator changed")
        claims = fit_authority(seed, dev, original, args, source, int(eligible.sum()), dose)
        reference = prior.archived_stock(args.archived_band_stage / band.tape_names(seed)[0], claims, dev, cases)
        stock[:, fit] = reference
        jobs[key], counts_by_seed[key] = collect_tape(tapes.pop(seed), claims, cases, eligibility, reference, true[:, fit], sham[:, fit])
        compare_counts(counts_by_seed[key], previous["counts"], f"calibrated effect seed {seed}")
    old_jobs = {*dose["job_ids_by_seed"].values(), dose["canary"]["job_id"]}
    band.require(tuple(jobs.values()) == tuple(args.job_ids) and canary["job_id"] not in jobs.values()
                 and not set(jobs.values()).intersection(old_jobs) and canary["job_id"] not in old_jobs,
                 "calibrated effect jobs differ from the supplied independent scheduler provenance")
    fidelity_report = fidelity_summary(dose, counts_by_seed)

    # Answer roles and letters are unavailable even to the owner scorer until
    # all current copies reproduce the complete safe-only dose census.
    role, signs = prior.read_orientation(args, source, cases, eligibility)
    result = score(true, sham, role, signs, eligible, stock, technical_fidelity_pass=True)
    return {"study": STUDY, "scope": "original development families only", "nominee": "9-16", **result,
            "held_input_opened": False, "answer_orientation_opened_after_exact_three_fit_dose_replay": True,
            "native_exact_flags_attested_by_worker": dict.fromkeys(prior.FLAGS, True), "fidelity": fidelity_report,
            "effect_protocol_sha256": EFFECT_PROTOCOL_PIN, "original_protocol_sha256": prior.PROTOCOL_PIN,
            "dose_fidelity_receipt_sha256": DOSE_RECEIPT_PIN, "dose_control_protocol_sha256": fidelity.PROTOCOL_PIN,
            "technical_stop_receipt_sha256": fidelity.TECHNICAL_STOP_PIN, "calibrator_sha256": fidelity.CALIBRATOR_PIN,
            "edge_development_receipt_sha256": band.DEVELOPMENT_PIN, "geometry_roster_sha256": source["roster_sha256"],
            "owner_key_sha256": source["key_sha256"], "wire_sha256": source["wire_sha256"], "jobs_by_seed": jobs,
            "canary": canary, "canary_sha256": args.canary_sha256, "tape_manifest_sha256": args.tape_manifest_sha256,
            "tape_sha256_by_seed": {str(seed): entries[tape_name(seed)] for seed in SEEDS},
            **{name: dose[name] for name in (*fidelity.ORIGIN, *(f"{key}_by_seed" for key in fidelity.BY_SEED))},
            "owner_grader_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "original_owner_grader_sha256": PRIOR_GRADER_PIN, "metric_implementation_sha256": SCORER_PIN}


def argument_parser(description=__doc__):
    parser = ArgumentParser(description=description)
    for name in ("stage", "tape-manifest", "geometry-stage", "overlay-stage", "layout-stage", "archived-band-stage", "protocol",
                 "development-receipt", "edge-development-receipt", "held-band-receipt", "effect-protocol", "dose-fidelity-receipt",
                 "canary", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("tape-manifest", "geometry-manifest", "overlay-manifest", "canary"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--job-ids", nargs=len(SEEDS), required=True, help="exact Slurm task IDs in 731201/731211/731221 order")
    parser.add_argument("--canary-job-id", help="independently recorded effect canary job ID")
    return parser


def main():
    os.umask(0o077)
    args = argument_parser().parse_args()
    geometry.owner_path(args.out.parent, directory=True)
    band.require(not args.out.exists() and not args.out.is_symlink(), "the calibrated donor aggregate needs a fresh owner output")
    result = reduce(args)
    with TemporaryDirectory(prefix=".pending-calibrated-donor-effect-", dir=args.out.parent) as temporary:
        draft = Path(temporary) / args.out.name
        geometry.write(draft, result)
        os.link(draft, args.out)


if __name__ == "__main__":
    main()
