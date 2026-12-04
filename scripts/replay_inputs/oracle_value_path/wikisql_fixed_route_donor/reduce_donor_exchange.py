"""Authenticate and grade the sealed three-fit WikiSQL donor exchange."""

from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np

import donor_source
import reduce_donor_metrics as metrics


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "wikisql_edge_bundle"))
import reduce_layer_band as band  # noqa: E402


geometry = donor_source.geometry
STUDY = "kam-wikisql-development-fixed-route-donor-owner-grade-v1"
WORKER_STUDY = "kam-wikisql-development-fixed-route-donor-worker-v1"
PROTOCOL_PIN = donor_source.PROTOCOL_PIN
HELD_BAND_PIN = "2a03ba8b62edc0c967edd1e4e545ba52253b4fab5303b87265acbd5e7ff50fef"
SEEDS, CASES, WORLDS, MIRRORS = metrics.SEEDS, metrics.FAMILIES, metrics.WORLDS, metrics.MIRRORS
LAYERS = tuple(range(8, 16))
FLAGS = ("stock_logits_exact", "archive_stock_margins_exact", "self_logits_exact", "donor_values_equal_by_mirror",
         "outside_receiver_words_exact", "recipient_sender_values_exact")
DOSE_KEYS = ("receiver_rows", "nonzero_rows", "zero_rows", "parallel_rows", "failed_rows", "rotatable_rows",
             "executed_rows", "dose_matched_rows", "result_norm_matched_rows", "both_norms_matched_rows")
ANCESTRY = {"strict_layout_sha256": "layout_manifest_sha256", "wire_sha256": "layout_wire_sha256",
            "key_sha256": "layout_key_sha256", "boundary_receipt_sha256": "boundary_sha256",
            "tokenizer_sha256": "tokenizer_sha256"}


def tape_name(seed):
    return f"fixed-route-donor-{seed}.private.json"


def tape_manifest(path, pin):
    geometry.owner_path(path)
    raw = path.read_bytes()
    band.require(band.is_hash(pin) and sha256(raw).hexdigest() == pin, "the donor tape manifest commitment changed")
    entries = {}
    for line in raw.decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](fixed-route-donor-[0-9]+\.private\.json)", line)
        band.require(match is not None and match[2] not in entries, "malformed or duplicated donor tape commitment")
        entries[match[2]] = match[1]
    band.require(set(entries) == {tape_name(seed) for seed in SEEDS} and len(set(entries.values())) == len(SEEDS),
                 "exactly three distinct committed donor fit tapes are required")
    return entries


def public_authority(args):
    band.require(band.file_pin(args.protocol) == PROTOCOL_PIN, "the fixed-route donor protocol changed")
    dev = band.pinned_json(args.development_receipt, geometry.DEVELOPMENT_PIN)
    original = band.pinned_json(args.edge_development_receipt, band.DEVELOPMENT_PIN)
    held = band.pinned_json(args.held_band_receipt, HELD_BAND_PIN)
    band.require(dev["study"] == band.STUDY and dev["decision"] == "one_band_nominated" and dev["nominee"] == "9-16"
                 and dev["eligible_bands"] == ["9-16"] and dev["bands"]["9-16"]["gate"]["passes"] is True
                 and dev["audit"]["held_worlds_used_in_selection"] is False and dev["sources_paired"] == CASES
                 and tuple(dev["fixed_seeds"]) == SEEDS and dev["development_receipt_sha256"] == band.DEVELOPMENT_PIN
                 and original["study"] == band.LEGACY_STUDY and tuple(original["seeds"]) == SEEDS
                 and held["decision"] == "held_band_pass" and held["nominee"] == "9-16"
                 and held["development_nomination_sha256"] == geometry.DEVELOPMENT_PIN
                 and held["all_nine_blinded_pages_authenticated_before_owner_orientation"] is True,
                 "the donor exchange requires the exact original development fits and independent 9–16 confirmation")
    return dev, original


def source_authority(args, development):
    geometry.owner_path(args.geometry_stage, directory=True)
    band.require(args.geometry_manifest_sha256 == donor_source.GEOMETRY_PIN,
                 "the donor owner scorer requires the original blind source geometry")
    source, cases = geometry.admit_roster(args.geometry_stage, args.geometry_manifest_sha256)
    band.require(all(band.is_hash(source[name]) and source[name] == development[previous]
                     for name, previous in ANCESTRY.items()), "donor source diverged from the original development lineage")
    overlay, eligibility = donor_source.load_worker(args.overlay_stage, args.overlay_manifest_sha256,
                                                      args.geometry_manifest_sha256, cases)
    band.require(overlay["geometry_roster_sha256"] == source["roster_sha256"]
                 and overlay["original_owner_key_sha256"] == source["key_sha256"],
                 "the blind donor overlay does not bind the exact original geometry and orientation commitment")
    return source, cases, eligibility


def fit_authority(seed, development, original, args, source, eligible_count):
    key = str(seed)
    claims = {"study": WORKER_STUDY, "phase": "blind_exchange", "seed": seed, "array_index": SEEDS.index(seed),
              "paired_components": CASES, "eligible_components": eligible_count, "layers": list(LAYERS),
              "worlds_per_case": WORLDS, "mirrors_per_world": MIRRORS, "protocol_sha256": PROTOCOL_PIN,
              "geometry_manifest_sha256": args.geometry_manifest_sha256, "wire_sha256": source["wire_sha256"],
              "overlay_manifest_sha256": args.overlay_manifest_sha256, "held_band_receipt_sha256": HELD_BAND_PIN,
              "development_receipt_sha256": geometry.DEVELOPMENT_PIN,
              "archived_worker_tape_sha256": development["worker_tape_sha256_by_seed"][key],
              "source_checkpoint_sha256": development["worker_source_checkpoint_sha256_by_seed"][key],
              "adapter_sha256": original["references_sha256_by_seed"][key]["adapter_sha256"],
              **dict.fromkeys(FLAGS, True)}
    band.require(all(band.is_hash(claims[name]) for name in ("archived_worker_tape_sha256", "source_checkpoint_sha256",
                                                           "adapter_sha256")), "original fit commitments are missing")
    return claims


def archived_stock(path, claims, development, cases):
    tape = band.pinned_json(path, claims["archived_worker_tape_sha256"], private=True)
    expected = {"study": band.WORKER_STUDY, "phase": "full", "seed": claims["seed"], "paired_components": CASES,
                "adapter_sha256": claims["adapter_sha256"], "source_checkpoint_sha256": claims["source_checkpoint_sha256"],
                "stock_logits_exact": True, "stock_margins_exact": True, "archived_global_margins_exact": True,
                **{name: development[name] for name in ("layout_manifest_sha256", "layout_wire_sha256", "boundary_sha256")}}
    band.require(all(tape.get(name) == value and type(tape[name]) is type(value) for name, value in expected.items())
                 and type(tape["records"]) is list and len(tape["records"]) == CASES,
                 "archived development stock lost its exact fit identity, fidelity or source lineage")
    stock = []
    for row, case in zip(tape["records"], cases, strict=True):
        band.require(row["id"] == case["id"] and row["width"] == case["width"]
                     and row["senders"] == len(case["anchor"]) + len(case["evidence"])
                     and row["receivers"] == case["width"] - case["receiver"]
                     and type(row["worlds"]) is list and len(row["worlds"]) == WORLDS,
                     "archived development stock changed the blind family, geometry or world order")
        stock.append([band.finite_pair(world["margins"]["native_stock"]) for world in row["worlds"]])
    return stock


def dose_audit(record, receiver_rows):
    band.require(type(record) is dict and set(record) == set(DOSE_KEYS)
                 and all(type(value) is int and 0 <= value <= receiver_rows for value in record.values())
                 and record["receiver_rows"] == receiver_rows, "sham dose counts do not cover the exact registered rows")
    nonzero, zero, parallel, failed, rotatable, issued, dose, result, both = (record[key] for key in DOSE_KEYS[1:])
    band.require(nonzero + zero == receiver_rows and parallel + failed + issued == nonzero and rotatable == issued
                 and max(dose + result - nonzero, parallel + failed) <= both <= min(dose, result) <= nonzero
                 and max(dose, result) <= nonzero,
                 "post-projection sham counts have incompatible zero, direction or matched-dose totals")
    return record


def accumulate(total, increment):
    for name in DOSE_KEYS:
        total[name] += increment[name]


def collect_tape(tape, claims, cases, eligibility, stock, true_panel, sham_panel):
    job = tape["job_id"]
    band.require(set(tape) == {*claims, "job_id", "records"}
                 and all(tape.get(name) == value and type(tape[name]) is type(value) for name, value in claims.items())
                 and type(job) is str and re.fullmatch(r"[1-9][0-9]*", job) is not None
                 and type(tape["records"]) is list and len(tape["records"]) == CASES,
                 "the donor worker changed its registered fit, run identity, roster or exact fidelity flags")
    dose = dict.fromkeys(DOSE_KEYS, 0)
    for family, (row, case, admit, reference) in enumerate(zip(tape["records"], cases, eligibility, stock, strict=True)):
        receivers = case["width"] - case["receiver"]
        band.require(set(row) == {"id", "width", "receivers", "eligible", "stock", "exchange"}
                     and row["id"] == case["id"] == admit["id"] and type(row["width"]) is int and row["width"] == case["width"]
                     and type(row["receivers"]) is int and row["receivers"] == receivers
                     and row["eligible"] is admit["eligible"]
                     and type(row["stock"]) is list and len(row["stock"]) == WORLDS,
                     "the donor worker row changed the committed blind geometry, stock or eligibility order")
        band.require(all(band.signed_words(current) == band.signed_words(historical)
                         for current, historical in zip(row["stock"], reference, strict=True)),
                     "donor worker stock changed its signed archived margin words or blind world order")
        exchange = row["exchange"]
        if not admit["eligible"]:
            band.require(exchange is None, "an ineligible anonymous family acquired treatment outcomes")
            continue
        band.require(type(exchange) is list and len(exchange) == WORLDS
                     and all(type(donors) is list and len(donors) == WORLDS for donors in exchange),
                     "the donor worker did not cover all ordered recipient and donor worlds")
        receiver_rows = receivers * MIRRORS * len(LAYERS)
        for r, donors in enumerate(exchange):
            for d, cell in enumerate(donors):
                band.require(type(cell) is dict and set(cell) == {"true", "sham", "post_projection"},
                             "an ordered donor cell is incomplete or includes unregistered data")
                true, sham = [band.finite_pair(cell[arm]) for arm in ("true", "sham")]
                if r == d:
                    band.require(cell["post_projection"] is None
                                 and band.signed_words(true) == band.signed_words(sham) == band.signed_words(reference[r]),
                                 "a same-world donor cell did not exactly replay archived stock")
                else:
                    accumulate(dose, dose_audit(cell["post_projection"], receiver_rows))
                true_panel[family, r, d] = true
                sham_panel[family, r, d] = sham
    return job, dose


def read_orientation(args, source, cases, eligibility):
    rows, parent_width = donor_source.source_layout(args.layout_stage, source)
    band.require(len({row["family"] for row in rows}) == CASES,
                 "the authenticated owner key lacks the complete distinct development family roster")
    roles, signs = [], []
    for row, case, admit in zip(rows, cases, eligibility, strict=True):
        _, _, _, anonymous_order, expected = band.source_record(row)
        band.require(donor_source.evaluate(case, row, parent_width) == admit,
                     "the blind eligibility bit differs from exact owner gold-span and causal geometry")
        roles.append([anonymous_order.index(role) for role in band.WORLDS])
        signs.append([2 * index - 1 for index in expected["changed"]])
    return roles, signs


def fidelity_report(by_seed):
    total = dict.fromkeys(DOSE_KEYS, 0)
    for fit in by_seed.values():
        accumulate(total, fit)

    def summarize(values):
        nonzero = values["nonzero_rows"]
        return {**values, "both_norms_matched_rate": values["both_norms_matched_rows"] / nonzero if nonzero else None,
                "rotatable_rate": values["rotatable_rows"] / nonzero if nonzero else None}

    nonzero = total["nonzero_rows"]
    checks = {"nonzero_rows_present": nonzero > 0,
              "both_norms_matched_at_least_99_percent": 100 * total["both_norms_matched_rows"] >= 99 * nonzero > 0,
              "rotatable_at_least_95_percent": 100 * total["rotatable_rows"] >= 95 * nonzero > 0}
    return {"passed": all(checks.values()), "checks": checks, "global": summarize(total),
            "by_seed": {seed: summarize(values) for seed, values in by_seed.items()},
            "scope": "all ordered distinct-world donor shams over registered receivers, both mirrors and eight layers",
            "relative_norm_tolerance": .01, "minimum_both_norms_matched_rate": .99, "minimum_rotatable_rate": .95}


def reduce(args):
    dev, original = public_authority(args)
    geometry.owner_path(args.stage, directory=True)
    geometry.owner_path(args.archived_band_stage, directory=True)
    entries = tape_manifest(args.tape_manifest, args.tape_manifest_sha256)
    # Authenticate all three worker files before taking any owner role from the layout.
    tapes = {seed: band.pinned_json(args.stage / tape_name(seed), entries[tape_name(seed)], private=True) for seed in SEEDS}
    source, cases, eligibility = source_authority(args, dev)
    eligible = np.array([row["eligible"] for row in eligibility], dtype=bool)
    stock = np.empty((CASES, len(SEEDS), WORLDS, MIRRORS), dtype=np.float64)
    shape = (CASES, len(SEEDS), WORLDS, WORLDS, MIRRORS)
    true, sham = np.full(shape, np.nan), np.full(shape, np.nan)
    jobs, dose, archive_pins, adapter_pins, checkpoint_pins = {}, {}, {}, {}, {}
    for fit, seed in enumerate(SEEDS):
        key = str(seed)
        claims = fit_authority(seed, dev, original, args, source, int(eligible.sum()))
        reference = archived_stock(args.archived_band_stage / band.tape_names(seed)[0], claims, dev, cases)
        stock[:, fit] = reference
        jobs[key], dose[key] = collect_tape(tapes.pop(seed), claims, cases, eligibility, reference, true[:, fit], sham[:, fit])
        archive_pins[key] = claims["archived_worker_tape_sha256"]
        adapter_pins[key] = claims["adapter_sha256"]
        checkpoint_pins[key] = claims["source_checkpoint_sha256"]
    band.require(len(set(jobs.values())) == len(SEEDS), "the three donor workers must have distinct Slurm job IDs")
    expected_jobs = args.job_ids
    band.require(expected_jobs is None or tuple(jobs.values()) == tuple(expected_jobs),
                 "donor workers do not match the externally specified Slurm task IDs")

    role, signs = read_orientation(args, source, cases, eligibility)
    dose_report = fidelity_report(dose)
    results = metrics.score(true, sham, role, signs, eligible, stock, technical_fidelity_pass=dose_report["passed"])
    return {"study": STUDY, "scope": "original development families only", "nominee": "9-16", **results,
            "held_input_opened": False, "answer_orientation_opened_after_three_blind_tapes_validated": True,
            "native_exact_flags_attested_by_worker": dict.fromkeys(FLAGS, True),
            "archived_signed_stock_words_independently_replayed_by_owner": True, "fidelity": dose_report,
            "protocol_sha256": PROTOCOL_PIN, "development_receipt_sha256": geometry.DEVELOPMENT_PIN,
            "edge_development_receipt_sha256": band.DEVELOPMENT_PIN, "held_band_receipt_sha256": HELD_BAND_PIN,
            "tape_manifest_sha256": args.tape_manifest_sha256,
            "tape_sha256_by_seed": {str(seed): entries[tape_name(seed)] for seed in SEEDS},
            "geometry_manifest_sha256": args.geometry_manifest_sha256, "geometry_roster_sha256": source["roster_sha256"],
            "overlay_manifest_sha256": args.overlay_manifest_sha256, "owner_key_sha256": source["key_sha256"],
            "archived_worker_tape_sha256_by_seed": archive_pins, "adapter_sha256_by_seed": adapter_pins,
            "source_checkpoint_sha256_by_seed": checkpoint_pins, "jobs_by_seed": jobs,
            "job_ids_matched_external_roster": expected_jobs is not None,
            "owner_grader_sha256": band.file_pin(Path(__file__)), "metric_implementation_sha256": band.file_pin(Path(metrics.__file__))}


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("stage", "tape-manifest", "geometry-stage", "overlay-stage", "layout-stage", "archived-band-stage",
                 "protocol", "development-receipt", "edge-development-receipt", "held-band-receipt", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("tape-manifest", "geometry-manifest", "overlay-manifest"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--job-ids", nargs=len(SEEDS), help="exact Slurm task job IDs in 731201/731211/731221 order")
    args = parser.parse_args()
    geometry.owner_path(args.out.parent, directory=True)
    band.require(not args.out.exists() and not args.out.is_symlink(), "the donor aggregate needs a fresh owner output")
    result = reduce(args)
    with TemporaryDirectory(prefix=".pending-fixed-route-owner-", dir=args.out.parent) as temporary:
        draft = Path(temporary) / args.out.name
        geometry.write(draft, result)
        os.link(draft, args.out)


if __name__ == "__main__":
    main()
