"""Owner-only verification and aggregate analysis for the Natural Questions span intervention."""

from argparse import ArgumentParser
from hashlib import file_digest
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

import native_contract as native
import review_stock as old
import run_source_span as worker
import span_statistics as stats


STUDY = "kam-nq-source-span-transport-development-result-v1"
FITS = set(map(str, stats.FITS))
TAPE_IDENTITY = ("seed", "arm", "age", "protocol_sha256", "wire_sha256", "stock_review_sha256",
                 "range_capsule_sha256", "range_receipt_sha256")
GEOMETRY = ("row_count", "changed_rows", "frobenius", "radial_cosine")
SCORE_TOLERANCE = 32. * np.finfo(np.float64).eps


require = worker.require
exact_keys = worker.exact_keys


def verify_receipt(value, expected):
    require(exact_keys(value, expected) and worker.matches(value, expected),
            "native span worker/canary receipt or exact replay flags differ")


def read_roster(args):
    for path in (args.stage, args.output_root, args.out.parent, args.wire.parent, args.range_capsule.parent,
                 args.range_receipt.parent, args.stock_review.parent):
        native.owner_dir(path)
    require(not os.path.lexists(args.out), "the owner aggregate already exists")
    native.signed(args.protocol, worker.PROTOCOL, bytes_out=False)
    native.signed(args.stage / "SOURCE.sha256", args.source_manifest_sha256, bytes_out=False)
    wire = native.read_json(args.wire, worker.ORIGINAL_WIRE, private=True)
    ranges = native.read_json(args.range_capsule, args.range_capsule_sha256, private=True)
    receipt = native.read_json(args.range_receipt, args.range_receipt_sha256, private=True)
    cases = worker.admit_ranges(ranges, receipt, wire, args.range_capsule_sha256)
    stock_lineage = {
        "protocol_sha256": old.PROTOCOL_SHA256, "source_manifest_sha256": args.source_manifest_sha256,
        "wire_sha256": worker.ORIGINAL_WIRE, "fit_authority_sha256": native.FIT_AUTHORITY_SHA256,
        "runtime_sha256": native.ARCHIVED_RUNTIME_SHA256,
    }
    prior = native.read_json(args.stock_review, worker.ORIGINAL_REVIEW, private=True)
    require(worker.matches(prior, {**stock_lineage, "study": old.STUDY, "source_articles": worker.ARTICLES,
                                    "development_only": True, "edit_continuations_run": False})
            and prior["native_stock_score"]["passed"] is True,
            "original stock review did not pass or differs from the frozen worker source")
    fits = prior["fit_receipts"]
    require(exact_keys(fits, FITS), "original stock review does not bind the exact fixed fits")
    old_jobs = [fit[name] for fit in fits.values() for name in ("job_id", "canary_job_id")]
    require(all(map(old.job_id, old_jobs)) and len(set(old_jobs)) == 2 * len(FITS),
            "original fit and canary scheduler records were not distinct")
    lineage = {
        **stock_lineage, "protocol_sha256": worker.PROTOCOL, "stock_protocol_sha256": old.PROTOCOL_SHA256,
        "stock_review_sha256": worker.ORIGINAL_REVIEW,
        "stock_canaries_sha256": {label: item["canary_sha256"] for label, item in fits.items()},
        "range_capsule_sha256": args.range_capsule_sha256, "range_receipt_sha256": args.range_receipt_sha256,
        "archive_manifest_sha256": ranges["archive_manifest_sha256"],
        "archive_fixture_sha256": ranges["archive_fixture_sha256"],
        "native_precision": native.REFERENCE_PRECISION, "source_articles": worker.ARTICLES,
    }
    return cases, lineage, stock_lineage, fits, old_jobs, receipt


def load_worker_archives(root, refs, cases, lineage, past, old_jobs):
    require(len(refs) == len(FITS), "exactly three committed native span and canary executions are required")
    require(len({row[0] for row in refs}) == len(refs) and {row[0] for row in refs} == FITS,
            "seed arguments must cover each registered fit once")
    known_jobs = set(old_jobs)
    tapes, tape_headers, sealed = {}, {}, {}
    for label, exec_sha, exec_job, canary_sha, canary_job in refs:
        require(all(old.pin(item) for item in (exec_sha, canary_sha)) and exec_job != canary_job
                and all(old.job_id(job) and job not in known_jobs for job in (exec_job, canary_job)),
                "a native span or canary scheduler commitment is invalid or duplicated")
        known_jobs.update((exec_job, canary_job))
        seed, fit = int(label), past[label]
        meta = {**lineage, "study": worker.STUDY, "seed": seed, "arm": worker.ARM, "age": worker.AGE,
                "stock_execution_sha256": fit["execution_sha256"], "stock_native_rows_sha256": fit["native_rows_sha256"],
                "checkpoint_sha256": fit["checkpoints_sha256"][worker.ARM][str(worker.AGE)]}
        canary_dir, score_dir = (root / f"{name}-{label}" for name in ("span-canary", "span"))
        for directory in (canary_dir, score_dir):
            native.owner_dir(directory)
        canary = native.read_json(canary_dir / "execution.safe.json", canary_sha, private=True)
        verify_receipt(canary, worker.seal_receipt(
            {**meta, "phase": "canary", "job_id": canary_job, "canary_sha256": None},
            worker.extremes(cases), len(cases), None))
        result = native.read_json(score_dir / "execution.safe.json", exec_sha, private=True)
        tape_sha = result.get("score_tape_sha256") if type(result) is dict else None
        require(old.pin(tape_sha), "native span execution has no sealed score tape")
        verify_receipt(result, worker.seal_receipt(
            {**meta, "phase": "span", "job_id": exec_job, "canary_sha256": canary_sha},
            range(len(cases)), len(cases), tape_sha))
        tapes[seed] = native.signed(score_dir / "span-scores.private.json", tape_sha, private=True)
        tape_headers[seed] = {"study": worker.TAPE, **{name: meta[name] for name in TAPE_IDENTITY}}
        sealed[label] = {"execution_sha256": exec_sha, "execution_job": exec_job,
                         "canary_sha256": canary_sha, "canary_job": canary_job, "score_tape_sha256": tape_sha,
                         "checkpoint_sha256": meta["checkpoint_sha256"]}
    return tapes, tape_headers, sealed


def check_score(value, target_tokens):
    require(exact_keys(value, old.METRICS)
            and all(type(score) is float and math.isfinite(score) and score <= 0. for score in value.values()),
            "invalid finite nonpositive fixed-target likelihood summaries")
    first, mean, total = (value[name] for name in ("first", "mean", "summed"))
    require(math.isclose(mean * target_tokens, total, rel_tol=SCORE_TOLERANCE, abs_tol=SCORE_TOLERANCE)
            and total <= first + SCORE_TOLERANCE * max(1., abs(first))
            and (target_tokens != 1 or first == mean),
            "mean, first token and total do not describe the same fixed answer")


def check_geometry(value, count):
    require(exact_keys(value, GEOMETRY)
            and type(value["row_count"]) is int and value["row_count"] == count
            and type(value["changed_rows"]) is int and 0 <= value["changed_rows"] <= count,
            "native row bank does not match the original source positions")
    norm, cosine = value["frobenius"], value["radial_cosine"]
    require(type(norm) is float and math.isfinite(norm) and norm >= 0.
            and (cosine is None or (type(cosine) is float and math.isfinite(cosine) and -1. <= cosine <= 1.))
            and (norm != 0. or cosine is None) and (value["changed_rows"] > 0 or norm == 0.),
            "invalid physical bank displacement or radial cosine")


def close(value, reference):
    return math.isclose(value, reference, rel_tol=2e-12, abs_tol=1e-12)


def check_bank_symmetry(geometry):
    for cut in worker.CUTS:
        entry = geometry[cut]
        for host in worker.HOSTS:
            values = entry[host]
            a, b, union = (values[key] for key in worker.SETS)
            require(union["changed_rows"] == a["changed_rows"] + b["changed_rows"]
                    and close(union["frobenius"], math.hypot(a["frobenius"], b["frobenius"])),
                    "disjoint W/C bank shifts do not form the union")
        first, second = (entry[host] for host in worker.HOSTS)
        require(all(first[key]["changed_rows"] == second[key]["changed_rows"]
                    and close(first[key]["frobenius"], second[key]["frobenius"]) for key in worker.SETS),
                "opposite directions are not a permutation of the same two native bank tensors")


def materialize_scores(tapes, headers, original, cases):
    require(set(tapes) == set(headers) == set(original) == set(stats.FITS), "the exact three sealed fit tapes are required")
    dimensions = (len(cases), len(stats.FITS), len(worker.HOSTS))
    stocks = {name: np.empty(dimensions, dtype=np.float64) for name in old.METRICS}
    edited_shape = (*dimensions[:2], len(worker.CUTS), len(worker.HOSTS), len(worker.SETS))
    edited = {name: np.empty(edited_shape, dtype=np.float64) for name in old.METRICS}
    physical = np.empty((*edited_shape, len(GEOMETRY)), dtype=np.float64)
    for f, seed in enumerate(stats.FITS):
        tape = tapes[seed]
        header = headers[seed]
        require(exact_keys(tape, (*header, "rows")) and worker.matches(tape, header)
                and type(tape["rows"]) is list and len(tape["rows"]) == len(cases) == len(original[seed]),
                "native score tape metadata, article count or original stock roster differs")
        for i, (case, row, archived) in enumerate(zip(cases, tape["rows"], original[seed], strict=True)):
            require(exact_keys(row, ("id", "stock", "cuts")) and row["id"] == case.row["id"]
                    and exact_keys(row["stock"], worker.HOSTS) and exact_keys(row["cuts"], worker.CUTS),
                    "native score tape lost the precise opaque article order, cut or host")
            positions = case.positions
            counts = dict(zip(worker.SETS, map(len, (positions.witness, positions.control, positions.union)), strict=True))
            geometry = {cut: {host: {} for host in worker.HOSTS} for cut in worker.CUTS}
            for h, host in enumerate(worker.HOSTS):
                stock = row["stock"][host]
                check_score(stock, len(case.row["target"]))
                require(old.same_tree(stock, archived[host]), "native stock score differs from its original sealed archive")
                for metric in old.METRICS:
                    stocks[metric][i, f, h] = stock[metric]
                for c, cut in enumerate(worker.CUTS):
                    require(exact_keys(row["cuts"][cut], worker.HOSTS)
                            and exact_keys(row["cuts"][cut][host], worker.SETS), "an exact crossed cut/host/source set is missing")
                    for a, group in enumerate(worker.SETS):
                        result = row["cuts"][cut][host][group]
                        require(exact_keys(result, ("score", "geometry")), "unexpected crossed arm payload")
                        value, dose = result["score"], result["geometry"]
                        check_score(value, len(case.row["target"]))
                        check_geometry(dose, counts[group])
                        geometry[cut][host][group] = dose
                        if cut == "embedding" and group == "union":
                            require(old.same_tree(value, row["stock"][worker.HOSTS[1-h]]),
                                    "embedding union scores do not equal the opposite stock")
                        for metric in old.METRICS:
                            edited[metric][i, f, c, h, a] = value[metric]
                        physical[i, f, c, h, a] = [np.nan if dose[name] is None else dose[name] for name in GEOMETRY]
            check_bank_symmetry(geometry)
    return stocks, edited, physical


def summarize_geometry(values):
    def describe(matrix):
        result = {}
        for m, key in enumerate(GEOMETRY):
            all_cells = matrix[:, :, m]
            observed = all_cells[np.isfinite(all_cells)]
            by_fit = {}
            for f, seed in enumerate(stats.FITS):
                valid_fit = all_cells[:, f][np.isfinite(all_cells[:, f])]
                by_fit[str(seed)] = float(valid_fit.mean()) if len(valid_fit) else None
            result[key] = {
                "observed_article_fit_cells": len(observed), "undefined_article_fit_cells": all_cells.size - len(observed),
                "mean": float(observed.mean()) if len(observed) else None,
                "p0_p50_p95_p100": np.quantile(observed, [0., .5, .95, 1.]).tolist() if len(observed) else None,
                "means_by_fit": by_fit,
            }
        return result

    return {"unit": "descriptive_article_fit_cell", "frobenius": "represented_donor_minus_host",
            "radial_cosine": "relative_to_host_bank", "cuts": {
                cut: {host: {group: describe(values[:, :, c, h, a]) for a, group in enumerate(worker.SETS)}
                      for h, host in enumerate(worker.HOSTS)} for c, cut in enumerate(worker.CUTS)}}


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    cases, lineage, stock_lineage, fits, jobs, ranges = read_roster(args)
    raw, headers, linked = load_worker_archives(args.output_root, args.fit, cases, lineage, fits, jobs)
    authority = native.fit_authority(args.fit_authority)
    rows = [case.row for case in cases]
    original_refs = [(label, fit["execution_sha256"], fit["job_id"]) for label, fit in fits.items()]
    original_payloads, original_receipts = old.load_attested(args.stage, original_refs, stock_lineage, authority, len(rows))
    require(old.same_tree(original_receipts, fits), "original receipts or stock canaries do not replay the archived review")
    originals = {}
    for seed, payload in original_payloads.items():
        decoded = old.decode_fit(payload, rows)
        originals[seed] = [{host: dict(zip(old.METRICS, decoded[worker.ARM, worker.AGE, index][host].scores, strict=True))
                            for host in worker.HOSTS} for index in range(len(rows))]
    stocks, edits, physical = materialize_scores({seed: json.loads(tape) for seed, tape in raw.items()},
                                                 headers, originals, cases)
    result = stats.analyze(stocks, edits)
    native.write_once(args.out, {
        "study": STUDY, **lineage, "arm": worker.ARM, "age": worker.AGE, "development_only": True,
        "held_confirmation_run": False, "article_scores_or_activations_exported": False, "fit_receipts": linked,
        "source_geometry": {key: ranges[key] for key in ("articles", "articles_by_width", "span_pairs_total", "mean_witness_tokens")},
        "article_geometry_filter_used": False, "source_replacement_words_exact": True,
        "archive_stock_summaries_exact": True, "embedding_union_full_words_exact": True,
        "embedding_union_likelihood_checks": len(cases) * len(stats.FITS) * len(worker.HOSTS),
        "physical_geometry": summarize_geometry(physical), **result,
    })
    with args.out.open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), args.out.name)


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("stage", "output-root", "out", "protocol", "wire", "stock-review", "fit-authority",
                 "range-capsule", "range-receipt"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("source-manifest-sha256", "range-capsule-sha256", "range-receipt-sha256"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--fit", nargs=5, action="append", required=True,
                     metavar=("SEED", "SPAN_EXEC_SHA", "SPAN_JOB", "CANARY_EXEC_SHA", "CANARY_JOB"))
    run(cli.parse_args())


if __name__ == "__main__":
    main()
