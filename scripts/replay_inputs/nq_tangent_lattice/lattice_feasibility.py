"""Aggregate signed BF16 impossibility certificates on the frozen centered NQ source."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest
import os
from pathlib import Path

import numpy as np
import torch

import development_gate as gate
import feasibility as centered
import native_contract as native
import review_stock as old
import tangent_geometry as geometry
from lattice_bound import DIRECTION_MINIMUM, DOSE_MULTIPLIER, certify, require, word_steps
from run_upstream_stock import HIDDEN, admit_wire


STUDY = "kam-nq-centered-bf16-direction-lattice-v1"
CENTERED_RECEIPT_SHA256 = "d96b0570333127e14dcfea06b0888c5f6283f8be008c2b83eb0855c66a8d164b"
CENTERED_WORKER_SHA256 = "db958a4e184fd91d2207401068ba97939e6543c1228da720082b515a1d789302"
CENTERED_GEOMETRY_SHA256 = "2c0e0444480a73729ce75cf6326c948e0d561678377801a176dc65ead27fd920"
ROLES = ("v_plus", "v_minus", "z_plus", "z_minus")
EVALUATED = "four_signed_edits_evaluated"
EXPECTED_EVALUATED = 594


def targets_for_article(cells, gaussian):
    """Reuse only the registered native-write dose and representational prechecks."""
    require(len(cells) == len(centered.STATES), "article lost original checkpoint states")
    max_write = max(geometry.length(stock.outgoing.double() - stock.incoming.double()) for stock, _, _ in cells)
    if max_write == 0.:
        return None, (("zero_native_write", None),) * len(cells)
    target = geometry.REFERENCE_FRACTION * max_write
    prepared = []
    for stock, removed, sham in cells:
        basis, reason = geometry.unit_tangents(stock.outgoing, removed, sham, gaussian)
        if reason is not None:
            prepared.append((reason, None))
            continue
        _, evidence, control, cap = basis
        if target > cap:
            prepared.append(("insufficient_tangent_cap", None))
            continue
        prepared.append((EVALUATED, (evidence, -evidence, control, -control)))
    return target, prepared


def role_summary(records):
    values = np.asarray([item.upper_signed_alignment for item in records], dtype=np.float64)
    affordable = np.asarray([item.affordable_coordinates for item in records], dtype=np.float64)
    require(len(values) > 0 and bool(np.isfinite(values).all()), "a signed role has no finite certificates")
    probabilities = [0., .05, .25, .5, .75, .95, 1.]
    certified = sum(item.below_threshold for item in records)
    return {"cells_certified_impossible": certified, "cells_unresolved": len(values) - certified,
            "quantile_probabilities": probabilities,
            "upper_signed_alignment_quantiles": np.quantile(values, probabilities).tolist(),
            "affordable_coordinates_quantiles": np.quantile(affordable, probabilities).tolist()}


def article_ceiling(by_band, required, required_each):
    count = sum(by_band.values())
    return {"at_most_articles": count, "at_most_articles_by_width": dict(by_band),
            "required_articles": required, "required_each_band": required_each,
            "coverage_gate_certified_impossible": count < required or min(by_band.values()) < required_each}


def assess(rows, tapes, prior):
    require(len(rows) == centered.FROZEN_ARTICLES and set(tapes) == set(gate.SEEDS), "incomplete original stock roster")
    decoded = {seed: centered.cells_for_fit(tapes[seed], rows) for seed in gate.SEEDS}
    categories, eligible_by_fit = Counter(), Counter(dict.fromkeys(map(str, gate.SEEDS), 0))
    cell_histogram = Counter(dict.fromkeys(map(str, range(5)), 0))
    roles = {role: [] for role in ROLES}
    checked_width = Counter(dict.fromkeys(gate.BANDS, 0))
    keep_cap, drop_cap, ruled_out_by_band = (Counter(dict.fromkeys(gate.BANDS, 0)) for _ in range(3))
    for ordinal, row in enumerate(rows):
        band = gate.BANDS[int(row["prompt_width"] > 4096)]
        source = [decoded[seed][arm, age, ordinal] for seed, arm, age in centered.STATES]
        gaussian = geometry.article_gaussian(centered.PROTOCOL_SHA256, row["id"], HIDDEN)
        target, directed = targets_for_article(source, gaussian)
        eligible, ruled_out = 0, False
        for (seed, _, _), (stock, _, _), (category, directions) in zip(centered.STATES, source, directed, strict=True):
            categories[category] += 1
            if category != EVALUATED:
                continue
            require(target is not None and directions is not None, "registered evaluated cell lacks a dose or signed direction")
            eligible_by_fit[str(seed)] += 1
            eligible += 1
            spacings = word_steps(stock.outgoing)
            results = [certify(direction.numpy(), spacings, target) for direction in directions]
            for role, result in zip(ROLES, results, strict=True):
                roles[role].append(result)
            failures = sum(result.below_threshold for result in results)
            cell_histogram[str(failures)] += 1
            ruled_out = ruled_out or failures > 0
        checked_width[band] += int(eligible == len(centered.STATES))
        keep_cap[band] += int(eligible == len(centered.STATES) and not ruled_out)
        drop_cap[band] += int(not ruled_out)
        ruled_out_by_band[band] += int(ruled_out)
    original_fit_census = {seed: record["within_tangent_cap"] for seed, record in prior["cell_eligible_by_fit"].items()}
    require(categories == prior["cell_precondition_categories"] and eligible_by_fit == original_fit_census
            and categories[EVALUATED] == EXPECTED_EVALUATED == sum(cell_histogram.values())
            and sum(checked_width.values()) == prior["article_funnel"]["within_tangent_cap"]
            and sum(categories.values()) == len(rows) * len(centered.STATES),
            "signed lattice checker did not reproduce the original whole-article and 594-cell source")
    limits = prior["geometry"]
    thresholds = limits["required_articles"], limits["required_each_band"]
    require(thresholds == (gate.PHYSICAL_REQUIRED, gate.PHYSICAL_PER_BAND), "registered article gate thresholds changed")
    return {"articles": len(rows), "states_per_article": len(centered.STATES), "registered_evaluated_cells": EXPECTED_EVALUATED,
            "other_cells_unevaluated": len(rows) * len(centered.STATES) - EXPECTED_EVALUATED,
            "signed_alignment_minimum": DIRECTION_MINIMUM, "maximum_dose_multiple": DOSE_MULTIPLIER,
            "original_precondition_replay": dict(categories), "registered_cells_by_fit": dict(eligible_by_fit),
            "certified_impossible_sign_count_per_cell": dict(cell_histogram),
            "cells_with_at_least_one_signed_impossibility": EXPECTED_EVALUATED - cell_histogram["0"],
            "signed_roles": {role: role_summary(values) for role, values in roles.items()},
            "articles_with_all_cells_originally_evaluated_by_width": dict(checked_width),
            "articles_with_a_certified_impossible_sign_by_width": dict(ruled_out_by_band),
            "original_cap_preserved": article_ceiling(keep_cap, *thresholds),
            "original_cap_dropped_and_unexamined_cells_unresolved": article_ceiling(drop_cap, *thresholds)}


@torch.inference_mode()
def run(args):
    for folder in (args.stage, args.wire.parent, args.prior_review.parent, args.centered_receipt.parent, args.out.parent):
        native.owner_dir(folder)
    require(args.protocol_sha256 not in (centered.PROTOCOL_SHA256, old.PROTOCOL_SHA256) and not os.path.lexists(args.out),
            "a separately sealed lattice prospect and fresh aggregate path are required")
    native.signed(args.protocol, args.protocol_sha256, bytes_out=False)
    native.signed(args.centered_protocol, centered.PROTOCOL_SHA256, bytes_out=False)
    native.signed(Path(centered.__file__), CENTERED_WORKER_SHA256, bytes_out=False)
    native.signed(Path(geometry.__file__), CENTERED_GEOMETRY_SHA256, bytes_out=False)
    native.signed(args.stage / "SOURCE.sha256", args.source_manifest_sha256, bytes_out=False)
    stock_lineage = {"protocol_sha256": old.PROTOCOL_SHA256, "source_manifest_sha256": args.source_manifest_sha256,
                     "wire_sha256": args.wire_sha256, "runtime_sha256": native.ARCHIVED_RUNTIME_SHA256,
                     "fit_authority_sha256": native.FIT_AUTHORITY_SHA256}
    reference = native.read_json(args.centered_receipt, CENTERED_RECEIPT_SHA256, private=True)
    require(reference["study"] == centered.STUDY and reference["protocol_sha256"] == centered.PROTOCOL_SHA256
            and reference["prior_review_sha256"] == centered.PRIOR_REVIEW_SHA256 and reference["development_only"] is True
            and reference["original_stock"] == stock_lineage
            and reference["centered_physical_gate_passed"] is reference["model_forward_run"] is
                reference["saved_score_values_accessed"] is reference["continuation_plan_written"] is False
            and reference["cell_precondition_categories"][EVALUATED] == EXPECTED_EVALUATED
            and all(reference["represented_cell_failures"][name] == EXPECTED_EVALUATED for name in ("direction", "midpoint")),
            "the frozen physical-only centered stop or stock lineage differs")
    rows = admit_wire(native.read_json(args.wire, args.wire_sha256, private=True), old.PROTOCOL_SHA256)
    prior = native.read_json(args.prior_review, centered.PRIOR_REVIEW_SHA256, private=True)
    previous_stop = centered.admit_prior(prior, stock_lineage, rows)
    require(previous_stop == reference["prior_physical_stop"], "the original owner stock stop differs from centered authority")
    authority = native.fit_authority(args.fit_authority)
    torch.set_num_threads(1)
    raw, receipts = old.load_attested(args.stage, args.fit, stock_lineage, authority, len(rows))
    fit_receipts = {str(seed): fit for seed, fit in receipts.items()}
    require(centered.same_tree(fit_receipts, prior["fit_receipts"]) and centered.same_tree(fit_receipts, reference["fit_receipts"]),
            "the original fit, stock or canary bytes differ from the frozen reviews")
    safe = assess(rows, raw, reference)
    native.write_once(args.out, {"study": STUDY, "protocol_sha256": args.protocol_sha256, "original_stock": stock_lineage,
                               "centered_protocol_sha256": centered.PROTOCOL_SHA256, "centered_receipt_sha256": CENTERED_RECEIPT_SHA256,
                               "centered_worker_sha256": CENTERED_WORKER_SHA256, "centered_geometry_sha256": CENTERED_GEOMETRY_SHA256,
                               "prior_review_sha256": centered.PRIOR_REVIEW_SHA256, "fit_receipts": fit_receipts,
                               "development_only": True, "model_forward_run": False, "saved_score_values_accessed": False,
                               "edits_or_plans_issued": False, "cpu": {"torch": str(torch.__version__), "numpy": np.__version__, "threads": 1},
                               **safe})
    with args.out.open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), args.out.name)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("stage", "protocol", "wire", "prior-review", "fit-authority", "centered-protocol", "centered-receipt", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("source-manifest-sha256", "protocol-sha256", "wire-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--fit", nargs=3, required=True, action="append", metavar=("SEED", "STOCK_EXECUTION_SHA", "STOCK_JOB"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
