"""Owner-only centered NQ write geometry from the original sealed stock captures."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest
from itertools import product
import os
from pathlib import Path

import numpy as np
import torch

import development_gate as gate
import native_contract as native
import review_stock as old
from run_upstream_stock import HIDDEN, admit_wire
from up_exchange import RowWrite, represented_add, same_words

from tangent_geometry import CHECKS, article_gaussian, measure_article, require


STUDY = "kam-nq-upstream-centered-write-feasibility-v1"
PROTOCOL_SHA256 = "411a78952c95ea626ab1a8ab712659db558265bae47c61b4e9bd3939111ce7ae"
PRIOR_REVIEW_SHA256 = "272005bade6e12b9980f05ce39b7f15bc859d1d8bf0ba3b3469eafd016a2354a"
FROZEN_ARTICLES = 52
PRIOR_ADMITTED = 11
STATES = tuple(product(gate.SEEDS, gate.ARMS, gate.AGES))
TERMINAL_FAILS = {"zero_native_write", "zero_outgoing_reference", "unresolved_evidence_tangent",
                  "unresolved_control_tangent", "insufficient_tangent_cap"}
PRECHECKS = ("nonzero_native_write", "tangents_resolved", "within_tangent_cap", "all_brackets_reached")
FUNNEL = (*PRECHECKS, *CHECKS)


def same_tree(value, expected):
    return native.canon(value) == native.canon(expected)


def admit_prior(prior, stock_lineage, rows):
    expected = {"study": old.STUDY, **stock_lineage, "source_articles": len(rows), "development_only": True,
                "continuation_authorized": False, "edit_continuations_run": False}
    require(type(prior) is dict and all(key in prior and same_tree(prior[key], value) for key, value in expected.items()),
            "the previously stopped owner review does not bind this exact stock wire and lineage")
    physical = prior["physical"]
    admitted = physical["admitted_articles"]
    bands = physical["admitted_by_band"]
    require(physical["passed"] is False and type(admitted) is int and admitted == PRIOR_ADMITTED < len(rows)
            and type(bands) is dict and set(bands) == set(gate.BANDS)
            and all(type(value) is int and 0 <= value <= 28 for value in bands.values()) and sum(bands.values()) == admitted,
            "earlier stock review does not preserve a physical stop")
    require(admitted < gate.PHYSICAL_REQUIRED or min(bands.values()) < gate.PHYSICAL_PER_BAND,
            "earlier capture result is inconsistent with its registered physical stop")
    return {"continuation_authorized": False, "physical_admitted_articles": admitted, "physical_admitted_by_band": bands}


def read_capture(payload, receiver, turns):
    # Scores co-reside in the sealed tape. Check only the record's key set,
    # then read the physical fields. No score value participates in this study.
    require(type(payload) is dict and set(payload) == {*old.METRICS, "incoming", "up", "outgoing", "layout"},
            "stock world record keys differ")
    layout = old.normalize_layout(payload["layout"], turns)
    tensors = tuple(payload[name] for name in ("incoming", "up", "outgoing"))
    require(all(isinstance(value, torch.Tensor) and value.device.type == "cpu" and value.dtype == torch.bfloat16
                and value.shape == (HIDDEN,) and bool(torch.isfinite(value).all()) for value in tensors),
            "invalid sealed BF16 boundary row")
    incoming, up, outgoing = tensors
    require(same_words(represented_add(incoming, up), outgoing),
            "stored outgoing row differs from the represented native addition")
    return RowWrite(0, receiver, layout, incoming, up, up, outgoing, 0.)


def cells_for_fit(records, rows):
    roster = tuple(product(gate.ARMS, gate.AGES, range(len(rows))))
    require(type(records) is list and len(records) == len(roster), "incomplete four-state article capture tape")
    cells = {}
    for received, (arm, age, ordinal) in zip(records, roster, strict=True):
        row = rows[ordinal]
        require(type(received) is dict and set(received) == {"id", "arm", "age", "worlds"} and received["id"] == row["id"]
                and received["arm"] == arm and type(received["age"]) is int and received["age"] == age,
                "stock tape lost the exact arm, checkpoint or article ordering")
        worlds = received["worlds"]
        require(type(worlds) is dict and set(worlds) == set(gate.STOCK_WORLDS), "stock tape world roles differ")
        turns = row["prompt_width"] + len(row["target"]) - 1
        intact, removed, sham = tuple(read_capture(worlds[world], row["receiver"], turns) for world in gate.STOCK_WORLDS)
        require(intact.full_layout == removed.full_layout == sham.full_layout, "stock worlds differ in native layout")
        cells[arm, age, ordinal] = (intact, removed.stock_up, sham.stock_up)
    return cells


def cell_flags(row):
    reason = row["reason"]
    require(reason is None or reason in TERMINAL_FAILS, "unknown tangent feasibility stage")
    tests = {"nonzero_native_write": reason != "zero_native_write",
             "tangents_resolved": reason in (None, "insufficient_tangent_cap"), "within_tangent_cap": reason is None,
             "all_brackets_reached": reason is None and row["all_brackets_reached"]}
    if reason is not None:
        return {**tests, **dict.fromkeys(CHECKS, False)}
    require(set(row["checks"]) == set(CHECKS) and all(type(value) is bool for value in row["checks"].values()),
            "incomplete represented tangent guard vector")
    return {**tests, **row["checks"]}


def summarize_metrics(data):
    return {name: {"defined": len(values), "mean": sum(values) / len(values),
                   "min": min(values), "max": max(values)} for name, values in data.items() if values}


def assess(rows, tapes, protocol_sha):
    require(len(rows) == FROZEN_ARTICLES and set(tapes) == set(gate.SEEDS), "expected exactly the 52 fixed captures and all fits")
    decoded = {seed: cells_for_fit(tapes[seed], rows) for seed in gate.SEEDS}
    article_funnel, individual = Counter(dict.fromkeys(FUNNEL, 0)), Counter(dict.fromkeys(FUNNEL, 0))
    failures, reason_counts = Counter(), Counter()
    represented_failures = Counter(dict.fromkeys((*CHECKS, "cap_does_not_reach_target"), 0))
    by_fit = {str(seed): Counter(dict.fromkeys(FUNNEL, 0)) for seed in gate.SEEDS}
    metrics = {}
    mask = np.zeros(len(rows), dtype=bool)
    ids, bands = [], []
    for ordinal, row in enumerate(rows):
        identifier = row["id"]
        ids.append(identifier)
        bands.append(int(row["prompt_width"] > 4096))
        gaussian = article_gaussian(protocol_sha, identifier, HIDDEN)
        target, states = measure_article([decoded[seed][arm, age, ordinal] for seed, arm, age in STATES], gaussian)
        if target is not None:
            metrics.setdefault("common_target", []).append(target)
        flag_matrix = []
        for (seed, _, _), cell in zip(STATES, states, strict=True):
            flags = cell_flags(cell)
            flag_matrix.append(flags)
            for guard, passed in flags.items():
                by_fit[str(seed)][guard] += int(passed)
            reason = cell["reason"]
            reason_counts["four_signed_edits_evaluated" if reason is None else reason] += 1
            if reason is None:
                represented_failures["cap_does_not_reach_target"] += int(not cell["all_brackets_reached"])
                for guard in CHECKS:
                    represented_failures[guard] += int(not flags[guard])
                for name, value in cell["metrics"].items():
                    if value is not None:
                        metrics.setdefault(name, []).append(value)
        nested_ok = True
        first_failure = None
        for item in FUNNEL:
            all_states = all(state[item] for state in flag_matrix)
            individual[item] += int(all_states)
            nested_ok = nested_ok and all_states
            article_funnel[item] += int(nested_ok)
            if not all_states and first_failure is None:
                first_failure = item
        failures["complete" if first_failure is None else first_failure] += 1
        mask[ordinal] = nested_ok
    geometry = gate.geometry_gate(ids, np.asarray(bands, dtype=np.int64), mask)
    require(article_funnel[FUNNEL[-1]] == failures["complete"] == int(mask.sum())
            and sum(failures.values()) == len(rows) and sum(reason_counts.values()) == len(rows) * len(STATES),
            "article, state and funnel counts do not close")
    return {"geometry": geometry, "article_funnel": dict(article_funnel), "article_guard_passes": dict(individual),
            "article_first_failures": dict(failures), "cell_precondition_categories": dict(reason_counts),
            "represented_cell_failures": dict(represented_failures), "cell_eligible_by_fit": {seed: dict(row) for seed, row in by_fit.items()},
            "represented_geometry": summarize_metrics(metrics)}


@torch.inference_mode()
def run(args):
    for path in (args.stage, args.wire.parent, args.prior_review.parent, args.out.parent):
        native.owner_dir(path)
    require(args.protocol_sha256 == PROTOCOL_SHA256 and args.prior_review_sha256 == PRIOR_REVIEW_SHA256
            and not os.path.lexists(args.out), "the exact centered prospect, prior stop and new owner result path are required")
    native.signed(args.protocol, args.protocol_sha256, bytes_out=False)
    native.signed(args.stage / "SOURCE.sha256", args.source_manifest_sha256, bytes_out=False)
    wire = native.read_json(args.wire, args.wire_sha256, private=True)
    rows = admit_wire(wire, old.PROTOCOL_SHA256)
    require(len(rows) == FROZEN_ARTICLES, "the original wire does not carry the 52 fixed articles")
    stock_lineage = {"protocol_sha256": old.PROTOCOL_SHA256, "source_manifest_sha256": args.source_manifest_sha256,
                     "wire_sha256": args.wire_sha256, "runtime_sha256": native.ARCHIVED_RUNTIME_SHA256,
                     "fit_authority_sha256": native.FIT_AUTHORITY_SHA256}
    prior = native.read_json(args.prior_review, args.prior_review_sha256, private=True)
    before = admit_prior(prior, stock_lineage, rows)
    authority = native.fit_authority(args.fit_authority)
    torch.set_num_threads(1)
    tapes, receipts = old.load_attested(args.stage, args.fit, stock_lineage, authority, len(rows))
    require(same_tree(prior["fit_receipts"], {str(seed): receipts[seed] for seed in gate.SEEDS}),
            "reviewed original fit and canary seals differ from the supplied captures")
    result = assess(rows, tapes, args.protocol_sha256)
    native.write_once(args.out, {"study": STUDY, "protocol_sha256": args.protocol_sha256, "original_stock": stock_lineage,
                               "prior_review_sha256": args.prior_review_sha256, "prior_physical_stop": before,
                               "fit_receipts": {str(seed): receipts[seed] for seed in gate.SEEDS}, "development_only": True,
                               "cpu": {"torch": str(torch.__version__), "numpy": np.__version__, "threads": 1},
                               "saved_score_values_accessed": False, "model_forward_run": False, "continuation_plan_written": False,
                               "centered_physical_gate_passed": result["geometry"]["passed"], **result})
    with args.out.open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), args.out.name)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for key in ("stage", "protocol", "wire", "fit-authority", "prior-review", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("protocol-sha256", "source-manifest-sha256", "wire-sha256", "prior-review-sha256"):
        parser.add_argument(f"--{key}", required=True)
    parser.add_argument("--fit", nargs=3, action="append", required=True, metavar=("SEED", "STOCK_EXECUTION_SHA", "STOCK_JOB"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
