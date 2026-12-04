"""Join one untouched-Llama measurement with the six exact late fitted tapes."""
from hashlib import file_digest
import json
import os
from pathlib import Path

import numpy as np

import base_role_contract as contract
import base_span_statistics as statistics
import native_contract as native
import reduce_source_span as earlier
import review_stock as old
import run_base_span as base
import run_fresh_span as fresh


STUDY = "kam-nq-frozen-base-source-span-result-v1"
require = fresh.require


def signed_roster(args, context, engineering):
    pin = context.predecessor["engineering_roster_sha256"]
    native.owner_dir(args.fitted_engineering_roster.parent)
    recorded = native.read_json(args.fitted_engineering_roster, pin, private=True)
    expected = fresh.engineering_roster(args.fitted_root, recorded["engineering_receipts"], context.common,
                                       engineering, context.authority)
    fresh.check_execution(recorded, expected)
    return recorded["engineering_receipts"]


def signed_run_inventory(args, context, engineering, confirmation):
    require(old.job_id(args.base_job_id) and args.base_job_id != args.engineering_job_id, "unique pretrained model job required")
    model = contract.model_binding(args.model_root)
    abi = base.read_engineering(args, context, engineering, model)
    meta = contract.role_identity(context, confirmation, "confirmation", args.base_job_id, model, args.engineering_sha256)
    require(not args.output_root.resolve().is_relative_to(args.fitted_root.resolve()),
            "pretrained tapes must stay outside the fitted archive")
    source = base.destination(args.output_root, "confirmation")
    native.owner_dir(source)
    base_receipt = native.read_json(source / base.RECEIPT, args.base_receipt_sha256, private=True)
    base_tape_sha = base_receipt.get("score_tape_sha256")
    fresh.check_execution(base_receipt, base.receipt(meta, base_tape_sha, abi))
    base_ref = (source / base.SCORE_TAPE, base_tape_sha, {"study": contract.TAPE, **meta})
    old_roster = signed_roster(args, context, engineering)
    old_roster_sha = context.predecessor["engineering_roster_sha256"]
    fitted = {}
    for state in contract.LATE_STATES:
        label = fresh.state_label(state)
        ref = context.predecessor["schedulers"][label]
        require(old.same_tree(old_roster[label], {"job_id": ref["engineering_job_id"], "execution_sha256": ref["engineering_sha256"]}),
                "the old audit and score job no longer have the same engineering ancestry")
        folder = fresh.destination(args.fitted_root, "confirmation", state)
        native.owner_dir(folder)
        prior_meta = fresh.identity(context.common, confirmation, context.authority, state, "confirmation",
                                    ref["execution_job_id"], ref["engineering_sha256"], old_roster_sha)
        prior = native.read_json(folder / "execution.safe.json", ref["execution_sha256"], private=True)
        fresh.check_execution(prior, fresh.execution_receipt(prior_meta, ref["score_tape_sha256"]))
        hdr = {"study": fresh.TAPE, **{name: prior_meta[name] for name in fresh.TAPE_IDENTITY}}
        fitted[state] = (folder / "span-scores.private.json", ref["score_tape_sha256"], hdr)
    return base_ref, fitted, base_receipt


def rows_for(reference, raw, cases):
    def spec_object(items):
        result = dict(items)
        require(len(result) == len(items), "a score tape contains a duplicate field")
        return result

    def reject_constant(_value):
        raise ValueError("a score tape contains a nonfinite value")

    _, _, header = reference
    value = json.loads(raw, object_pairs_hook=spec_object, parse_constant=reject_constant)
    require(fresh.exact_keys(value, (*header, "rows")) and fresh.matches(value, header)
            and type(value["rows"]) is list and len(value["rows"]) == len(cases), "signed tape ancestry or row count differs")
    return value["rows"]


def admit_scores(rows, cases):
    shape = (len(cases), len(fresh.CUTS), len(fresh.HOSTS), len(fresh.SETS))
    stock = np.empty((len(cases), len(fresh.HOSTS)), np.float64)
    edits = np.empty(shape, np.float64)
    geometry = np.empty((*shape, len(earlier.GEOMETRY)), np.float64)
    for index, (case, row) in enumerate(zip(cases, rows, strict=True)):
        require(fresh.exact_keys(row, ("id", "stock", "cuts")) and row["id"] == case.row["id"]
                and fresh.exact_keys(row["stock"], fresh.HOSTS) and fresh.exact_keys(row["cuts"], fresh.CUTS),
                "the seedless and matched tapes must use the exact frozen article order and source cuts")
        target = len(case.row["target"])
        counts = [len(pos) for pos in (case.positions.witness, case.positions.control, case.positions.union)]
        dose_rows = {}
        for cut_index, cut in enumerate(fresh.CUTS):
            table = row["cuts"][cut]
            require(fresh.exact_keys(table, fresh.HOSTS), "missing mirror host")
            dose_rows[cut] = {}
            for host_index, host in enumerate(fresh.HOSTS):
                earlier.check_score(row["stock"][host], target)
                stock[index, host_index] = row["stock"][host]["mean"]
                require(fresh.exact_keys(table[host], fresh.SETS), "missing registered source bank")
                dose_rows[cut][host] = {}
                for group_index, group in enumerate(fresh.SETS):
                    cell = table[host][group]
                    require(fresh.exact_keys(cell, ("score", "geometry")), "unexpected score cell contents")
                    value, dose = cell["score"], cell["geometry"]
                    earlier.check_score(value, target)
                    earlier.check_geometry(dose, counts[group_index])
                    if cut == "embedding" and group == "union":
                        require(old.same_tree(value, row["stock"][fresh.HOSTS[1 - host_index]]),
                                "embedding union differs from opposite-host stock")
                    edits[index, cut_index, host_index, group_index] = value["mean"]
                    geometry[index, cut_index, host_index, group_index] = [
                        np.nan if dose[name] is None else dose[name] for name in earlier.GEOMETRY]
                    dose_rows[cut][host][group] = dose
        earlier.check_bank_symmetry(dose_rows)
    return stock, edits, geometry


def geometry_summary(values):
    result = {}
    for c, cut in enumerate(fresh.CUTS):
        result[cut] = {}
        for h, host in enumerate(fresh.HOSTS):
            result[cut][host] = {}
            for g, group in enumerate(fresh.SETS):
                lane = {}
                for d, name in enumerate(earlier.GEOMETRY):
                    data = values[:, c, h, g, d]
                    observed = data[np.isfinite(data)]
                    lane[name] = {"observed": len(observed), "zero": int((observed == 0).sum()),
                                  "mean": float(observed.mean()) if len(observed) else None,
                                  "p0_p50_p95_p100": np.quantile(observed, [0., .5, .95, 1.]).tolist()
                                  if len(observed) else None}
                result[cut][host][group] = lane
    return result


def run(args):
    native.owner_dir(args.out.parent)
    require(not os.path.lexists(args.out) and args.out.parent.resolve().is_relative_to(args.output_root.resolve()),
            "one aggregate in the isolated base-control owner directory is required")
    context = contract.read_context(args)
    engineering = context.material("engineering", args.engineering_dir)
    confirmation = context.material("confirmation", args.confirmation_dir)
    require(all(engineering[name] != confirmation[name] for name in ("wire_sha256", "ranges_sha256", "membership_sha256")),
            "predecessor input roles must stay disjoint")
    base_ref, fitted_refs, base_receipt = signed_run_inventory(args, context, engineering, confirmation)
    raw_base = native.signed(base_ref[0], base_ref[1], private=True)
    raw_fitted = {state: native.signed(ref[0], ref[1], private=True) for state, ref in fitted_refs.items()}
    engineer_cases = context.eligible_role("engineering", args.engineering_dir, engineering)
    cases = context.eligible_role("confirmation", args.confirmation_dir, confirmation)
    require(not ({case.row["id"] for case in engineer_cases} & {case.row["id"] for case in cases}),
            "source roles share an opaque article family")
    base_stock, base_edited, geometry = admit_scores(rows_for(base_ref, raw_base, cases), cases)
    fit_stock = np.empty((len(cases), len(fresh.SEEDS), len(fresh.ARMS), len(fresh.HOSTS)), np.float64)
    fit_edited = np.empty((*fit_stock.shape[:-1], *base_edited.shape[1:]), np.float64)
    for state, ref in fitted_refs.items():
        seed, arm, _ = state
        a, f = fresh.ARMS.index(arm), fresh.SEEDS.index(seed)
        stock, edited, _ = admit_scores(rows_for(ref, raw_fitted[state], cases), cases)
        fit_stock[:, f, a], fit_edited[:, f, a] = stock, edited
    article_bands = [fresh.development.width_band(case.row["prompt_width"]) for case in cases]
    results = statistics.analyze(base_stock, base_edited, fit_stock, fit_edited, article_bands=article_bands,
                                 predecessor_decision=context.predecessor["decision"])
    result = {"study": STUDY, "base_prospect_sha256": contract.PROSPECT, "base_source_sha256": context.stage_sha,
              "fresh_predecessor_result_sha256": context.predecessor_sha, **context.common,
              "base_execution_receipt_sha256": args.base_receipt_sha256, "base_execution": base_receipt,
              "fitted_match_receipts": {fresh.state_label(state): context.predecessor["schedulers"][fresh.state_label(state)]
                                        for state in fitted_refs},
              "sealed_tapes_before_decoding": True, "same_frozen_case_order_and_geometry": True,
              "fitted_checkpoints_rerun": False, "per_article_rows_exported": False,
              "base_physical_geometry": geometry_summary(geometry), "analysis": results}
    native.write_once(args.out, result)
    with args.out.open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), args.out.name)


if __name__ == "__main__":
    os.umask(0o077)
    parser = base.make_parser()
    for name in ("fitted-root", "fitted-engineering-roster", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("base-receipt-sha256", "base-job-id"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    require(args.phase == "confirmation" and args.confirmation_dir is not None, "completed confirmation phase is required")
    run(args)
