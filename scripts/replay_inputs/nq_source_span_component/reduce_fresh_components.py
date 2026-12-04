"""Grade a completed selected Natural Questions component branch on the owner CPU."""
from argparse import ArgumentParser
from hashlib import file_digest
import json
import os
from pathlib import Path

import component_statistics as plan
from component_tapes import Article, admit_scores, endpoint_mirrors
import run_fresh_components as worker


STUDY = "kam-nq-source-bank-component-confirmation-result-v1"
native, fresh = worker.native, worker.fresh
require, exact = worker.require, worker.exact


def state_refs(entries):
    refs = {}
    for seed, arm, age, receipt, job, tape in entries:
        state = fresh.state_from_cli(seed, arm, age)
        require(state not in refs and worker.old.pin(receipt) and worker.old.job_id(job) and worker.old.pin(tape),
                "invalid or duplicated independently attested confirmation state")
        refs[state] = {"execution_sha256": receipt, "job_id": job, "score_tape_sha256": tape}
    return refs


def authenticate_states(root, refs, gate, gate_sha, context, material):
    """Bind all exact receipts, then hash all private tapes before decoding any of them."""
    require(set(refs) == set(context.states), "exactly the branch-selected confirmation states must be attested")
    jobs = worker.old_jobs(context) | {item["job_id"] for item in gate["engineering_receipts"].values()}
    headers, receipts = {}, {}
    digests = set()
    for state in context.states:
        row = refs[state]
        label = fresh.state_label(state)
        require(exact(row, ("execution_sha256", "job_id", "score_tape_sha256"))
                and worker.old.pin(row["execution_sha256"]) and worker.old.pin(row["score_tape_sha256"])
                and worker.old.job_id(row["job_id"]) and row["job_id"] not in jobs,
                "confirmation states must have independent completed job receipts")
        jobs.add(row["job_id"])
        require(not digests.intersection((row["execution_sha256"], row["score_tape_sha256"]))
                and row["execution_sha256"] != row["score_tape_sha256"], "a state reused an immutable receipt or tape digest")
        digests.update((row["execution_sha256"], row["score_tape_sha256"]))
        path = worker.destination(root, "confirmation", state)
        native.owner_dir(path)
        engineering = gate["engineering_receipts"][label]
        meta = worker.identity(context, material, state, "confirmation", row["job_id"], gate_sha, engineering["execution_sha256"])
        expected = worker.execution_receipt(meta, row["score_tape_sha256"])
        actual = native.read_json(path / worker.RECEIPT_NAME, row["execution_sha256"], private=True)
        fresh.check_execution(actual, expected)
        headers[state] = {"study": worker.TAPE, **meta}
        receipts[label] = {**row, "checkpoint_sha256": meta["checkpoint_sha256"],
                           "engineering_receipt_sha256": engineering["execution_sha256"],
                           "engineering_job_id": engineering["job_id"],
                           "archived_span_tape_sha256": meta["archived_state_score_tape_sha256"],
                           "archived_span_execution_sha256": meta["archived_state_execution_sha256"]}
    payloads = {state: native.signed(worker.destination(root, "confirmation", state) / worker.SCORE_NAME,
                                     refs[state]["score_tape_sha256"], private=True) for state in context.states}
    return payloads, headers, receipts


def strictly_decode(raw):
    def object_pairs(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "sealed score tape contains duplicate JSON fields")
        return result

    def reject_nan(_token):
        raise ValueError("sealed score tape contains non-finite JSON")

    return json.loads(raw, object_pairs_hook=object_pairs, parse_constant=reject_nan)


def article_roles(cases):
    return tuple(Article(case.row["id"], fresh.development.width_band(case.row["prompt_width"]), len(case.row["target"]),
                         tuple(len(case.positions.within(group)[0]) for group in plan.BANKS)) for case in cases)


def run(args):
    native.owner_dir(args.out.parent)
    require(not os.path.lexists(args.out) and args.out.parent.resolve().is_relative_to(args.output_root.resolve()),
            "the new aggregate must be written once under the new owner output root")
    context = worker.read_context(args)
    require(not args.output_root.resolve().is_relative_to(args.previous_native_root.resolve()),
            "the new aggregate must stay outside the original native archive")
    engineering = worker.read_material(context, args.engineering_dir, "engineering")
    gate = worker.read_gate(args.new_engineering_gate, args.new_engineering_gate_sha256, args.output_root, context, engineering)
    confirmation = worker.read_material(context, args.confirmation_dir, "confirmation")
    require(all(confirmation[field] != engineering[field] for field in ("wire_sha256", "ranges_sha256", "membership_sha256")),
            "engineering and confirmation must remain independently sealed roles")
    raw, headers, jobs = authenticate_states(args.output_root, state_refs(args.state), gate,
                                              args.new_engineering_gate_sha256, context, confirmation)
    prior = {state: worker.read_previous_tape(args.previous_native_root, args.previous_engineering_roster,
                                              context, engineering, state) for state in context.states}
    original_engineering = worker.fresh.read_cases(args.engineering_dir, context.source, engineering)
    cases = worker.fresh.read_cases(args.confirmation_dir, context.source, confirmation)
    require(len(original_engineering) == 2 * fresh.ROLE_COUNTS["engineering"]
            and not ({case.row["id"] for case in original_engineering} & {case.row["id"] for case in cases}),
            "the two frozen source roles lost case completeness or disjointness")
    branch = context.branch["selected_branch"]
    states = plan.STATES[branch]
    scores, geometry = admit_scores({state: strictly_decode(data) for state, data in raw.items()}, headers,
                                    prior, article_roles(cases), branch=branch)
    result = plan.analyze(scores, branch=branch, states=states, seeds=plan.SEEDS, bands=plan.BANDS)
    aggregate = {"study": STUDY, **context.lineage, "new_engineering_gate_sha256": args.new_engineering_gate_sha256,
                 "confirmation_states": jobs, "selection": {"branch": branch, "fit_seeds": list(plan.SEEDS),
                     "arm_ages": [list(state) for state in states], "articles": len(cases),
                     "articles_by_width": dict.fromkeys(plan.BANDS, plan.ARTICLES_PER_BAND),
                     "source_role_scope": context.predecessor["role_scope"],
                     "engineering_articles": len(original_engineering),
                     "all_selected_confirmation_article_state_pairs": len(cases) * len(context.states)},
                 "custody": {"complete_state_seals_before_component_decode": True, "same_order_as_signed_prior_and_source": True,
                             "archived_stock_endpoints_and_whole_bank_geometry_replayed": True,
                             "geometry_filter_used": False, "per_article_values_exported": False,
                             "reuses_archived_full_span_confirmation_role": True, "independent_component_replication": False},
                 "endpoint_mirrors": endpoint_mirrors(scores, states), "analysis": result,
                 "physical_geometry": {"unit": "descriptive_article_fit_cell",
                     "radial_cosine": "represented_edit_relative_to_native_host",
                     "byte_identical_to_host": "exact_selected_word_identity_from_unchanged_row_count",
                     "mixed_to_mixed_word_identity_observed": False, "states": geometry}}
    native.write_once(args.out, aggregate)
    return aggregate


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for field in ("stage", "component-stage", "output-root", "branch", "component-prospect", "fresh-result", "fresh-protocol",
                  "source-protocol", "source-receipt", "fit-authority", "engineering-dir", "confirmation-dir",
                  "new-engineering-gate", "previous-native-root", "previous-engineering-roster", "out"):
        cli.add_argument(f"--{field}", type=Path, required=True)
    for field in ("component-source-sha256", "branch-sha256", "new-engineering-gate-sha256"):
        cli.add_argument(f"--{field}", required=True)
    cli.add_argument("--state", action="append", nargs=6, required=True,
                     metavar=("SEED", "ARM", "AGE", "EXECUTION_SHA", "RAW_JOB_ID", "SCORE_TAPE_SHA"))
    args = cli.parse_args()
    run(args)
    with args.out.open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), args.out.name)


if __name__ == "__main__":
    main()
