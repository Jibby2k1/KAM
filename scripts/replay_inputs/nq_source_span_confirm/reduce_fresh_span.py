"""Grade all 12 sealed Natural Questions confirmation states without publishing per-article data."""

from argparse import ArgumentParser
from hashlib import file_digest
import json
import os
from pathlib import Path

import numpy as np

import fresh_span_statistics as stats
import native_contract as native
import reduce_source_span as development_grade
import review_stock as old
import run_fresh_span as worker


STUDY = "kam-nq-fresh-source-span-confirmation-result-v1"


def archive_tapes(root, refs, engineering, authority, common, material, engineering_pin):
    worker.require(len(refs) == len(worker.STATES), "the complete 12-state confirmation roster is required")
    tapes, headers, receipts = {}, {}, {}
    engineering_refs = engineering["engineering_receipts"]
    jobs = {row["job_id"] for row in engineering_refs.values()}
    for seed, arm, age, eng_sha, eng_job, confirm_sha, confirm_job in refs:
        state = worker.state_from_cli(seed, arm, age)
        label = worker.state_label(state)
        worker.require(state not in tapes and old.pin(confirm_sha) and old.job_id(confirm_job) and confirm_job not in jobs
                       and old.same_tree(engineering_refs[label], {"execution_sha256": eng_sha, "job_id": eng_job}),
                       "an independent state or scheduler commitment differs from the verified engineering roster")
        jobs.add(confirm_job)
        path = worker.destination(root, "confirmation", state)
        native.owner_dir(path)
        meta = worker.identity(common, material, authority, state, "confirmation", confirm_job, eng_sha, engineering_pin)
        receipt = native.read_json(path / "execution.safe.json", confirm_sha, private=True)
        score_pin = receipt.get("score_tape_sha256")
        worker.require(old.pin(score_pin), "confirmation score tape is not committed")
        worker.check_execution(receipt, worker.execution_receipt(meta, score_pin))
        tapes[state] = native.signed(path / "span-scores.private.json", score_pin, private=True)
        headers[state] = {"study": worker.TAPE, **{key: meta[key] for key in worker.TAPE_IDENTITY}}
        receipts[label] = {"execution_sha256": confirm_sha, "execution_job_id": confirm_job,
                           "engineering_sha256": eng_sha, "engineering_job_id": eng_job,
                           "checkpoint_sha256": meta["checkpoint_sha256"], "score_tape_sha256": score_pin}
    worker.require(set(tapes) == set(worker.STATES), "the confirmation state inventory is incomplete")
    return tapes, headers, receipts


def admit_scores(tapes, headers, cases):
    worker.require(set(tapes) == set(headers) == set(worker.STATES), "reducer lost a fixed confirmation state")
    repeats = (len(cases), len(worker.SEEDS), len(worker.ARMS), len(worker.AGES))
    edit_shape = (*repeats, len(worker.CUTS), len(worker.HOSTS), len(worker.SETS))
    stock = np.empty((*repeats, len(worker.HOSTS)), dtype=np.float64)
    edited = np.empty(edit_shape, dtype=np.float64)
    geometry = np.empty((*edit_shape, len(development_grade.GEOMETRY)), dtype=np.float64)
    for state in worker.STATES:
        seed, arm, age = state
        k = (worker.SEEDS.index(seed), worker.ARMS.index(arm), worker.AGES.index(age))
        tape, hdr = tapes[state], headers[state]
        worker.require(worker.exact_keys(tape, (*hdr, "rows")) and worker.matches(tape, hdr)
                       and type(tape["rows"]) is list and len(tape["rows"]) == len(cases),
                       "confirmation tape lineage or case count differs")
        for i, (case, row) in enumerate(zip(cases, tape["rows"], strict=True)):
            worker.require(worker.exact_keys(row, ("id", "stock", "cuts")) and row["id"] == case.row["id"]
                           and worker.exact_keys(row["stock"], worker.HOSTS) and worker.exact_keys(row["cuts"], worker.CUTS),
                           "confirmation rows changed the agreed opaque order or cut inventory")
            target = len(case.row["target"])
            counts = tuple(map(len, (case.positions.witness, case.positions.control, case.positions.union)))
            doses = {cut: {host: {} for host in worker.HOSTS} for cut in worker.CUTS}
            for h, host in enumerate(worker.HOSTS):
                baseline = row["stock"][host]
                development_grade.check_score(baseline, target)
                stock[(i, *k, h)] = baseline["mean"]
                for c, cut in enumerate(worker.CUTS):
                    table = row["cuts"][cut]
                    worker.require(worker.exact_keys(table, worker.HOSTS) and worker.exact_keys(table[host], worker.SETS),
                                   "confirmation crossed arms lost a declared donor set")
                    for g, group in enumerate(worker.SETS):
                        cell = table[host][group]
                        worker.require(worker.exact_keys(cell, ("score", "geometry")), "confirmation score row has extra fields")
                        value, dose = cell["score"], cell["geometry"]
                        development_grade.check_score(value, target)
                        development_grade.check_geometry(dose, counts[g])
                        if cut == "embedding" and group == "union":
                            worker.require(old.same_tree(value, row["stock"][worker.HOSTS[1-h]]),
                                           "an embedding joint swap does not reproduce opposite native stock")
                        doses[cut][host][group], edited[(i, *k, c, h, g)] = dose, value["mean"]
                        geometry[(i, *k, c, h, g)] = [np.nan if dose[name] is None else dose[name]
                                                    for name in development_grade.GEOMETRY]
            development_grade.check_bank_symmetry(doses)
    return stock, edited, geometry


def publication_history(source):
    history = source["additional_known_history"]
    return {name: history[name] for name in ("named_sources", "unavailable")}


def run(args):
    native.owner_dir(args.out.parent)
    worker.require(not os.path.lexists(args.out), "confirmation aggregate already exists")
    source, materials, common = worker.read_shared(args)
    authority = native.fit_authority(args.fit_authority)
    engineering = worker.read_engineering_roster(args, common, materials["engineering"], authority)
    raw, headers, receipts = archive_tapes(args.output_root, args.state, engineering, authority, common,
                                          materials["confirmation"], args.engineering_roster_sha256)
    engineering_cases = worker.read_cases(args.engineering_dir, source, materials["engineering"])
    cases = worker.read_cases(args.confirmation_dir, source, materials["confirmation"])
    worker.require(not ({case.row["id"] for case in engineering_cases} & {case.row["id"] for case in cases}),
                   "materialized confirmation and engineering roles share an opaque family")
    stock, edited, geometry = admit_scores({state: json.loads(tape) for state, tape in raw.items()}, headers, cases)
    result = stats.analyze(stock, edited)
    native.write_once(args.out, {
        "study": STUDY, **common, "engineering_roster_sha256": args.engineering_roster_sha256, "model_state_roster": worker.STATE_ROSTER,
        "role_scope": worker.ROSTER_SCOPE, "known_history_scope": publication_history(source),
        "hierarchical_known_nq_history": source["historical_nq"], "first_passing_prefix": source["first_passing_prefix"],
        "source_roles": {role: {key: value[key] for key in ("articles", "articles_by_width", "wire_sha256", "ranges_sha256")}
                         for role, value in materials.items()},
        "schedulers": receipts, "engineering_replay_article_state_pairs": len(engineering_cases) * len(worker.STATES),
        "confirmation_replay_article_state_pairs": len(cases) * len(worker.STATES),
        "embedding_union_likelihood_checks": {
            "engineering": engineering["embedding_union_likelihood_checks"],
            "confirmation": len(cases) * len(worker.HOSTS) * len(worker.STATES),
        },
        "embedding_union_full_words_exact": True, "engineering_and_confirmation_ids_disjoint": True,
        "geometry_filter_used": False, "source_rows_or_individual_outcomes_exported": False,
        "physical_displacements": {
            arm: {str(age): development_grade.summarize_geometry(geometry[:, :, a, t]) for t, age in enumerate(worker.AGES)}
            for a, arm in enumerate(worker.ARMS)},
        **result,
    })
    with args.out.open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), args.out.name)


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    worker.shared_arguments(cli)
    worker.engineering_arguments(cli, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--state", nargs=7, action="append", required=True,
                     metavar=("SEED", "ARM", "AGE", "ENGINEERING_SHA", "ENGINEERING_JOB", "CONFIRM_SHA", "CONFIRM_JOB"))
    run(cli.parse_args())


if __name__ == "__main__":
    main()
