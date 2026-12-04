"""Execute the owner-side, independently sealed frozen-suffix NQ diagnostic."""

import os
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

import reader_metric_custody as custody
import reader_metric_native as metric
import run_recipient_age as ancestor


STUDY = "kam-nq-frozen-suffix-reader-metric-v1"
OLD_PHYSICAL_JOB = "54230979"
OLD_PHYSICAL_SHA = "7ac009db783310513817b7b8407e0fb667c63707f76b30373ec5cefef2acc2d9"
ENV = "KAM_NQ_READER_METRIC_"
previous, native, require = ancestor.previous, ancestor.native, ancestor.require


def env(name):
    return os.environ[f"{ENV}{name}"]


def roots():
    stage, results, age = (Path(env(name)) for name in ("STAGE", "OUTPUT", "AGE_OUTPUT"))
    require(results != age, "the newly issued result root must be distinct")
    for root in (stage, results, age):
        native.owner_dir(root)
    manifest = env("STAGE_SHA256")
    prospect = env("PROSPECT_SHA256")
    native.signed(stage / "SOURCE.sha256", manifest, bytes_out=False)
    native.signed(stage / "PROSPECT.md", prospect, bytes_out=False)
    return results, age, manifest, prospect


def metadata(args, context, material, manifest, prospect, seed):
    old = ancestor.authority(args, context, material, manifest, seed)
    return {**old, "study": STUDY, "protocol_sha256": prospect,
            "prior_physical_job_id": OLD_PHYSICAL_JOB, "prior_physical_sha256": OLD_PHYSICAL_SHA,
            "original_unedited_recipient": True, "scoring_prior_role_opened": False}


def registered_roster(args, context, material):
    cases = ancestor.cases_for(args, context, material)
    return cases, [{"id": case.row["id"], "width": case.row["prompt_width"]} for case in cases]


def receipts(items):
    require(type(items) is list and len(items) == 3, "three exact native fit receipts are required")
    return [custody.FitReceipt(int(seed), job, execution, tape) for seed, job, execution, tape in items]


def descriptive_summaries(observations, roster):
    bands = {row["id"]: ancestor.band(row["width"]) for row in roster}
    output = {}
    for dose in ("high", "low"):
        items = [(bands[article], measured[dose]) for article, measured in observations.items() if dose in measured]
        if not items:
            continue
        groups = output[dose] = {}
        for group in metric.GROUPS:
            groups[group] = {}
            for host in metric.HOSTS:
                fields = groups[group][host] = {}
                metric_keys = items[0][1][group][host]
                for key in metric_keys:
                    points = {band: [row[group][host][key] for observed, row in items
                                     if observed == band and row[group][host][key] is not None] for band in metric.BANDS}
                    means = [fmean(values) for values in points.values() if values]
                    fields[key] = fmean(means) if len(means) == len(metric.BANDS) else None
    return output


def physical_rows(model, stack, mixed, cases, original, donors, subspace, retain_plans):
    rows, cache = [], {}
    for index, (case, expected, captured) in enumerate(zip(cases, original, donors, strict=True)):
        require(expected["id"] == case.row["id"] and expected["width"] == case.row["prompt_width"],
                "old physical row order differs from the exact engineering input")
        states = metric.prefix_states(model, stack, mixed, case, index)
        stock = metric.passive_banks(states, case)
        plan = metric.matched_plan(stock, captured, expected)
        item = metric.describe_plan(case, states, stock, captured, subspace, plan)
        rows.append(custody.physical_row(article=item.pop("id"), **item))
        if retain_plans and plan.doses["high"].passed:
            cache[case.row["id"]] = (index, case, stock, plan)
        del states
    return rows, cache


def scored_rows(model, stack, mixed, cache, binding, basis, physical):
    seal = binding.admission
    high = seal["admitted_ids"]["high"]
    low = set(seal["admitted_ids"]["low"]) if seal["passed"]["low"] else set()
    require(set(high) <= cache.keys() and low <= set(high), "the common sealed score subset changed")
    sorted_by_width = sorted(high, key=lambda article: (cache[article][1].width, cache[article][0]))
    extrema = (sorted_by_width[0], sorted_by_width[-1])
    private, descriptive = [], {}
    with metric.frozen_shadow(model) as shadow:
        for article in extrema:
            index, case, stock, plan = cache[article]
            state = metric.prefix_states(model, stack, mixed, case, index)
            require(physical[index]["word_commitments"]["full_native_context"] == metric.full_context_commitments(state),
                    "the full suffix context changed before the technical canary")
            metric.validate_article_canary(model, stack, mixed, shadow, case, state, stock, plan)
            del state
        for article in high:
            index, case, stock, plan = cache[article]
            state = metric.prefix_states(model, stack, mixed, case, index)
            observed = metric.passive_banks(state, case)
            require(ancestor.word_commitment(observed) == ancestor.word_commitment(stock), "selected stock changed after the seal")
            require(physical[index]["word_commitments"]["full_native_context"] == metric.full_context_commitments(state),
                    "the full suffix context changed after technical admission")
            row, geometry = metric.score_article(model, stack, mixed, shadow, case, state, stock, plan, basis,
                                                doses=("high", "low") if article in low else ("high",))
            private.append(row)
            descriptive[article] = geometry
            del state
    return private, {"technical_canaries": len(extrema), "backend": "fp32_efficient_sdpa",
                     "descriptive_up_space": descriptive_summaries(descriptive, binding.roster)}


def gpu_phase(args, context, material, _physical):
    results, age, manifest, prospect = roots()
    mode = env("PHASE")
    require(mode in ("physical", "score") and args.seed in previous.SEEDS and args.state is None
            and args.dose_stage_sha256 == ancestor.geometry.BEHAVIOR_STAGE, "unexpected frozen reader GPU role")
    cases, roster = registered_roster(args, context, material)
    info = metadata(args, context, material, manifest, prospect, args.seed)
    if mode == "score":
        bound = custody.read_for_score(results, seal_job_id=env("SEAL_JOB"), seal_sha256=env("SEAL_SHA256"),
                                       roster=roster, seed=args.seed, metadata=info)
    old = metric.old_physical_rows(args, age, OLD_PHYSICAL_JOB, OLD_PHYSICAL_SHA)
    donors, subspace = metric.capture_donors(args, context, material, cases)
    with ancestor.frozen_recipient(args, context) as runtime:
        physical, cache = physical_rows(*runtime, cases, old, donors, subspace, mode == "score")
        if mode == "physical":
            custody.write_physical(results, seed=args.seed, job_id=args.job_id, metadata=info, roster=roster, rows=physical)
        else:
            replay = custody.verify_physical_replay(bound, physical)
            basis = metric.up_basis(subspace)
            del donors
            scores, checks = scored_rows(*runtime, cache, bound, basis, physical)
            custody.write_scores(results, job_id=args.job_id, replay=replay, rows=scores, checks=checks)
    return results / f"{mode}-{args.seed}" / "execution.safe.json"


def cpu_phase(args, context, material, _physical):
    results, _, manifest, prospect = roots()
    require(args.seed is None and args.dose_stage_sha256 == ancestor.geometry.BEHAVIOR_STAGE, "unexpected CPU study role")
    _, roster = registered_roster(args, context, material)
    metas = {seed: metadata(args, context, material, manifest, prospect, seed) for seed in previous.SEEDS}
    modes = {"seal", "grade"}
    mode = env("PHASE")
    require(mode in modes, "the CPU worker requires a registered seal or grade")
    inputs = receipts(args.state)
    if mode == "seal":
        return custody.seal_physical(results, job_id=args.job_id, roster=roster,
                                     metadata_by_seed=metas, receipts=inputs).safe_path
    return custody.grade_scores(results, job_id=args.job_id, seal_job_id=env("SEAL_JOB"),
                                seal_sha256=env("SEAL_SHA256"), roster=roster, metadata_by_seed=metas, receipts=inputs,
                                release_checks=("descriptive_up_space",))


def main():
    with patch.object(previous, "score_seed", gpu_phase), patch.object(previous, "grade", cpu_phase):
        previous.main()


if __name__ == "__main__":
    main()
