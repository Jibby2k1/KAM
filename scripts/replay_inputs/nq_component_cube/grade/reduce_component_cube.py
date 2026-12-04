"""Authenticate the complete NQ cube and release only fixed-development aggregates."""

from argparse import ArgumentParser
from hashlib import file_digest
from io import BytesIO
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

import cube_preflight as setup
import development_gate as gate
import native_contract as native
import review_stock as old
import run_component_cube as worker
from cube_hooks import CORNERS, HOSTS, HOST_CORNERS

import cube_statistics as stats


STUDY = "kam-nq-upstream-component-cube-development-result-v1"
PROTOCOL_SHA256 = "062700ac1eae236e54129d79d77c6c26c15ece38a1f7db5d89ae549393dd56d3"
WIRE_SHA256 = "76895dec1cd98dadeec684a3e7f9fdcf275d596ce3bcffcfff22b9cb971c964d"
BASE_SHA256 = "524c48bf70c2dd2511adc38a91d39935c6d7a8df7c4d925821544836710ac9b6"
ARTICLES, WIDTH_COUNTS = 52, {"2k-4k": 26, "4k-8k": 26}
FITS = set(map(str, gate.SEEDS))
PARITY = {"native_replay_exact": True, "all_edit_words_exact": True, "stock_words_checked": True,
          "crossed_scores_released": False}


def require(check, detail):
    if not check:
        raise ValueError(detail)


def exact_fields(value, expected, detail):
    require(type(value) is dict and set(value) == set(expected) and worker.agrees(value, expected), detail)


def source_geometry(rows):
    """Verify fixed width bands and the last pre-answer position for the reducer."""
    widths = [row["prompt_width"] for row in rows]
    bands = {"2k-4k": sum(width <= 4096 for width in widths), "4k-8k": sum(width > 4096 for width in widths)}
    require(len(rows) == ARTICLES and bands == WIDTH_COUNTS, "the complete original 52 articles and width bands are required")
    evaluated = [width + len(row["target"]) - 1 for width, row in zip(widths, rows, strict=True)]
    require(all(row["receiver"] < row["prompt_width"] - 1 and len(row["target"]) >= 1
                for row in rows) and min(evaluated) < max(evaluated), "the audited receiver or two canary widths differ")
    return {"articles": ARTICLES, "by_width_band": bands, "min_max_prompt_width": [min(widths), max(widths)],
            "min_max_teacher_forced_width": [min(evaluated), max(evaluated)]}


def fit_inventory(prior, authority):
    require(prior["source_articles"] == ARTICLES and prior["physical"]["admitted_articles"] == 11
            and prior["physical"]["passed"] is False and prior["continuation_authorized"] is False,
            "the original donor-edit stop is missing or differs")
    fits = prior["fit_receipts"]
    require(set(fits) == FITS, "original fixed fit roster differs")
    jobs = set()
    for seed in gate.SEEDS:
        row = fits[str(seed)]
        pins = {arm: {str(age): authority["fits"][str(seed)][arm]["checkpoints"][str(age)]
                       for age in gate.AGES} for arm in gate.ARMS}
        require(set(row) == {"job_id", "execution_sha256", "canary_job_id", "canary_sha256",
                             "native_rows_sha256", "checkpoints_sha256"}
                and old.same_tree(row["checkpoints_sha256"], pins)
                and all(old.pin(row[name]) for name in ("execution_sha256", "canary_sha256", "native_rows_sha256")),
                "archived stock execution or checkpoint authority changed")
        new_jobs = {row["job_id"], row["canary_job_id"]}
        require(len(new_jobs) == 2 and all(old.job_id(word) and word not in jobs for word in new_jobs),
                "original stock and canary job commitments are not distinct")
        jobs.update(new_jobs)
    return fits, jobs


def admit_preflight(value, lineage, fits):
    expected = {"study": setup.STUDY, **lineage, "arm": setup.ARM, "age": setup.AGE, "articles": ARTICLES,
                "original_stock_receipts": fits, "physical_recombinations_finite": True,
                "physical_eligibility_filter_used": False, "continuation_authorized": True, "edit_continuations_run": False}
    require(type(value) is dict and set(value) == set(expected) | {"focal_stock", "all_archive_states", "focal_states", "plan_sha256"}
            and worker.agrees(value, expected) and value["focal_stock"]["passed"] is True
            and value["all_archive_states"]["cells"] == ARTICLES * len(gate.SEEDS) * len(gate.ARMS) * len(gate.AGES)
            and value["focal_states"]["cells"] == ARTICLES * len(gate.SEEDS)
            and set(value["plan_sha256"]) == FITS and all(old.pin(bit) for bit in value["plan_sha256"].values()),
            "sealed all-state preflight, scope or focal stock pass differs")


def plan_lineage(lineage, seed, fit):
    return {"study": setup.PLAN, **lineage, "seed": seed, "arm": setup.ARM, "age": setup.AGE, "articles": ARTICLES,
            "checkpoint_sha256": fit["checkpoints_sha256"][setup.ARM][str(setup.AGE)],
            "stock_execution_sha256": fit["execution_sha256"], "stock_native_rows_sha256": fit["native_rows_sha256"]}


def header_for(plan_meta, preflight_sha, plan_sha):
    return {**plan_meta, "study": worker.STUDY, "native_precision": native.REFERENCE_PRECISION,
            "preflight_sha256": preflight_sha, "plan_sha256": plan_sha}


def check_worker(receipt, shared, phase, job, canary_sha):
    expected = {**shared, "phase": phase, "job_id": job, "canary_sha256": canary_sha, **PARITY,
                "cases_evaluated": ARTICLES if phase == "cube" else 2}
    if phase == "canary":
        exact_fields(receipt, {**expected, "score_tape_sha256": None}, "technical cube canary or model lineage differs")
    else:
        require(type(receipt) is dict and set(receipt) == set(expected) | {"score_tape_sha256"}
                and worker.agrees(receipt, expected) and old.pin(receipt["score_tape_sha256"]),
                "scored cube execution or fidelity receipt differs")


def load_archives(output_root, preflight_file, preflight, preflight_sha, lineage, fits, past_jobs, refs):
    require(len(refs) == len(gate.SEEDS), "exactly three independently committed cube and canary receipt pairs are needed")
    raw_plans, plan_headers, raw_scores, receipts = {}, {}, {}, {}
    known_jobs = set(past_jobs)
    for seed, score_sha, score_job, canary_sha, canary_job in refs:
        require(seed in FITS and int(seed) not in receipts and all(old.pin(pin) for pin in (score_sha, canary_sha))
                and score_job != canary_job and all(old.job_id(job) and job not in known_jobs for job in (score_job, canary_job)),
                "duplicate or invalid fixed cube or canary commitment")
        number = int(seed)
        canary_root, cube_root = (output_root / f"{name}-{seed}" for name in ("cube-canary", "cube"))
        for folder in (canary_root, cube_root):
            native.owner_dir(folder)
        plan_pin = preflight["plan_sha256"][seed]
        meta = plan_lineage(lineage, number, fits[seed])
        shared = header_for(meta, preflight_sha, plan_pin)
        canary = native.read_json(canary_root / "execution.safe.json", canary_sha, private=True)
        check_worker(canary, shared, "canary", canary_job, None)
        cube = native.read_json(cube_root / "execution.safe.json", score_sha, private=True)
        check_worker(cube, shared, "cube", score_job, canary_sha)
        plan_path = preflight_file.parent / f"cube-plan-{seed}.private.pt"
        raw_plans[number] = native.signed(plan_path, plan_pin, private=True)
        raw_scores[number] = native.signed(cube_root / "cube-scores.private.json", cube["score_tape_sha256"], private=True)
        plan_headers[number] = meta
        receipts[seed] = {"execution_sha256": score_sha, "execution_job": score_job,
                          "canary_sha256": canary_sha, "canary_job": canary_job, "plan_sha256": plan_pin,
                          "score_tape_sha256": cube["score_tape_sha256"], "checkpoint_sha256": meta["checkpoint_sha256"]}
        known_jobs.update((score_job, canary_job))
    require(set(receipts) == FITS, "the complete three-fit cube was not sealed")
    return raw_plans, plan_headers, raw_scores, receipts


def check_scores(values, target_length):
    require(type(values) is dict and set(values) == set(old.METRICS)
            and all(type(number) is float and math.isfinite(number) and number <= 0. for number in values.values()),
            "cube likelihood summaries are not finite nonpositive scalar scores")
    tolerance = 8. * np.finfo(np.float32).eps
    require(math.isclose(values["mean"] * target_length, values["summed"], rel_tol=tolerance, abs_tol=tolerance)
            and values["summed"] <= values["first"] + tolerance * max(1., abs(values["first"]))
            and (target_length != 1 or math.isclose(values["mean"], values["first"], rel_tol=tolerance, abs_tol=tolerance)),
            "cube score summaries do not measure the same verified answer length")


def materialize_scores(tapes, decoded, rows, lineage, preflight, preflight_sha):
    measures = {key: np.empty((len(rows), len(gate.SEEDS), 2, 2, 2), dtype=np.float64) for key in old.METRICS}
    for fit_index, seed in enumerate(gate.SEEDS):
        tape = tapes[seed]
        expected = {"study": worker.TAPE, "seed": seed, "arm": setup.ARM, "age": setup.AGE,
                    "protocol_sha256": lineage["protocol_sha256"], "wire_sha256": lineage["wire_sha256"],
                    "preflight_sha256": preflight_sha, "plan_sha256": preflight["plan_sha256"][str(seed)]}
        require(type(tape) is dict and set(tape) == set(expected) | {"rows"} and worker.agrees(tape, expected)
                and type(tape["rows"]) is list and len(tape["rows"]) == len(rows) == len(decoded[seed]),
                "cube score tape lineage or fixed article count differs")
        for ordinal, (row, planned, result) in enumerate(zip(rows, decoded[seed], tape["rows"], strict=True)):
            require(type(result) is dict and set(result) == {"id", "hosts"} and result["id"] == row["id"]
                    and result["id"] == planned.row["id"] and type(result["hosts"]) is dict and set(result["hosts"]) == set(HOSTS),
                    "one of the two native host tables lost its exact source article")
            for h, host in enumerate(HOSTS):
                corners = result["hosts"][host]
                require(type(corners) is dict and set(corners) == set(CORNERS), "native host cube is missing or has extra donors")
                for index, key in enumerate(CORNERS):
                    value = corners[key]
                    check_scores(value, len(row["target"]))
                    if key == HOST_CORNERS[host]:
                        exact_fields(value, dict(zip(old.METRICS, planned.hosts[host].scores, strict=True)),
                                     "diagonal stock likelihood does not match the previously sealed stock words")
                    x, u = divmod(index, 2)
                    for metric in old.METRICS:
                        measures[metric][ordinal, fit_index, h, x, u] = value[metric]
    return measures


def untouched_reference(value, lineage):
    expected = {"study": "kam-nq-upstream-development-base-reference-v1", "development_reference_only": True,
                "protocol_sha256": lineage["stock_protocol_sha256"], "wire_sha256": lineage["wire_sha256"],
                "runtime_sha256": lineage["runtime_sha256"], "fit_authority_sha256": lineage["fit_authority_sha256"],
                "articles": ARTICLES, "articles_by_width": WIDTH_COUNTS, "scored_presentations": 3 * ARTICLES,
                "adapter_modules_installed": 0, "adapter_weight_checkpoints_loaded": 0, "donor_continuations": 0,
                "per_article_scores_exported": False}
    require(worker.agrees(value, expected), "the independent untouched reference does not use the archived wire")
    summaries = value["paired"]["sham_minus_removed"]
    require(type(summaries) is dict and set(summaries) == set(old.METRICS)
            and all(type(row) is dict and set(row) == {"mean", "ci95", "positive_articles", "negative_articles", "ties"}
                    and all(math.isfinite(word) for word in (row["mean"], *row["ci95"]))
                    and len(row["ci95"]) == 2 and row["ci95"][0] <= row["ci95"][1]
                    and all(type(row[name]) is int and row[name] >= 0 for name in ("positive_articles", "negative_articles", "ties"))
                    and row["positive_articles"] + row["negative_articles"] + row["ties"] == ARTICLES
                    for row in summaries.values()), "untouched reference summary does not close")
    return {"sha256": BASE_SHA256, "study": value["study"], "articles": ARTICLES, "role": "descriptive_untouched_input_response",
            "sham_minus_removed": summaries, "bootstrap": value["bootstrap"]}


@torch.inference_mode()
def run(args):
    for path in (args.output_root, args.preflight.parent, args.out.parent):
        native.owner_dir(path)
    require(args.protocol_sha256 == PROTOCOL_SHA256 and args.wire_sha256 == WIRE_SHA256 and not os.path.lexists(args.out),
            "frozen cube prospect, original wire or fresh owner output differs")
    lineage, _, rows, prior = setup.read_linkage(args)
    geometry = source_geometry(rows)
    fits, past_jobs = fit_inventory(prior, native.fit_authority(args.fit_authority))
    base = untouched_reference(native.read_json(args.base_reference, BASE_SHA256), lineage)
    preflight = native.read_json(args.preflight, args.preflight_sha256, private=True)
    admit_preflight(preflight, lineage, fits)
    raw_plans, headers, raw_scores, receipts = load_archives(
        args.output_root, args.preflight, preflight, args.preflight_sha256, lineage, fits, past_jobs, args.fit)
    decoded = {seed: worker.decode_plan(torch.load(BytesIO(raw_plans[seed]), map_location="cpu", weights_only=True),
                                       rows, headers[seed]) for seed in gate.SEEDS}
    tapes = {seed: json.loads(raw_scores[seed]) for seed in gate.SEEDS}
    measures = materialize_scores(tapes, decoded, rows, lineage, preflight, args.preflight_sha256)
    mean = measures["mean"]
    require(old.same_tree(setup.focal_stock_gate(mean[:, :, 1, 1, 1] - mean[:, :, 0, 0, 0]), preflight["focal_stock"]),
            "the fully replayed stock contrast does not reproduce the independently sealed preflight")
    result = stats.analyze(measures)
    require(result["decision"]["stock_gate_passed"], "focal stock gate does not support interpreting the crossed scores")
    native.write_once(args.out, {"study": STUDY, **lineage, "preflight_sha256": args.preflight_sha256,
                                "development_only": True, "held_confirmation_run": False, "source_geometry": geometry,
                                "arm": setup.ARM, "age": setup.AGE, "fit_receipts": receipts, "focal_stock_gate": preflight["focal_stock"],
                                "native_cases_per_fit": ARTICLES, "native_hosts_per_case": 2, "cube_corners_per_host": 4,
                                "score_cells": ARTICLES * len(gate.SEEDS) * len(HOSTS) * len(CORNERS),
                                "physical_recombinations_finite": True, "native_replay_exact": True,
                                "physical_eligibility_filter_used": False, "untouched_descriptive_reference": base, **result})
    with args.out.open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), args.out.name)


def main():
    os.umask(0o077)
    torch.set_num_threads(1)
    parser = ArgumentParser(description=__doc__)
    setup.shared_arguments(parser)
    for key in ("output-root", "preflight", "base-reference", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--preflight-sha256", required=True)
    parser.add_argument("--fit", nargs=5, action="append", required=True,
                        metavar=("SEED", "CUBE_EXEC_SHA", "CUBE_JOB", "CANARY_EXEC_SHA", "CANARY_JOB"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
