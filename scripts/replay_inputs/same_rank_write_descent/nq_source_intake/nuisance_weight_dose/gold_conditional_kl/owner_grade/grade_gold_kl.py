"""Authenticate both sealed NQ executions, then independently grade the KL split."""

from argparse import ArgumentParser
from collections import Counter
import json
import math
import os
from pathlib import Path
import struct
import subprocess

import numpy as np

import gold_kl_custody as read_kl
import grade_owner as baseline
import reduce_gold_kl as analysis
import scoring_role as custody


STUDY = "kam-nq-weight-dose-gold-other-kl-owner-grade-v1"
PROTOCOL = "27eb31ac49db7cc8f6a00f1312dd73d27b592b3869510b3697dba424afe93b4e"
PRIOR_JOB = "54279568"
PRIOR_MANIFEST = "fdc964c5d722d3275412d128fe94ab963bd3eef890d0dbe128eb54e5dc95771d"
NATIVE_SHA = "d8f2edfb8ec159376fa999688c68367cf72b66154aeee32b8fb9b4db0b31c8ba"
NATIVE_FILES = {"PROSPECT.md", "gold_kl.py", "reread_gold_kl.py", "fixture_gold_kl.py", "gold_kl_custody.py", "reread_gold_kl.sbatch"}
GRADE_FILES = {"EXECUTION.md", "grade_gold_kl.py", "reduce_gold_kl.py", "fixture_reduce_gold_kl.py", "grade_gold_kl.sbatch"}
ABSOLUTE, RELATIVE = analysis.ABSOLUTE, analysis.RELATIVE
BASE_SOURCE = "kam_nq_nuisance_evaluation_materialization_v1/results/materialized-54279099"
PHYSICS = "kam_nq_evidence_specific_weight_dose_v1/results/physics-54273233/execution.safe.json"
FIT = "kam_same_rank_native_generated_v1/source/scripts/replay_inputs/live_token_fit_loss/fit-authority.json"
require = analysis.require


def word(value):
    require(type(value) is float and math.isfinite(value) and value >= 0., "expected a finite native nonnegative scalar")
    return struct.pack(">d", value)


def allowed_error(a, b):
    return ABSOLUTE+RELATIVE*max(abs(a), abs(b))


def completed_prior_grade():
    found = subprocess.check_output(["sacct", "-nPX", "-j", PRIOR_JOB, "-o",
                                     "JobIDRaw,State,ExitCode,Account,Partition,AllocTRES"], text=True).splitlines()
    require(len(found) == 1, "the prior owner grade has no unique allocation")
    row = found[0].split("|")
    require(len(row) == 6 and row[:5] == [PRIOR_JOB, "COMPLETED", "0:0", "uf-dsi", "hpg-default"] and "gpu" not in row[-1],
            "the pinned prior owner CPU grade did not complete on its exact allocation")


def admit_stage(args, base, job):
    require(custody.JOB.fullmatch(job) and os.getenv("SLURM_JOB_PARTITION") == "hpg-default"
            and os.getenv("SLURM_JOB_ACCOUNT") == "uf-dsi" and not os.getenv("SLURM_JOB_GPUS")
            and job != PRIOR_JOB, "the independent KL owner process requires a fresh CPU-only allocation")
    stage = args.grade_manifest.parent.resolve()
    manifest = baseline.verify_manifest(args.grade_manifest, args.grade_sha256, GRADE_FILES)
    require(Path(__file__).resolve().parent == Path(analysis.__file__).resolve().parent == stage
            and args.out.parent.resolve() == stage/"results" and args.out.name == f"gold-kl-grade-{job}.safe.json"
            and not os.path.lexists(args.out) and args.jobs.resolve() == stage/"authority/reread-jobs.safe.json",
            "owner scope, output, or six-job authority escaped the locked grade stage")
    for module in (__file__, analysis.__file__):
        path = Path(module).resolve()
        baseline.public_bytes(path, manifest[path.name])
    for directory in (args.out.parent, args.jobs.parent):
        custody.private_directory(directory)
    native = args.native_stage.resolve()
    require(args.native_sha256 == NATIVE_SHA, "the exact native reread source manifest is required")
    files = baseline.verify_manifest(native/"SOURCE.sha256", args.native_sha256, NATIVE_FILES)
    require(files["PROSPECT.md"] == PROTOCOL and Path(read_kl.__file__).resolve() == native/"gold_kl_custody.py",
            "native custody code must match the exactly pinned reread and prospective scope")
    baseline.public_bytes(Path(read_kl.__file__).resolve(), files["gold_kl_custody.py"])
    prior_grade = base/read_kl.OLD_GRADE
    original = base/read_kl.OLD_SCORE
    manifests = baseline.verify_manifest(prior_grade/"GRADE.sha256", PRIOR_MANIFEST, baseline.GRADE_MEMBERS)
    scoring = baseline.verify_manifest(original/"SCORE.sha256", baseline.SCORE_MANIFEST, baseline.SCORE_MEMBERS)
    require(Path(baseline.__file__).resolve() == prior_grade/"grade_owner.py"
            and Path(baseline.measured.__file__).resolve() == prior_grade/"grade_evidence_specific.py"
            and Path(custody.__file__).resolve() == original/"scoring_role.py"
            and manifests["grade_evidence_specific.py"] == baseline.PURE and scoring["scoring_role.py"] == baseline.ROLE_SOURCE,
            "earlier exact owner and source-validation modules changed")
    return native, prior_grade, original


def component_edit(entry, replay, old, token_count):
    fields = {*analysis.COMPONENTS, "old_kl_absolute_error", "max_token_closure_error"}
    require(custody.exact(entry, fields) and custody.exact(replay, {"nll", "old_implementation_kl"}), "one signed edit is incomplete")
    for value in entry.values():
        word(value)
    require(word(replay["nll"]) == word(baseline.triplet(old["nll"])[2]), "one archived removed-view edit NLL word failed exact replay")
    reevaluated, archived = replay["old_implementation_kl"], old["removed_kl"]
    exact = word(reevaluated) == word(archived)
    error = abs(reevaluated-archived)
    require(error <= allowed_error(reevaluated, archived) and word(error) == word(entry["old_kl_absolute_error"]),
            "the recorded original-forward KL replay exceeds tolerance or has the wrong error word")
    total, gold, weighted, conditional = (entry[name] for name in analysis.COMPONENTS)
    require(abs(total-reevaluated) <= allowed_error(total, reevaluated)
            and abs(total-(gold+weighted)) <= allowed_error(total, gold+weighted)
            and weighted <= conditional+allowed_error(weighted, conditional)
            and entry["max_token_closure_error"] <= allowed_error(token_count*total, token_count*(gold+weighted)),
            "the native gold/other KL chain does not close at the recorded scale")
    return (total, gold, weighted, conditional), int(exact), error, entry["max_token_closure_error"]


def recheck_rows(receipt, rows, old):
    require(type(rows) is type(old) is list and len(rows) == len(old) == 24, "same 24 exact removed-view scalar rows required")
    identities, values, mass, lengths = [], [], [], []
    exact, replay_max, closure_max = 0, 0., 0.
    for row, before in zip(rows, old, strict=True):
        require(custody.exact(row, {"id", "width_band", "target_tokens", "stock_other_mass", "edits", "replay"})
                and custody.pin(row["id"]) and row["width_band"] in analysis.BANDS
                and all(row[k] == before[k] for k in ("id", "width_band"))
                and type(row["target_tokens"]) is int and 1 <= row["target_tokens"] <= 32
                and custody.exact(row["edits"], read_kl.EDITS), "opaque order, width band, target length or signed edit inventory changed")
        other = row["stock_other_mass"]
        word(other)
        require(other <= 1., "stock probability of the complement is outside [0,1]")
        replay = row["replay"]
        require(custody.exact(replay, {"stock_nll", "untouched_nll", "edits"}) and custody.exact(replay["edits"], read_kl.EDITS)
                and word(replay["stock_nll"]) == word(baseline.triplet(before["stock"])[2])
                and word(replay["untouched_nll"]) == word(baseline.triplet(before["untouched"])[2]),
                "an archived stock or untouched NLL word changed")
        components = []
        for name in read_kl.EDITS:
            terms, same, distance, closure = component_edit(row["edits"][name], replay["edits"][name], before["edits"][name], row["target_tokens"])
            components.append(terms)
            exact += same
            replay_max = max(replay_max, distance)
            closure_max = max(closure_max, closure)
        values.append(components)
        identities.append((row["id"], row["width_band"]))
        lengths.append(row["target_tokens"])
        mass.append(other)
    require(len({key for key, _ in identities}) == 24 and Counter(width for _, width in identities) == dict.fromkeys(analysis.BANDS, 12),
            "duplicate articles or incomplete source width band")
    technical = receipt["technical"]
    require(technical["answer_token_rows"] == sum(lengths) and technical["archived_whole_kl_words_exact"] == exact
            and word(technical["max_archived_kl_replay_error"]) == word(replay_max)
            and word(technical["max_per_token_chain_closure_error"]) == word(closure_max), "native technical counts do not reconcile to private tape scalars")
    return tuple(identities), tuple(lengths), np.array(values), np.array(mass)


def reconcile(old_receipts, old_raw, new_receipts, new_raw):
    ordered, _, _, _, old_kl = baseline.scalar_blocks(old_receipts, old_raw)
    slots = []
    for old, previous, new, current in zip(old_receipts, old_raw, new_receipts, new_raw, strict=True):
        require(all(new[key] == old[key] for key in ("seed", "route", "stock_weight_sha256"))
                and all(new["physical_replay"][name]["weight_sha256"] == old["physical_replay"][name]["weight_sha256"]
                        for name in read_kl.EDITS)
                and new["technical"]["stock_canary_prompt_widths"] == old["technical"]["canary_prompt_widths"],
                "the rerun did not use the same archived slot, exact issued weight words and canary widths")
        previous_rows = json.loads(previous, object_pairs_hook=custody.unique)["records"]
        slots.append(recheck_rows(new, read_kl.decoded_rows(new, current), previous_rows))
    require(len(slots) == 6 and all(item[0] == ordered and item[1] == slots[0][1] for item in slots), "all fits must use identical opaque IDs and target lengths")
    values = np.stack([item[2] for item in slots], axis=1).reshape(24, 3, 2, 3, 2, 4)
    mass = np.stack([item[3] for item in slots], axis=1).reshape(24, 3, 2)
    return ordered, slots[0][1], values, mass, old_kl


def run(args, base, job):
    native, older_stage, older_score = admit_stage(args, base, job)
    registry = custody.read_json(args.jobs, args.jobs_sha256, limit=131072)
    jobs = read_kl.index_registry(registry)
    require(registry["protocol_sha256"] == PROTOCOL and registry["stage_sha256"] == args.native_sha256, "the current registry does not bind the exact source stage")
    grade, old_jobs, scope = read_kl.authorize_baseline(base)
    require(grade["grade_stage_sha256"] == PRIOR_MANIFEST and grade["score_stage_sha256"] == baseline.SCORE_MANIFEST
            and not {item["job_id"] for item in jobs} & ({job, PRIOR_JOB} | {item["job_id"] for item in old_jobs}),
            "old and new job identities are not independent exact native executions")
    completed_prior_grade()
    baseline.completed_gpu_jobs(old_jobs, job)
    baseline.completed_gpu_jobs(jobs, job)
    old_registry = custody.read_json(older_stage/"authority/evaluation-jobs.safe.json", read_kl.BASE_REGISTRY, limit=131072)
    checkpoints, physics = baseline.authority_bindings(base/FIT, base/PHYSICS)
    release = custody.read_json(scope/"source-release.safe.json", read_kl.RELEASE, limit=131072)
    material = custody.read_json(scope/"materialization.safe.json", read_kl.MATERIAL, limit=131072)
    custody.admit_release(release, "evaluation", material, read_kl.MATERIAL)
    engineering = custody.admit_engineering(release["engineering_registry"], baseline.SCORE_MANIFEST, older_score/"results")
    require(engineering == grade["engineering_receipt_sha256"], "earlier six canary receipts differ")
    expected = baseline.safe_expected(old_registry, release, engineering)
    old_receipts, old_raw = baseline.sealed_workers(older_score/"results", old_jobs, expected, checkpoints, physics)
    new_receipts, new_raw = read_kl.read_workers(native/"results", jobs, old_jobs, registry, grade, physics)
    # Both sets of raw scalar tapes authorize before any decoding or attached source orientation.
    ordered, lengths, values, mass, old_kl = reconcile(old_receipts, old_raw, new_receipts, new_raw)
    widths = baseline.verify_owner_source(scope, base/BASE_SOURCE, material, read_kl.MATERIAL, release, ordered, old_receipts)
    source = read_kl.source_roster(scope)
    require(tuple((row["id"], row["width_band"]) for row in source) == ordered
            and tuple(row["target_tokens"] for row in source) == lengths
            and all(card["technical"]["stock_canary_prompt_widths"] == widths for card in new_receipts),
            "the exact source did not reproduce native target lengths or both width extrema")
    require(np.allclose(old_kl.mean(axis=(0, 1)), grade["analysis"]["native_removed_kl_route_direction_sign"], rtol=0., atol=1e-14),
            "old whole-distribution KL array does not reproduce the published means")
    by_worker = [job_row | {"technical": receipt["technical"]} for job_row, receipt in zip(jobs, new_receipts, strict=True)]
    result = {"study": STUDY, "job_id": job, "grade_stage_sha256": args.grade_sha256, "reread_stage_sha256": args.native_sha256,
              "reread_jobs_sha256": args.jobs_sha256, "protocol_sha256": PROTOCOL, "prior_grade_job": PRIOR_JOB,
              "prior_grade_sha256": read_kl.BASE_GRADE, "prior_jobs_sha256": read_kl.BASE_REGISTRY,
              "materialization_sha256": read_kl.MATERIAL, "source_release_sha256": read_kl.RELEASE,
              "target_packet_sha256": read_kl.TARGET, "physics_receipt_sha256": custody.PHYSICS, "weight_tape_sha256": custody.WEIGHT_TAPE,
              "positive_common_weight_frobenius_dose": physics["selected_frobenius_radius"],
              "both_six_tape_sets_authenticated_before_owner_orientation": True, "archived_nll_words_checked": 6*192,
              "archived_kl_words_compared": 6*144, "archived_kl_words_exact": sum(row["technical"]["archived_whole_kl_words_exact"] for row in by_worker),
              "max_archived_kl_replay_error": max(row["technical"]["max_archived_kl_replay_error"] for row in by_worker),
              "max_per_token_chain_closure_error": max(row["technical"]["max_per_token_chain_closure_error"] for row in by_worker),
              "native_forward_count": 6*194, "matched_controls_prompt_widths": widths, "worker_jobs": by_worker,
              "old_whole_kl_means_reproduced": True, "original_reserved_holdout_opened": False, "individual_records_exported": False,
              "analysis": analysis.grade(values, mass, [width for _, width in ordered])}
    return custody.write_once(args.out, result)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("grade-manifest", "native-stage", "jobs", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("grade-sha256", "native-sha256", "jobs-sha256"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        digest = run(args, Path("/blue/uf-dsi")/os.environ["USER"], os.getenv("SLURM_JOB_ID", ""))
    except (OSError, ValueError, TypeError, KeyError, IndexError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Independent gold/other KL grade stopped ({type(error).__name__}).") from None
    print(digest, args.out.name)


if __name__ == "__main__":
    main()
