"""Authenticate complete blind reader tapes and release only frozen aggregate measures."""

from argparse import ArgumentParser
import json
from pathlib import Path

import reduce_singleton_stock
import run_stock as worker


STUDY = "kam-wikisql-singleton-stock-engineering-result-v1"
ROLE = "kam-wikisql-singleton-stock-engineering-seal-v1"
GEOMETRY = "197a7d85e183c18e8aa581c4558fd2a918007ba09e275e09f3f223768fc96f78"
TRAIN = "068c765b7105fff5d627f58676d8e4f76f54530368c8576648d87c56322f7cbe"
STRATA = ("same_question_shell", "complement")
MODEL = {"id": worker.MODEL_ID, "revision": worker.MODEL_REVISION, "receipt_sha256": worker.MODEL_RECEIPT,
         "tokenizer_sha256": worker.TOKENIZER_PIN, "tokenizer_config_sha256": worker.TOKENIZER_CONFIG_PIN}
require = worker.require


def protected_json(path, pin):
    return json.loads(worker.signed(path, pin, owner_private=True), object_pairs_hook=worker.unique_fields)


def match_fields(actual, expected):
    require(type(actual) is dict and all(actual.get(key) == value for key, value in expected.items()),
            "a completed engineering manifest differs from its registered scope")


def role_manifest(args):
    role = protected_json(args.blind_source / "role.safe.json", args.role_sha256)
    match_fields(role, {"study": ROLE, "protocol_sha256": worker.PROTOCOL_PIN, "geometry_receipt_sha256": GEOMETRY,
                        "train_capacity_sha256": TRAIN, "tokenizer_sha256": worker.TOKENIZER_PIN,
                        "tokenizer_config_sha256": worker.TOKENIZER_CONFIG_PIN, "authoritative_geometry_replayed": True,
                        "qualified_source_components": 85, "assigned_components": 24,
                        "assigned_by_stratum": dict.fromkeys(STRATA, 12), "unissued_qualified_components": 61,
                        "table_views": 192, "shared_neutral_views": 96, "official_test_members_decoded": False,
                        "unissued_prompts_exported": False, "model_scored": False, "worker_contains_owner_orientation": False})
    require(len(role["shards"]) == 3 and {row["shard_index"] for row in role["shards"]} == {0, 1, 2},
            "all three frozen blind shards must be supplied exactly once")
    return role


def worker_records(args, role):
    shards = {row["shard_index"]: row for row in role["shards"]}
    require(len(args.state) == 3 and {row[0] for row in args.state} == {"0", "1", "2"},
            "complete independent terminal worker commitments required")
    jobs, array_jobs = set(), set()
    all_rows, receipts = {}, {}
    for index_text, job_id, array_job, result_sha, tape_sha in args.state:
        index = int(index_text)
        require(all(worker.JOB.fullmatch(job) for job in (job_id, array_job)) and job_id not in jobs
                and job_id != args.grade_job_id, "invalid or repeated worker scheduler identity")
        jobs.add(job_id)
        array_jobs.add(array_job)
        shard = shards[index]
        match_fields(shard, {"filename": f"shard-{index}.json", "shard_index": index, "components": 8, "views": 96})
        wire_path = args.blind_source / shard["filename"]
        require(wire_path.stat().st_size == shard["bytes"], "blind wire size differs")
        wire = protected_json(wire_path, shard["sha256"])
        rows = worker.validate_wire(wire, index)
        widths = [len(row["input_ids"]) for row in rows]
        output = args.worker_output / f"shard-{index}"
        require(worker.owner_directory(output), "shard outputs need protected paths")
        common = {"phase": "blind_stock", "protocol_sha256": worker.PROTOCOL_PIN, "wire_sha256": shard["sha256"],
                  "shard_index": index, "job_id": job_id, "array_job_id": array_job, "model": MODEL,
                  "native_precision": worker.REFERENCE_PRECISION, "components": 8, "views": 96,
                  "canary_widths": [min(widths), max(widths)], "canary_full_vocabulary_fp32_exact": True,
                  "canary_compared_words": 2 * worker.VOCABULARY, "native_batch_size": 1,
                  "native_sdpa_uncached": True, "option_token_ids": [32, 33], "owner_key_opened": False}
        safe = protected_json(output / worker.RECEIPT_NAME, result_sha)
        require(safe == {**common, "study": worker.RECEIPT_STUDY, "score_tape_sha256": tape_sha},
                "stock worker receipt does not match its full audited envelope")
        tape = protected_json(output / worker.TAPE_NAME, tape_sha)
        require(set(tape) == {*common, "study", "records"}
                and {key: val for key, val in tape.items() if key != "records"} == {**common, "study": worker.TAPE_STUDY}
                and isinstance(tape["records"], list) and len(tape["records"]) == 96,
                "score tape envelope or completeness differs")
        require([(row["case_id"], row["id"]) for row in tape["records"]] ==
                [(row["case_id"], row["id"]) for row in rows], "score tape differs from blind case and view order")
        all_rows[index] = tape["records"]
        receipts[str(index)] = {"raw_job": job_id, "array_job": array_job,
                                "worker_receipt_sha256": result_sha, "score_tape_sha256": tape_sha}
    require(len(array_jobs) == 1, "all three shards must belong to the same frozen model submission")
    return all_rows, receipts


def run(args):
    require(worker.owner_directory(args.blind_source) and worker.owner_directory(args.worker_output)
            and worker.owner_directory(args.output.parent) and worker.owner_directory(args.owner_key.parent)
            and worker.JOB.fullmatch(args.grade_job_id) and worker.is_digest(args.stage_sha256),
            "unsafe reducer directory or identifier")
    worker.signed(args.protocol, worker.PROTOCOL_PIN, return_bytes=False)
    role = role_manifest(args)
    records, receipts = worker_records(args, role)
    require(args.owner_key.stat().st_size == role["owner_key_bytes"], "owner key length differs")
    grades = reduce_singleton_stock.score(protected_json(args.owner_key, role["owner_key_sha256"]), records)
    return worker.write_once(args.output, {"study": STUDY, "protocol_sha256": worker.PROTOCOL_PIN,
        "geometry_receipt_sha256": GEOMETRY, "role_manifest_sha256": args.role_sha256, "stage_sha256": args.stage_sha256,
        "grade_job_id": args.grade_job_id, "shards": receipts, "model": MODEL, "analysis": grades,
        "per_case_scores_exported": False, "owner_key_opened_after_all_workers": True,
        "official_test_members_decoded": False, "unissued_components_scored": False})


def main():
    args = ArgumentParser(description=__doc__)
    for name in ("protocol", "blind-source", "worker-output", "owner-key", "output"):
        args.add_argument(f"--{name}", required=True, type=Path)
    for name in ("role-sha256", "stage-sha256", "grade-job-id"):
        args.add_argument(f"--{name}", required=True)
    args.add_argument("--state", action="append", nargs=5, required=True)
    print(run(args.parse_args()), flush=True)


if __name__ == "__main__":
    main()
