"""Score the independently sealed Texas role using only its blinded prefilled prompts."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path

import response_stock as ohio


FAMILIES, VIEWS = 48, 1728
PREFILL_IDS = ohio.PREFILL_APPEND
CHOICES = ohio.CHOICES[ohio.PREFILL]
WIRE_STUDY = "kam-census-texas-answer-prefill-held-wire-v1"
ISSUANCE_STUDY = "kam-census-texas-answer-prefill-held-issuance-v1"
WORKER_STUDY = "kam-census-texas-answer-prefill-held-worker-v1"
TAPE_STUDY = "kam-census-texas-answer-prefill-held-scores-v1"
TAPE_NAME, SAFE_NAME = "scores.private.json", "execution.safe.json"
OHIO_GRADE = "c6b2b83a923d8760068438b04429ea4841d9e74c0f07b11c2aced02143f77d3d"
SCOPE = "Texas publisher-state holdout conditional on fixed Answer: prefix"
FORMAT = {"assistant_prefix": "Answer:", "prefix_token_ids": list(PREFILL_IDS),
          "choice_token_ids": list(CHOICES), "max_prompt_tokens": 160,
          "unchanged_original_body": True, "unavailable_prefill_views": 0}
ISSUANCE_FIELDS = ("study job_id protocol_sha256 stage_sha256 history_authority_sha256 ohio_development_grade_sha256 "
                   "scope source_projection geometry format model_run held_outcomes_opened "
                   "any_individual_records_exported geometry_pass view_count artifacts failure_category").split()
require = ohio.require


def load_json(stock, path, pin, *, private=False, max_bytes=4 * 1024**2):
    return json.loads(stock.pinned_bytes(path, pin, private=private, max_bytes=max_bytes),
                      object_pairs_hook=stock.unique_fields)


def admit_issuance(args, stock):
    stock.pinned_bytes(args.protocol, args.protocol_sha256)
    stock.pinned_bytes(args.role_stage_manifest, args.role_stage_sha256)
    stock.pinned_bytes(args.stage_manifest, args.stage_sha256)
    receipt = load_json(stock, args.issuance, args.issuance_sha256)
    require(stock.exact_fields(receipt, ISSUANCE_FIELDS) and receipt["study"] == ISSUANCE_STUDY
            and str(receipt["job_id"]) == args.role_job and receipt["scope"] == SCOPE
            and receipt["protocol_sha256"] == args.protocol_sha256
            and receipt["stage_sha256"] == args.role_stage_sha256
            and receipt["history_authority_sha256"] == args.history_authority_sha256
            and receipt["ohio_development_grade_sha256"] == OHIO_GRADE
            and receipt["format"] == FORMAT and receipt["geometry_pass"] is True
            and receipt["view_count"] == VIEWS and receipt["failure_category"] is None
            and receipt["model_run"] is receipt["held_outcomes_opened"] is False
            and receipt["any_individual_records_exported"] is False,
            "the source seal does not authorize this exact Texas role")
    geometry = receipt["geometry"]
    require(geometry["state"] == "Texas" and geometry["selected_families"] == FAMILIES
            and geometry["matched_position_counts"] == [12, 12, 12, 12]
            and geometry["source_passed"] is True and geometry["model_executed"] is False,
            "the source seal lost the complete Texas geometry")
    pins = receipt["artifacts"]
    require(stock.exact_fields(pins, ("worker_wire_sha256", "owner_orientation_sha256"))
            and all(stock.is_digest(pin) for pin in pins.values())
            and pins["worker_wire_sha256"] == args.wire_sha256,
            "role manifest does not commit both worker and owner data")
    return receipt


def validate_wire(wire, stock):
    require(stock.exact_fields(wire, ("study", "rows")) and wire["study"] == WIRE_STUDY
            and type(wire["rows"]) is list and len(wire["rows"]) == VIEWS,
            "ill-shaped Texas wire")
    first = ohio.USER_HEADER + ohio.ABC_INSTRUCTION
    last = ohio.ASSISTANT_SUFFIX + PREFILL_IDS
    rows = wire["rows"]
    prompts, ids = set(), []
    for row in rows:
        require(stock.exact_fields(row, ("id", "input_ids")) and stock.is_digest(row["id"]),
                "blind wire contains extra metadata or a malformed handle")
        words = row["input_ids"]
        require(type(words) is list and len(first) + len(last) < len(words) <= FORMAT["max_prompt_tokens"]
                and all(type(word) is int and 0 <= word < ohio.VOCABULARY for word in words)
                and tuple(words[:len(first)]) == first and tuple(words[-len(last):]) == last
                and all(word < ohio.USER_HEADER[0] for word in words[len(first):-len(last)]),
                "native prompt has a changed wrapper, instruction, prefix, width or token")
        prompts.add(tuple(words))
        ids.append(row["id"])
    require(len(prompts) == len(set(ids)) == VIEWS,
            "Texas prompts and blind handles must be unique")
    return rows


def canary_indices(rows):
    ordered = sorted(range(len(rows)), key=lambda index: (len(rows[index]["input_ids"]), index))
    require(len(ordered) >= 2, "canaries require two distinct views")
    return ordered[0], ordered[-1]


def score_rows(rows, read, native):
    canaries = canary_indices(rows)
    records = {}
    for index in canaries:
        words = rows[index]["input_ids"]
        first = native.checked_logits(read(words)).clone()
        second = native.checked_logits(read(words))
        require(native.same_words(first, second), "extreme-width full-vocabulary replay changed")
        records[index] = ohio.letter_read(first, CHOICES, native)
    for index, row in enumerate(rows):
        if index not in records:
            records[index] = ohio.letter_read(native.checked_logits(read(row["input_ids"])), CHOICES, native)
    return [{"id": row["id"], **records[index]} for index, row in enumerate(rows)]


def receipt(args, stock, native, job, rows):
    widths = [len(rows[index]["input_ids"]) for index in canary_indices(rows)]
    return stock.receipt_fields(args, native, job, widths) | {
        "phase": "blind_texas_answer_prefill", "families": FAMILIES, "views": VIEWS,
        "option_token_ids": list(CHOICES), "role_stage_sha256": args.role_stage_sha256,
        "role_job_id": args.role_job, "history_authority_sha256": args.history_authority_sha256,
    }


def verify_tokenizer(directory, stock, native):
    from tokenizers import Tokenizer

    payload = stock.pinned_bytes(directory / "tokenizer.json", native.TOKENIZER_PIN, max_bytes=16 * 1024**2)
    tokenizer = Tokenizer.from_str(payload.decode("utf-8"))
    text = ("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nUse the supplied table."
            "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nAnswer:")
    baseline = tokenizer.encode(text, add_special_tokens=False).ids
    require(tuple(baseline[-2:]) == PREFILL_IDS
            and all(tokenizer.encode(text + " " + letter, add_special_tokens=False).ids == baseline + [choice]
                    for letter, choice in zip("ABC", CHOICES, strict=True)),
            "forced prefix has a different represented continuation")


def run(args):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    stock = ohio.load_stock_helper(args.stock_helper)
    require(stock.owner_directory(args.wire.parent) and stock.owner_directory(args.output_dir.parent)
            and not os.path.lexists(args.output_dir)
            and all(not os.path.lexists(args.wire.parent / entry) for entry in stock.FORBIDDEN_WORKER_ENTRIES),
            "worker requires isolated blind input and fresh protected output")
    admit_issuance(args, stock)
    rows = validate_wire(load_json(stock, args.wire, args.wire_sha256, private=True), stock)
    native = stock.load_native_helper(args.native_helper)
    job = os.environ.get("SLURM_JOB_ID", "")
    require(stock.JOB.fullmatch(job) and "SLURM_ARRAY_TASK_ID" not in os.environ,
            "one registered Slurm job is required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native.native_precision(torch) == native.REFERENCE_PRECISION,
            "the approved single-RTX native BF16 runtime is required")
    model_dir = native.admit_model(args.model_root)
    verify_tokenizer(model_dir, stock, native)
    model = native.load_reader(model_dir)

    def read(words):
        return native.b1_last_logits(model, words, device="cuda",
                                     mixed_precision=lambda: torch.autocast("cuda", dtype=torch.bfloat16))

    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        scores = score_rows(rows, read, native)
    require(native.native_precision(torch) == native.REFERENCE_PRECISION,
            "native scorer changed precision during evaluation")
    metadata = receipt(args, stock, native, job, rows)
    args.output_dir.mkdir(mode=0o700)
    tape = native.write_once(args.output_dir / TAPE_NAME, metadata | {"study": TAPE_STUDY, "records": scores})
    pin = native.write_once(args.output_dir / SAFE_NAME, metadata | {"study": WORKER_STUDY, "score_tape_sha256": tape})
    print(pin, SAFE_NAME)


def add_role_arguments(cli):
    for name in ("wire", "issuance", "protocol", "role-stage-manifest", "stage-manifest", "stock-helper", "native-helper"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("wire-sha256", "issuance-sha256", "protocol-sha256", "role-job",
                 "role-stage-sha256", "stage-sha256", "history-authority-sha256"):
        cli.add_argument(f"--{name}", required=True)


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    add_role_arguments(cli)
    cli.add_argument("--model-root", type=Path, required=True)
    cli.add_argument("--output-dir", type=Path, required=True)
    run(cli.parse_args())


if __name__ == "__main__":
    main()
