"""Score one sealed 864-view Ohio engineering role with untouched native BF16 Llama."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
from types import ModuleType


WIRE_STUDY = "kam-census-ohio-tract-binding-engineering-v1"
ISSUANCE_STUDY = "kam-census-ohio-engineering-issuance-v1"
TAPE_STUDY = "kam-census-ohio-blind-stock-worker-results-v1"
SAFE_STUDY = "kam-census-ohio-blind-stock-worker-safe-v1"
TAPE_NAME, SAFE_NAME = "stock-scores.private.json", "stock-worker.safe.json"
PROTOCOL_SHA256 = "0264d6b14b01ea2291465f62991078a91eac9603e8502025d37042906726d89a"
NATIVE_HELPER_SHA256 = "5e00d599ebce5a02c0c017c7323ff08f1a320635f3079af80de0a204160550a4"
FAMILIES, VIEWS, MAX_TOKENS = 24, 864, 160
VOCABULARY = 128256
CHOICES = (32, 33, 34)
USER_HEADER = (128000, 128006, 882, 128007, 271)
ASSISTANT_SUFFIX = (128009, 128006, 78191, 128007, 271)
HEX = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
JOB = re.compile(r"[1-9][0-9]*\Z", re.ASCII)
FORBIDDEN_WORKER_ENTRIES = ("owner", "orientation.private.json", "owner-orientation.private.json",
                            "owner-key.private.json", "grade-key.private.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def is_digest(value):
    return type(value) is str and HEX.fullmatch(value) is not None


def exact_fields(value, fields):
    return type(value) is dict and set(value) == set(fields)


def unique_fields(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate field in a sealed worker input")
    return result


def owner_directory(path):
    info = path.lstat()
    return (stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) in (0o700, 0o2700)
            and info.st_uid == os.geteuid())


def pinned_bytes(path, pin, *, private=False, max_bytes=4*1024**2):
    require(is_digest(pin), "worker needs an independently supplied SHA-256")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= max_bytes, "invalid sealed input extent")
        if private:
            require(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o600,
                    "blind wire requires owner-only mode 0600")
        payload = stream.read(max_bytes + 1)
    require(len(payload) == info.st_size and sha256(payload).hexdigest() == pin, "sealed worker input changed")
    return payload


def validate_wire(wire):
    """Admit exact blind inputs; no role, grade, family or orientation keys."""
    require(exact_fields(wire, ("study", "rows")) and wire["study"] == WIRE_STUDY
            and type(wire["rows"]) is list and len(wire["rows"]) == VIEWS,
            "worker wire differs from the frozen Ohio envelope")
    ids, prompts = set(), set()
    for row in wire["rows"]:
        require(exact_fields(row, ("id", "input_ids")) and is_digest(row["id"]) and row["id"] not in ids,
                "unexpected, sensitive or duplicated worker row metadata")
        words = row["input_ids"]
        require(type(words) is list and len(USER_HEADER)+len(ASSISTANT_SUFFIX) < len(words) <= MAX_TOKENS
                and all(type(i) is int and 0 <= i < VOCABULARY for i in words)
                and tuple(words[:len(USER_HEADER)]) == USER_HEADER and tuple(words[-len(ASSISTANT_SUFFIX):]) == ASSISTANT_SUFFIX
                and all(i < USER_HEADER[0] for i in words[len(USER_HEADER):-len(ASSISTANT_SUFFIX)]),
                "sealed worker prompt lost native B1 geometry or contains a reserved token")
        prompt = tuple(words)
        require(prompt not in prompts, "Ohio worker prompts are not distinct")
        prompts.add(prompt)
        ids.add(row["id"])
    return wire["rows"]


def admit(args):
    require(owner_directory(args.wire.parent) and owner_directory(args.output_dir.parent)
            and not os.path.lexists(args.output_dir), "an isolated blind wire and fresh protected output are required")
    require(all(not os.path.lexists(args.wire.parent / name) for name in FORBIDDEN_WORKER_ENTRIES),
            "owner orientation must not be present inside the blind worker input directory")
    require(args.protocol_sha256 == PROTOCOL_SHA256, "the Ohio stock protocol pin differs")
    pinned_bytes(args.protocol, PROTOCOL_SHA256)
    pinned_bytes(args.stage_manifest, args.stage_sha256)
    receipt = json.loads(pinned_bytes(args.issuance, args.issuance_sha256), object_pairs_hook=unique_fields)
    require(type(receipt) is dict and receipt.get("study") == ISSUANCE_STUDY
            and receipt.get("scope") == "Ohio engineering only" and receipt.get("geometry_pass") is True
            and receipt.get("view_count") == VIEWS and receipt.get("max_prompt_tokens") == MAX_TOKENS
            and receipt.get("protocol_sha256") == args.protocol_sha256 and receipt.get("model_run") is False
            and receipt.get("texas_role_issued") is False and receipt.get("held_role_issued") is False
            and receipt.get("any_individual_records_exported") is False
            and exact_fields(receipt.get("geometry"), {"state", "required", "eligible_counties",
                "preassignment_position_capacity", "matched_position_counts", "selected_families", "owner_key_sha256",
                "option_ids", "counts", "geometry_rejections", "source_passed", "model_executed"})
            and receipt["geometry"]["state"] == "Ohio" and receipt["geometry"]["source_passed"] is True
            and receipt["geometry"]["selected_families"] == FAMILIES
            and receipt["geometry"]["matched_position_counts"] == [6,6,6,6]
            and receipt["geometry"]["option_ids"] == list(CHOICES)
            and receipt["geometry"]["model_executed"] is False
            and exact_fields(receipt.get("artifacts"), {"worker_wire_sha256", "worker_geometry_sha256", "owner_label_sha256"})
            and all(is_digest(value) for value in receipt["artifacts"].values())
            and receipt["artifacts"]["worker_wire_sha256"] == args.wire_sha256,
            "the safe owner issuance does not attest this exact worker role")
    wire = json.loads(pinned_bytes(args.wire, args.wire_sha256, private=True), object_pairs_hook=unique_fields)
    return validate_wire(wire)


def load_native_helper(path):
    """Reuse the exact prior native B1 full-vocabulary implementation without adapting it."""
    package = ModuleType("frozen_wikisql_singleton_stock")
    package.__file__ = str(path)
    source = pinned_bytes(path, NATIVE_HELPER_SHA256)
    exec(compile(source, str(path), "exec"), package.__dict__)
    return package


def finalize_record(row, scores, native):
    import torch

    choices = scores[CHOICES[0]:CHOICES[-1] + 1].detach().to("cpu", copy=True)
    words = choices.tolist()
    require(len(words) == len(CHOICES) and all(math.isfinite(value) for value in words)
            and native.same_words(choices, torch.tensor(words, dtype=torch.float32))
            and native.same_words(choices, choices.bfloat16().float()),
            "native menu logits lost exact float32 promotion of the BF16 words")
    return {"id": row["id"], "choice_logits": words, "top1_token_id": int(scores.argmax())}


def score_rows(rows, read, native):
    widths = [len(row["input_ids"]) for row in rows]
    short = min(range(len(rows)), key=lambda i: (widths[i], i))
    long = max(range(len(rows)), key=lambda i: (widths[i], i))
    require(short != long, "the two canaries must be different blinded views")
    canary_indices = {short, long}
    # Issue both repetitions before scoring the rest of this fixed, blind tape.
    records = {}
    for index in (short, long):
        row = rows[index]
        first = native.checked_logits(read(row["input_ids"])).clone()
        second = native.checked_logits(read(row["input_ids"]))
        require(native.same_words(first, second), "an extreme-width duplicate changed a native full-vocabulary word")
        records[index] = finalize_record(row, first, native)
        del first, second
    for index, row in enumerate(rows):
        if index not in canary_indices:
            records[index] = finalize_record(row, native.checked_logits(read(row["input_ids"])), native)
    return [records[index] for index in range(len(rows))], [widths[short], widths[long]]


def receipt_fields(args, native, job_id, widths):
    return {
        "phase": "blind_stock", "protocol_sha256": args.protocol_sha256, "stage_sha256": args.stage_sha256,
        "issuance_sha256": args.issuance_sha256, "wire_sha256": args.wire_sha256,
        "native_helper_sha256": NATIVE_HELPER_SHA256, "job_id": job_id,
        "model": {"id": native.MODEL_ID, "revision": native.MODEL_REVISION, "receipt_sha256": native.MODEL_RECEIPT,
                  "tokenizer_sha256": native.TOKENIZER_PIN, "tokenizer_config_sha256": native.TOKENIZER_CONFIG_PIN},
        "native_precision": native.REFERENCE_PRECISION, "families": FAMILIES, "views": VIEWS,
        "canary_widths": widths, "canary_full_vocabulary_fp32_exact": True, "canary_compared_words": 2*VOCABULARY,
        "native_batch_size": 1, "native_sdpa_uncached": True, "native_flash_only": True,
        "option_token_ids": list(CHOICES), "owner_orientation_opened": False,
    }


def publish(args, native, job_id, widths, records):
    require(len(records) == VIEWS, "cannot issue an incomplete stock tape")
    shared = receipt_fields(args, native, job_id, widths)
    args.output_dir.mkdir(mode=0o700)
    tape_pin = native.write_once(args.output_dir / TAPE_NAME, {**shared, "study": TAPE_STUDY, "records": records})
    safe_pin = native.write_once(args.output_dir / SAFE_NAME, {**shared, "study": SAFE_STUDY, "score_tape_sha256": tape_pin})
    print(safe_pin, SAFE_NAME)


def run(args):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from tokenizers import Tokenizer

    rows = admit(args)
    native = load_native_helper(args.native_helper)
    job_id = os.environ.get("SLURM_JOB_ID", "")
    require(JOB.fullmatch(job_id) and "SLURM_ARRAY_TASK_ID" not in os.environ,
            "blind Ohio stock requires a single registered non-array job")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native.native_precision(torch) == native.REFERENCE_PRECISION,
            "the registered single RTX native BF16 runtime is required")
    directory = native.admit_model(args.model_root)
    tokenizer = Tokenizer.from_str(pinned_bytes(directory / "tokenizer.json", native.TOKENIZER_PIN, max_bytes=16*1024**2).decode("utf-8"))
    require(tokenizer.token_to_id("<|begin_of_text|>") == USER_HEADER[0]
            and [tokenizer.encode(letter, add_special_tokens=False).ids for letter in "ABC"] == [[i] for i in CHOICES],
            "pinned Llama option token identities differ")
    model = native.load_reader(directory)

    def read(tokens):
        return native.b1_last_logits(model, tokens, device="cuda",
                                     mixed_precision=lambda: torch.autocast("cuda", dtype=torch.bfloat16))

    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        records, widths = score_rows(rows, read, native)
    require(native.native_precision(torch) == native.REFERENCE_PRECISION, "native runtime changed during scoring")
    publish(args, native, job_id, widths, records)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("wire", "issuance", "protocol", "stage-manifest", "native-helper", "model-root", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("wire-sha256", "issuance-sha256", "protocol-sha256", "stage-sha256"):
        parser.add_argument(f"--{name}", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
