#!/usr/bin/env python3
"""Score an authenticated, label-free WikiSQL shard with untouched native Llama."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import re
import stat


PROTOCOL_PIN = "e1c34ebddfe19f92418b6aa3ec057baed3b74ddd77dacfd7a555eb90825dae98"
MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"
MODEL_REVISION = "uf-hpg-2024-04-19"
MODEL_RECEIPT = "d05cf9e23791cef700188ca67c41c889cb94c69c038b00af1c8fe21de5b505ab"
TOKENIZER_PIN = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
TOKENIZER_CONFIG_PIN = "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94"
REFERENCE_PRECISION = {
    "torch": "2.8.0+cu128",
    "cuda": "12.8",
    "gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    "float32_matmul_precision": "highest",
    "matmul_allow_tf32": False,
}

WIRE_STUDY = "kam-wikisql-singleton-stock-worker-wire-v1"
TAPE_STUDY = "kam-wikisql-singleton-stock-worker-results-v1"
RECEIPT_STUDY = "kam-wikisql-singleton-stock-worker-safe-v1"
TAPE_NAME = "stock-scores.private.json"
RECEIPT_NAME = "stock-worker.safe.json"
SHARD_INDICES = (0, 1, 2)
COMPONENTS, VIEWS_PER_COMPONENT = 8, 12
VIEWS = COMPONENTS * VIEWS_PER_COMPONENT
MAX_CONTEXT, VOCABULARY = 8192, 128256
CHOICES = (32, 33)
USER_HEADER = (128000, 128006, 882, 128007, 271)
ASSISTANT_SUFFIX = (128009, 128006, 78191, 128007, 271)
HEX = re.compile(r"[0-9a-f]{64}\Z")
JOB = re.compile(r"[1-9][0-9]*\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact_fields(value, fields):
    return type(value) is dict and set(value) == set(fields)


def is_digest(value):
    return type(value) is str and HEX.fullmatch(value) is not None


def unique_fields(pairs):
    value = dict(pairs)
    require(len(value) == len(pairs), "duplicate field in the sealed wire")
    return value


def owner_directory(path):
    status = path.stat(follow_symlinks=False)
    return (stat.S_ISDIR(status.st_mode) and stat.S_IMODE(status.st_mode) == 0o700
            and status.st_uid == os.getuid())


def signed(path, expected, *, owner_private=False, return_bytes=True):
    require(is_digest(expected), "a supplied content digest is invalid")
    if owner_private:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        stream = os.fdopen(fd, "rb")
    else:
        stream = path.open("rb")
    with stream:
        status = os.fstat(stream.fileno())
        require(stat.S_ISREG(status.st_mode), "expected a regular committed input")
        if owner_private:
            require(status.st_uid == os.getuid() and stat.S_IMODE(status.st_mode) == 0o600,
                    "the blind wire needs owner-only mode 0600")
        if return_bytes:
            value = stream.read()
            checksum = sha256(value).hexdigest()
        else:
            checksum = file_digest(stream, "sha256").hexdigest()
            value = None
    require(checksum == expected, "a frozen content digest changed")
    return value


def validate_wire(wire, shard_index):
    require(exact_fields(wire, {"study", "protocol_sha256", "shard_index", "option_token_ids", "rows"})
            and wire["study"] == WIRE_STUDY and wire["protocol_sha256"] == PROTOCOL_PIN
            and type(wire["shard_index"]) is int and wire["shard_index"] == shard_index
            and shard_index in SHARD_INDICES and type(wire["option_token_ids"]) is list
            and tuple(wire["option_token_ids"]) == CHOICES
            and all(type(token) is int for token in wire["option_token_ids"])
            and type(wire["rows"]) is list and len(wire["rows"]) == VIEWS,
            "the blind shard envelope does not match the registered study")
    count = Counter()
    view_ids = set()
    previous = ""
    start, end = len(USER_HEADER), len(ASSISTANT_SUFFIX)
    for row in wire["rows"]:
        require(exact_fields(row, {"case_id", "id", "input_ids"})
                and is_digest(row["case_id"]) and is_digest(row["id"]) and previous < row["id"],
                "the blind shard lost its exact opaque row schema or strict view order")
        tokens = row["input_ids"]
        require(type(tokens) is list and start + end < len(tokens) <= MAX_CONTEXT - 1
                and all(type(token) is int and 0 <= token < VOCABULARY for token in tokens)
                and tuple(tokens[:start]) == USER_HEADER and tuple(tokens[-end:]) == ASSISTANT_SUFFIX
                and all(token < USER_HEADER[0] for token in tokens[start:-end]),
                "the blind B1 prompt lost its native unpadded chat geometry or context bound")
        previous = row["id"]
        count[row["case_id"]] += 1
        view_ids.add(previous)
    require(len(count) == COMPONENTS and all(views == VIEWS_PER_COMPONENT for views in count.values())
            and set(count).isdisjoint(view_ids), "opaque case rosters or view counts changed")
    return wire["rows"]


def admit_wire(args):
    require(args.protocol_sha256 == PROTOCOL_PIN, "the requested stock protocol is not the registered commitment")
    signed(args.protocol, PROTOCOL_PIN, return_bytes=False)
    require(owner_directory(args.output_dir.parent) and not os.path.lexists(args.output_dir),
            "the worker requires an unused result directory under an owner-only parent")
    raw = signed(args.wire, args.wire_sha256, owner_private=True)
    return validate_wire(json.loads(raw, object_pairs_hook=unique_fields), args.shard_index)


def scheduler_identity(shard_index, environment):
    job = environment.get("SLURM_JOB_ID", "")
    array = environment.get("SLURM_ARRAY_JOB_ID", "")
    require(JOB.fullmatch(job) and JOB.fullmatch(array)
            and environment.get("SLURM_ARRAY_TASK_ID") == str(shard_index),
            "the registered Slurm array task must identify its shard")
    return job, array


def admit_model(root):
    directory = root / "model"
    require((root / "model-origin.txt").read_text("utf-8").splitlines() == [MODEL_ID, MODEL_REVISION],
            "the approved untouched Llama model identity changed")
    manifest = signed(root / "model-sha256.txt", MODEL_RECEIPT).decode("ascii")
    fingerprints = {}
    for line in manifest.splitlines():
        checksum, filename = line.split()
        require(is_digest(checksum) and Path(filename).name == filename
                and filename not in ("", ".", "..") and filename not in fingerprints,
                "unexpected row in the approved model manifest")
        fingerprints[filename] = checksum
    shard_names = {f"model-{index:05d}-of-00004.safetensors" for index in range(1, 5)}
    fixed = {"config.json", "model.safetensors.index.json", "tokenizer.json"}
    require(fingerprints.keys() == fixed | shard_names and fingerprints["tokenizer.json"] == TOKENIZER_PIN,
            "the approved model weights, configuration or tokenizer are absent")
    require({path.name for path in directory.glob("*.safetensors")} == shard_names,
            "the approved model directory must contain exactly its four registered weight shards")
    signed(directory / "tokenizer_config.json", TOKENIZER_CONFIG_PIN, return_bytes=False)
    for filename, expected in sorted(fingerprints.items()):
        signed(directory / filename, expected, return_bytes=False)
    return directory


def native_precision(torch):
    return {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
    }


def load_reader(directory):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    require(tokenizer.bos_token_id == USER_HEADER[0]
            and [tokenizer.encode(letter, add_special_tokens=False) for letter in ("A", "B")]
            == [[token] for token in CHOICES], "native A/B tokens changed")
    model = AutoModelForCausalLM.from_pretrained(
        directory, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
        use_safetensors=True
    ).cuda().eval()
    model.requires_grad_(False)
    config = model.config
    require(config.model_type == "llama" and config.vocab_size == VOCABULARY
            and config.hidden_size == 4096 and config.num_hidden_layers == 32
            and config.max_position_embeddings >= MAX_CONTEXT and config._attn_implementation == "sdpa"
            and not model.training and tuple(model.lm_head.weight.shape) == (VOCABULARY, 4096)
            and model.lm_head.weight.dtype == torch.bfloat16 and model.lm_head.bias is None,
            "the reader no longer matches untouched native BF16 Llama")
    return model


def b1_last_logits(model, tokens, *, device, mixed_precision):
    """Match the native one-target B1 path with no adapter or LM head on prior rows."""
    import torch

    words = torch.tensor([tokens], dtype=torch.long, device=device)
    mask = torch.ones_like(words, dtype=torch.bool)
    positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
    with torch.inference_mode(), mixed_precision():
        output = model.model(input_ids=words, attention_mask=mask, position_ids=positions,
                             past_key_values=None, use_cache=False)
        hidden = output.last_hidden_state
        require(output.past_key_values is None and hidden.shape[:2] == words.shape
                and hidden.dtype == torch.bfloat16, "the native prefill changed sequence shape, cache or BF16 dtype")
        logits = model.lm_head(hidden[0, len(tokens) - 1:])
    require(logits.shape == (1, VOCABULARY) and logits.dtype == torch.bfloat16,
            "the native final-row LM head is not the full BF16 vocabulary projection")
    return logits[0].float()


def same_words(left, right):
    import torch

    return left.shape == right.shape and left.dtype == right.dtype and left.device == right.device and torch.equal(
        left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)
    )


def checked_logits(value):
    import torch

    require(isinstance(value, torch.Tensor) and value.shape == (VOCABULARY,) and value.dtype == torch.float32
            and bool(torch.isfinite(value).all()), "the complete native FP32 vocabulary scores are not finite")
    return value


def record(row, logits):
    scored = logits[CHOICES[0]:CHOICES[1] + 1].tolist()
    require(all(math.isfinite(value) for value in scored), "native A/B scores are nonfinite")
    return {
        "case_id": row["case_id"],
        "id": row["id"],
        "a_logit": scored[0],
        "b_logit": scored[1],
        "top1_token_id": int(logits.argmax()),
    }


def score_rows(rows, read):
    widths = [len(row["input_ids"]) for row in rows]
    short = min(range(len(widths)), key=lambda index: (widths[index], index))
    long = max(range(len(widths)), key=lambda index: (widths[index], index))
    records = {}
    for index in (short, long):
        row = rows[index]
        first = checked_logits(read(row["input_ids"])).clone()
        second = checked_logits(read(row["input_ids"]))
        require(same_words(first, second), "an extreme-width duplicate changed a native FP32 score word")
        records[index] = record(row, first)
        del first, second
    for index, row in enumerate(rows):
        if index not in records:
            records[index] = record(row, checked_logits(read(row["input_ids"])))
    return [records[index] for index in range(len(rows))], [widths[short], widths[long]]


def write_once(path, value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256(encoded).hexdigest()


def publish(output_dir, args, job, array, precision, records, canary_widths):
    receipt = {
        "phase": "blind_stock",
        "protocol_sha256": PROTOCOL_PIN,
        "wire_sha256": args.wire_sha256,
        "shard_index": args.shard_index,
        "job_id": job,
        "array_job_id": array,
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION, "receipt_sha256": MODEL_RECEIPT,
                  "tokenizer_sha256": TOKENIZER_PIN, "tokenizer_config_sha256": TOKENIZER_CONFIG_PIN},
        "native_precision": precision,
        "components": COMPONENTS,
        "views": VIEWS,
        "canary_widths": canary_widths,
        "canary_full_vocabulary_fp32_exact": True,
        "canary_compared_words": 2 * VOCABULARY,
        "native_batch_size": 1,
        "native_sdpa_uncached": True,
        "option_token_ids": list(CHOICES),
        "owner_key_opened": False,
    }
    output_dir.mkdir(mode=0o700)
    score_pin = write_once(output_dir / TAPE_NAME, {**receipt, "study": TAPE_STUDY, "records": records})
    write_once(output_dir / RECEIPT_NAME, {**receipt, "study": RECEIPT_STUDY, "score_tape_sha256": score_pin})


def run(args):
    import torch

    rows = admit_wire(args)
    job, array = scheduler_identity(args.shard_index, os.environ)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native_precision(torch) == REFERENCE_PRECISION, "the registered one-GPU RTX/BF16 runtime is required")
    model = load_reader(admit_model(args.model_root))

    def read(tokens):
        return b1_last_logits(model, tokens, device="cuda",
                              mixed_precision=lambda: torch.autocast("cuda", dtype=torch.bfloat16))

    records, canaries = score_rows(rows, read)
    require(native_precision(torch) == REFERENCE_PRECISION, "the native precision changed during scoring")
    publish(args.output_dir, args, job, array, REFERENCE_PRECISION, records, canaries)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for path in ("wire", "protocol", "model-root", "output-dir"):
        parser.add_argument("--" + path, type=Path, required=True)
    for pin in ("wire-sha256", "protocol-sha256"):
        parser.add_argument("--" + pin, required=True)
    parser.add_argument("--shard-index", type=int, choices=SHARD_INDICES, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
