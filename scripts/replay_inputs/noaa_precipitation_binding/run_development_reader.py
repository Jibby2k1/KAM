"""Score a sealed development token wire with frozen full-Flash Llama."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path


WIRE_STUDY = "kam-noaa-western-reader-wire-v1"
SCORE_STUDY = "kam-noaa-western-reader-worker-results-v1"
CONTROLS = ("target_only", "full")
OPTION_TOKENS = [32, 33]
VOCABULARY = 128256
BOS = 128000
VIEWS = 112
MODEL_RECEIPT = "d05cf9e23791cef700188ca67c41c889cb94c69c038b00af1c8fe21de5b505ab"
READER_PROTOCOL = "6a9149b7d373a63b1b7152d48534effb8175dd534463be6a775f3509e9025770"
PIN_FIELDS = {"evidence_sha256", "requests_sha256", "tokenizer_sha256", "tokenizer_config_sha256", "renderer_sha256"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def validate_wire(wire):
    if (set(wire) != {"study", "rows", "pins", "option_tokens"} or wire["study"] != WIRE_STUDY
            or wire["option_tokens"] != OPTION_TOKENS or set(wire["pins"]) != PIN_FIELDS
            or not all(map(is_digest, wire["pins"].values())) or len(wire["rows"]) != VIEWS):
        raise ValueError("unexpected development token wire or roster size")
    unique = set()
    for row in wire["rows"]:
        if (set(row) != {"id", "presentations"} or not is_digest(row["id"]) or row["id"] in unique
                or set(row["presentations"]) != set(CONTROLS)):
            raise ValueError("invalid opaque view roster or registered controls")
        unique.add(row["id"])
        for pair in row["presentations"].values():
            if (type(pair) is not list or len(pair) != 2 or not pair[0] or len(pair[0]) != len(pair[1])
                    or pair[0] == pair[1] or any(type(mirror) is not list or mirror[0] != BOS for mirror in pair)
                    or any(type(token) is not int or not 0 <= token < VOCABULARY for mirror in pair for token in mirror)):
                raise ValueError("control lost the equal-width, unpadded native mirror contract")
    return wire


def score_rows(rows, read):
    records = []
    for row in rows:
        margins = {}
        for control in CONTROLS:
            pair = read(row["presentations"][control])
            if len(pair) != 2 or not all(math.isfinite(value) for value in pair):
                raise ValueError("expected two finite raw A/B margins")
            margins[control] = pair
        records.append({"id": row["id"], "margins": margins})
    return records


def run(args):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import linear
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.umask(0o077)
    if (args.wire.is_symlink() or args.wire.stat().st_mode & 0o777 != 0o600
            or args.output.parent.stat().st_mode & 0o777 != 0o700 or args.output.exists()):
        raise ValueError("reader needs an owner-only wire and a fresh owner-only outcome path")
    if digest(args.wire) != args.wire_sha256 or digest(args.protocol) != READER_PROTOCOL:
        raise ValueError("frozen reader protocol or token wire changed")
    wire = validate_wire(json.loads(args.wire.read_bytes()))
    model_directory = args.model_root / "model"
    if (digest(args.model_root / "model-sha256.txt") != MODEL_RECEIPT
            or digest(model_directory / "tokenizer.json") != wire["pins"]["tokenizer_sha256"]
            or digest(model_directory / "tokenizer_config.json") != wire["pins"]["tokenizer_config_sha256"]):
        raise ValueError("model or tokenizer lineage differs from the authenticated carrier")
    tokenizer = AutoTokenizer.from_pretrained(model_directory, local_files_only=True)
    if tokenizer.bos_token_id != BOS or [tokenizer.encode(letter, add_special_tokens=False) for letter in ("A", "B")] != [[32], [33]]:
        raise ValueError("the frozen answer-token convention changed")
    model = AutoModelForCausalLM.from_pretrained(model_directory, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                local_files_only=True).cuda().eval()
    model.requires_grad_(False)
    if (model.config.model_type != "llama" or model.config.vocab_size != VOCABULARY
            or model.config.hidden_size != 4096 or model.config.num_hidden_layers != 32
            or model.lm_head.weight.dtype != torch.bfloat16 or model.lm_head.bias is not None):
        raise ValueError("expected the verified untouched Llama 3 8B readout")
    option_rows = model.lm_head.weight[32:34]

    def read(pair):
        words = torch.tensor(pair, device="cuda", dtype=torch.long)
        hidden = model.model(input_ids=words, use_cache=False).last_hidden_state[:, -1]
        logits = linear(hidden, option_rows).float()
        return (logits[:, 1] - logits[:, 0]).tolist()

    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        records = score_rows(wire["rows"], read)
    result = {"study": SCORE_STUDY, "wire_sha256": args.wire_sha256, "source_pins": wire["pins"],
              "protocol_sha256": READER_PROTOCOL, "model_receipt_sha256": MODEL_RECEIPT,
              "gpu": torch.cuda.get_device_name(), "job": os.environ.get("SLURM_JOB_ID"), "records": records}
    with args.output.open("x") as output:
        json.dump(result, output, sort_keys=True, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("wire", "protocol", "model-root", "output"):
        parser.add_argument("--" + argument, type=Path, required=True)
    parser.add_argument("--wire-sha256", required=True)
    run(parser.parse_args())
