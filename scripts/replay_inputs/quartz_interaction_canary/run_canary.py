"""Score the invented interaction canary with frozen full-Flash Llama and no labels."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import stat


WIRE_STUDY = "kam-quartz-style-reader-canary-wire-v1"
SCORE_STUDY = "kam-quartz-style-reader-canary-worker-results-v1"
PROTOCOL_SHA256 = "f20f8a9d7ac1a19a7f34597f1ac85437fe350147485a2b4f737805d3732c0048"
ARMS = ("full", "scenario_only", "rule_only", "full_nuisance")
PIN_FIELDS = {"protocol_sha256", "tokenizer_sha256", "tokenizer_config_sha256", "renderer_sha256", "family_inventory_sha256"}
VIEWS = 96
MIRRORS = 2

# These are the same untouched Llama and native chat boundaries as the NOAA reader.
MODEL_RECEIPT = "d05cf9e23791cef700188ca67c41c889cb94c69c038b00af1c8fe21de5b505ab"
TOKENIZER_PIN = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
CONFIG_PIN = "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94"
VOCABULARY = 128256
USER_PREFIX = (128000, 128006, 882, 128007, 271)
ASSISTANT_SUFFIX = (128009, 128006, 78191, 128007, 271)
BOS = USER_PREFIX[0]
OPTION_TOKENS = [32, 33]
MAX_CONTEXT = 8192


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def require_fields(value, expected):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError("token wire contains missing or unexpected fields")


def unique_json_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("token wire contains a duplicate JSON field")
    return result


def validate_wire(wire):
    require_fields(wire, ("study", "rows", "pins", "option_tokens"))
    require_fields(wire["pins"], PIN_FIELDS)
    if (wire["study"] != WIRE_STUDY or wire["option_tokens"] != OPTION_TOKENS
            or any(type(token) is not int for token in wire["option_tokens"])
            or not all(map(is_digest, wire["pins"].values()))
            or type(wire["rows"]) is not list or len(wire["rows"]) != VIEWS):
        raise ValueError("unexpected canary wire, option convention or roster size")

    ids = set()
    prefix, suffix = len(USER_PREFIX), len(ASSISTANT_SUFFIX)
    for row in wire["rows"]:
        require_fields(row, ("id", "presentations"))
        if not is_digest(row["id"]) or row["id"] in ids:
            raise ValueError("duplicated or malformed opaque canary view ID")
        ids.add(row["id"])
        require_fields(row["presentations"], ARMS)
        for pair in row["presentations"].values():
            if (type(pair) is not list or len(pair) != MIRRORS
                    or any(type(words) is not list or not prefix + suffix < len(words) <= MAX_CONTEXT
                           or tuple(words[:prefix]) != USER_PREFIX or tuple(words[-suffix:]) != ASSISTANT_SUFFIX
                           or any(type(token) is not int or not 0 <= token < VOCABULARY for token in words)
                           or any(token >= BOS for token in words[prefix:-suffix]) for words in pair)
                    or len(pair[0]) != len(pair[1]) or pair[0] == pair[1]):
                raise ValueError("canary arm lost its unpadded equal-width A/B mirrors or native chat boundary")
    return wire


def read_pinned(path, pin):
    if not is_digest(pin):
        raise ValueError("expected a frozen SHA-256 digest")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"frozen digest changed: {path.name}")
    return raw


def private_mode(path, expected_mode, is_kind):
    observed = path.stat(follow_symlinks=False)
    return is_kind(observed.st_mode) and stat.S_IMODE(observed.st_mode) == expected_mode and observed.st_uid == os.getuid()


def admit(args):
    if (not private_mode(args.wire, 0o600, stat.S_ISREG)
            or not private_mode(args.output.parent, 0o700, stat.S_ISDIR)
            or args.output.exists() or args.output.is_symlink()):
        raise ValueError("canary needs an owner-only token wire and new owner-only outcome path")
    if args.protocol_sha256 != PROTOCOL_SHA256:
        raise ValueError("the requested protocol digest is not the precommitted prospect")
    read_pinned(args.protocol, PROTOCOL_SHA256)
    wire_bytes = read_pinned(args.wire, args.wire_sha256)
    wire = validate_wire(json.loads(wire_bytes, object_pairs_hook=unique_json_fields))
    pins = wire["pins"]
    if (pins["protocol_sha256"] != args.protocol_sha256 or pins["tokenizer_sha256"] != TOKENIZER_PIN
            or pins["tokenizer_config_sha256"] != CONFIG_PIN):
        raise ValueError("token wire does not bind the frozen protocol and native tokenizer")
    directory = args.model_root / "model"
    read_pinned(args.model_root / "model-sha256.txt", MODEL_RECEIPT)
    read_pinned(directory / "tokenizer.json", TOKENIZER_PIN)
    read_pinned(directory / "tokenizer_config.json", CONFIG_PIN)
    return wire, directory


def ordered_margins(logits):
    import torch

    if (tuple(logits.shape) != (MIRRORS, len(OPTION_TOKENS)) or logits.dtype != torch.float32
            or not bool(torch.isfinite(logits).all())):
        raise ValueError("each mirror must provide two finite float32 output logits in A/B column order")
    margins = logits[:, 1] - logits[:, 0]
    if not bool(torch.isfinite(margins).all()):
        raise ValueError("raw B-minus-A margin is nonfinite")
    return margins.tolist()


def score_rows(rows, read):
    records = []
    for row in rows:
        margins = {}
        for arm in ARMS:
            pair = read(row["presentations"][arm])
            if (type(pair) is not list or len(pair) != MIRRORS
                    or any(type(value) not in (int, float) or not math.isfinite(value) for value in pair)):
                raise ValueError("expected two finite raw B-minus-A margins")
            margins[arm] = pair
        records.append({"id": row["id"], "margins": margins})
    return records


def write_scores(path, args, wire, records, *, gpu, job):
    result = {"study": SCORE_STUDY, "wire_sha256": args.wire_sha256, "source_pins": wire["pins"],
              "protocol_sha256": args.protocol_sha256, "model_receipt_sha256": MODEL_RECEIPT,
              "gpu": gpu, "job": job, "records": records}
    encoded = (json.dumps(result, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as output:
        output.write(encoded)


def run(args):
    wire, directory = admit(args)

    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import linear
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise ValueError("the frozen full-Flash reader requires a native GPU")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    if (tokenizer.bos_token_id != BOS
            or [tokenizer.encode(letter, add_special_tokens=False) for letter in ("A", "B")] != [[32], [33]]):
        raise ValueError("the frozen one-token A/B convention changed")
    model = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                local_files_only=True).cuda().eval()
    model.requires_grad_(False)
    if (model.config.model_type != "llama" or model.config.vocab_size != VOCABULARY
            or model.config.hidden_size != 4096 or model.config.num_hidden_layers != 32
            or model.lm_head.weight.dtype != torch.bfloat16 or model.lm_head.bias is not None):
        raise ValueError("expected the previously authenticated untouched BF16 Llama 3 8B readout")
    option_rows = model.lm_head.weight[32:34]

    def read(pair):
        words = torch.tensor(pair, device="cuda", dtype=torch.long)
        last_hidden = model.model(input_ids=words, use_cache=False).last_hidden_state[:, -1]
        return ordered_margins(linear(last_hidden, option_rows).float())

    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        records = score_rows(wire["rows"], read)
    write_scores(args.output, args, wire, records, gpu=torch.cuda.get_device_name(), job=os.environ.get("SLURM_JOB_ID"))


def main():
    parser = ArgumentParser(description=__doc__)
    for path in ("wire", "protocol", "model-root", "output"):
        parser.add_argument("--" + path, type=Path, required=True)
    for pin in ("wire-sha256", "protocol-sha256"):
        parser.add_argument("--" + pin, type=str, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
