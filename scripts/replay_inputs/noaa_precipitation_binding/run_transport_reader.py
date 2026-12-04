"""Score the frozen NOAA transport factorial with the untouched native Flash reader."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path

import reader_tokens as base
import transport_tokens as transport
from run_development_reader import MODEL_RECEIPT, VOCABULARY, VIEWS, is_digest


SCORE_STUDY = "kam-noaa-western-reader-transport-worker-results-v1"
WIRE_SHA256 = "f3d92d7c621004bb7405887f564c075683e5ba69339e25677db9cfbc7e0d1203"
PIN_FIELDS = {
    "evidence_sha256", "requests_sha256", "tokenizer_sha256", "tokenizer_config_sha256",
    "base_renderer_sha256", "transport_renderer_sha256",
}
MIRRORS = 2


def display_tokens():
    return {name: [list(pair) for pair in orders] for name, orders in transport.DISPLAY_TOKEN_IDS.items()}


def semantic_orders():
    return [list(pair) for pair in transport.SEMANTIC_ORDERS]


def validate_wire(wire):
    expected_fields = {"study", "pins", "protocol_sha256", "display_token_ids_by_order", "semantic_answer_order",
                       "native_width_histograms", "rows"}
    if (set(wire) != expected_fields or wire["study"] != transport.STUDY
            or wire["protocol_sha256"] != transport.PROSPECT_SHA256
            or wire["display_token_ids_by_order"] != display_tokens()
            or wire["semantic_answer_order"] != semantic_orders()
            or set(wire["pins"]) != PIN_FIELDS or not all(map(is_digest, wire["pins"].values()))
            or len(wire["rows"]) != VIEWS):
        raise ValueError("unexpected frozen NOAA transport wire or source roster")
    seen = set()
    by_arm = {arm: Counter() for arm in transport.ARMS}
    for row in wire["rows"]:
        if (set(row) != {"id", "presentations"} or not is_digest(row["id"]) or row["id"] in seen
                or set(row["presentations"]) != transport.ARMS.keys()):
            raise ValueError("the transport wire does not preserve exact opaque views and eight arms")
        seen.add(row["id"])
        for arm, pair in row["presentations"].items():
            if (type(pair) is not list or len(pair) != MIRRORS
                    or any(type(words) is not list or len(words) < len(base.USER_PREFIX) + len(base.ASSISTANT_SUFFIX)
                           or tuple(words[:len(base.USER_PREFIX)]) != base.USER_PREFIX
                           or tuple(words[-len(base.ASSISTANT_SUFFIX):]) != base.ASSISTANT_SUFFIX
                           or any(type(token) is not int or not 0 <= token < VOCABULARY for token in words) for words in pair)
                    or len(pair[0]) != len(pair[1]) or pair[0] == pair[1]):
                raise ValueError("a transport arm changed its native unpadded mirror or chat boundary")
            by_arm[arm][str(len(pair[0]))] += MIRRORS
    if {arm: dict(counts) for arm, counts in by_arm.items()} != wire["native_width_histograms"]:
        raise ValueError("the transport wire differs from its frozen native width histograms")
    return wire


def ordered_margins(logits, vocabulary):
    import torch

    if (tuple(logits.shape) != (MIRRORS, 2) or logits.dtype != torch.float32
            or not bool(torch.isfinite(logits).all())):
        raise ValueError("each mirror must provide two finite float32 output logits")
    if vocabulary == "literal":
        # The projection column order is No, Yes for both rows. The second
        # prompt displays the opposite order, so explicitly swap first.
        logits = torch.stack((logits[0], logits[1].flip(0)))
    elif vocabulary != "letter":
        raise ValueError("unexpected output vocabulary")
    result = logits[:, 1] - logits[:, 0]
    if not bool(torch.isfinite(result).all()):
        raise ValueError("ordered response margin is nonfinite")
    return result.tolist()


def score_rows(rows, read):
    records = []
    for row in rows:
        margins = {}
        for arm, (_, vocabulary, _) in transport.ARMS.items():
            pair = read(row["presentations"][arm], vocabulary)
            if (type(pair) is not list or len(pair) != MIRRORS
                    or any(type(value) not in (int, float) or not math.isfinite(value) for value in pair)):
                raise ValueError("an arm is missing two finite ordered native response margins")
            margins[arm] = pair
        records.append({"id": row["id"], "margins": margins})
    return records


def admit(args):
    os.umask(0o077)
    if args.wire_sha256 != WIRE_SHA256:
        raise ValueError("the supplied transport wire digest differs from the frozen native render")
    if (not transport.owns_directory(args.wire.parent) or not transport.owns_directory(args.output.parent)
            or args.output.exists() or args.output.is_symlink()):
        raise ValueError("reader needs a sealed owner-only wire and fresh owner-only outcome path")
    base.read_pin(args.protocol, transport.PROSPECT_SHA256)
    wire = validate_wire(base.private_input(args.wire, args.wire_sha256))
    pins = {
        "evidence_sha256": base.EVIDENCE_PIN, "requests_sha256": base.REQUESTS_PIN,
        "tokenizer_sha256": base.TOKENIZER_PIN, "tokenizer_config_sha256": base.CONFIG_PIN,
        "base_renderer_sha256": transport.BASE_RENDERER_SHA256,
        "transport_renderer_sha256": sha256(Path(transport.__file__).read_bytes()).hexdigest(),
    }
    if wire["pins"] != pins:
        raise ValueError("the token wire does not bind the frozen worker source or two renderer versions")
    model = args.model_root / "model"
    base.read_pin(args.model_root / "model-sha256.txt", MODEL_RECEIPT)
    base.read_pin(model / "tokenizer.json", base.TOKENIZER_PIN)
    base.read_pin(model / "tokenizer_config.json", base.CONFIG_PIN)
    return wire, model


def run(args):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import linear
    from transformers import AutoModelForCausalLM, AutoTokenizer

    wire, model_directory = admit(args)
    if not torch.cuda.is_available():
        raise ValueError("the native Flash scorer requires its registered HPG GPU")
    tokenizer = AutoTokenizer.from_pretrained(model_directory, local_files_only=True)
    expected = (*base.OPTION_IDS, *transport.LITERAL_IDS)
    strings = (*base.OPTIONS, *transport.SEMANTIC_ORDERS[0])
    if (tokenizer.bos_token_id != base.USER_PREFIX[0]
            or [tokenizer.encode(word, add_special_tokens=False) for word in strings] != [[i] for i in expected]):
        raise ValueError("native tokenizer drifted from the four frozen answer token IDs")
    model = AutoModelForCausalLM.from_pretrained(model_directory, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                local_files_only=True).cuda().eval()
    model.requires_grad_(False)
    if (model.config.model_type != "llama" or model.config.vocab_size != VOCABULARY
            or model.config.hidden_size != 4096 or model.config.num_hidden_layers != 32
            or model.lm_head.weight.dtype != torch.bfloat16 or model.lm_head.bias is not None):
        raise ValueError("expected the original untouched BF16 Llama 3 8B readout")
    lexical = torch.tensor(transport.LITERAL_IDS, device="cuda", dtype=torch.long)
    projection = {"letter": model.lm_head.weight[32:34], "literal": model.lm_head.weight.index_select(0, lexical)}

    def read(pair, vocabulary):
        words = torch.tensor(pair, device="cuda", dtype=torch.long)
        hidden = model.model(input_ids=words, use_cache=False).last_hidden_state[:, -1]
        return ordered_margins(linear(hidden, projection[vocabulary]).float(), vocabulary)

    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        records = score_rows(wire["rows"], read)
    result = {
        "study": SCORE_STUDY, "wire_sha256": args.wire_sha256, "source_pins": wire["pins"],
        "protocol_commit": transport.PROSPECT_COMMIT, "protocol_sha256": transport.PROSPECT_SHA256,
        "model_receipt_sha256": MODEL_RECEIPT, "primary_cell": transport.PRIMARY,
        "gpu": torch.cuda.get_device_name(), "job": os.environ.get("SLURM_JOB_ID"),
        "native_width_histograms": wire["native_width_histograms"],
        "display_token_ids_by_order": display_tokens(), "semantic_answer_order": semantic_orders(),
        "independent_role_opened": False, "records": records,
    }
    base.exclusive_write(args.output, base.canonical_json(result))


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("wire", "protocol", "model-root", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--wire-sha256", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
