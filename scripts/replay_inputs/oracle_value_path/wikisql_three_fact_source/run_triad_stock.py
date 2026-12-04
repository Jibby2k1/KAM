"""Score the frozen three-fact worker inputs with untouched native full Flash."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import qualify_triad as source
from held_flash import DEVELOPMENT_SHA256 as EDGE_DEVELOPMENT_PIN
from held_flash import SEEDS, development_adapter, pinned_bytes


STUDY = "kam-wikisql-three-fact-stock-worker-v1"
STOCK_PROTOCOL_PIN = "d89d922efb921535633a0ef27572301e96c8a45ae9628111ae7e32e1d9bcee91"
HANDOFF_PIN = "ad5580c6439a00cdd72f7e376060f613b3ad8dc756fec1f1ab6eb1cd8a7e04c0"
SOURCE_QUALIFICATION_PIN = "85f98c3439327c9b97dfcc8ec55f4d66c25475814bcd4d62cc145e855de4d0fd"
RESERVATION_PIN = "ea76826ef78b953a8727cdd8139645dfb79ab5d42391fc615666fae9b8f73477"
DEVELOPMENT_PIN = "41fd39c9610127383844bf697282f488dddb9868c52affc50ae792da9623eb4a"
TOKENIZER_PIN = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
QUALIFIER_PIN = "faa427faa4514cbcb00e247414ff2c7b8ae4393c46b9cf6e3b474829f135eff8"
WORLDS, ORDERS = 4, 6
CHOICES = (32, 33, 34)
require = source.require


def record_name(seed, *, canary):
    return f"triad-stock-canary-{seed}.safe.json" if canary else f"triad-stock-{seed}.private.json"


def same_words(left, right):
    return (left.shape == right.shape and left.dtype == right.dtype and left.device == right.device
            and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))


def abc_projection(model, inherited_ab):
    weight = model.lm_head.weight
    require(weight.ndim == 2 and weight.shape[0] > CHOICES[-1] and getattr(model.lm_head, "bias", None) is None
            and same_words(inherited_ab, weight[CHOICES[0]:CHOICES[1] + 1]),
            "the native language-model projection or registered A/B rows changed")
    native = weight[CHOICES[0]:CHOICES[-1] + 1]
    projection = native.detach().clone(memory_format=torch.contiguous_format)
    require(projection.shape[0] == len(CHOICES) and same_words(projection, native),
            "the A/B/C projection does not contain the exact native output rows")
    return projection


def world_batch(case, world, device):
    tokens = torch.tensor(case["worlds"][world], dtype=torch.long, device=device)
    require(tokens.shape == (ORDERS, case["width"]), "the native batch must include all six unpadded option orders")
    return tokens, torch.ones_like(tokens, dtype=torch.bool)


def score_words(tensor):
    value = tensor.detach().to("cpu", copy=True)
    require(value.shape == (ORDERS, len(CHOICES)) and value.dtype == torch.float32
            and bool(torch.isfinite(value).all()), "native stock did not return six finite A/B/C score vectors")
    return value


def canary_cases(cases):
    smallest = min(cases, key=lambda row: row["width"])
    largest = max(cases, key=lambda row: row["width"])
    require(smallest["width"] < largest["width"], "the canary requires two different registered widths")
    return [smallest, largest]


def score(cases, infer, native_context, device, *, repeat=False):
    records = []
    with native_context():
        for case in cases:
            require(len(case["worlds"]) == WORLDS, "the blind stock case has the wrong number of worlds")
            worlds = []
            for world in range(WORLDS):
                batch = world_batch(case, world, device)
                values = score_words(infer(*batch))
                if repeat:
                    repeated = score_words(infer(*batch))
                    require(same_words(values, repeated), "same-shape stock replay changed a native A/B/C score word")
                items = values.tolist()
                require(same_words(values, torch.tensor(items, dtype=torch.float32)),
                        "the raw score tape changed a finite native float32 word")
                worlds.append(items)
            records.append({"id": case["id"], "width": case["width"], "scores": worlds})
    return records


def admit(args):
    pinned_bytes(args.stock_protocol, STOCK_PROTOCOL_PIN)
    pinned_bytes(Path(source.__file__), QUALIFIER_PIN)
    source.reserve.owner_path(args.stage, directory=True)
    require(args.handoff_sha256 == HANDOFF_PIN, "the frozen triad handoff pin changed")
    owner = args.handoff / "owner"
    require(not owner.exists() and not owner.is_symlink(), "only the blinded worker handoff may be present")
    handoff = source.admit_handoff(args.handoff, HANDOFF_PIN, reservation_manifest_sha256=RESERVATION_PIN)
    require(handoff["source_qualification_sha256"] == SOURCE_QUALIFICATION_PIN,
            "the published three-fact source qualification pin changed")
    receipt = source.reserve.read_pinned(args.handoff / source.QUALIFICATION, SOURCE_QUALIFICATION_PIN)
    require(receipt["tokenizer_sha256"] == TOKENIZER_PIN, "the triad source tokenizer differs from the matched reader")
    cases = source.load_worker(args.handoff, HANDOFF_PIN, reservation_manifest_sha256=RESERVATION_PIN)
    dev = json.loads(pinned_bytes(args.development_receipt, DEVELOPMENT_PIN))
    require(dev["study"] == "kam-wikisql-development-flash-layer-band-owner-grade-v1"
            and dev["decision"] == "one_band_nominated" and dev["nominee"] == "9-16"
            and tuple(dev["fixed_seeds"]) == SEEDS and dev["development_receipt_sha256"] == EDGE_DEVELOPMENT_PIN
            and dev["tokenizer_sha256"] == TOKENIZER_PIN,
            "the previous full Flash fits or tokenizer provenance changed")
    parent = dev["worker_source_checkpoint_sha256_by_seed"][str(args.seed)]
    require(source.is_digest(parent), "the matched endpoint must have a pinned source checkpoint")
    adapter = development_adapter(args.edge_development_receipt, args.seed)
    tokenizer_path = args.root / "model" / "tokenizer.json"
    pinned_bytes(tokenizer_path, TOKENIZER_PIN)
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    require(tokenizer.token_to_id("<|begin_of_text|>") == 128000
            and tuple(tokenizer.token_to_id(letter) for letter in "ABC") == CHOICES,
            "the original native A/B/C token IDs changed")
    return cases, {
        "handoff_sha256": HANDOFF_PIN, "source_qualification_sha256": SOURCE_QUALIFICATION_PIN,
        "reservation_manifest_sha256": RESERVATION_PIN, "source_protocol_sha256": handoff["source_protocol_sha256"],
        "wire_sha256": handoff["files_sha256"][source.WORKER_WIRE],
        "geometry_sha256": handoff["files_sha256"][source.WORKER_GEOMETRY],
        "owner_orientation_sha256": handoff["files_sha256"][source.OWNER_ORIENTATION],
        "development_receipt_sha256": DEVELOPMENT_PIN, "edge_development_receipt_sha256": EDGE_DEVELOPMENT_PIN,
        "adapter_sha256": adapter, "source_checkpoint_sha256": parent, "tokenizer_sha256": TOKENIZER_PIN,
    }


def make_receipt(records, *, canary, seed, job, pins):
    result = {
        "study": STUDY, "phase": "canary" if canary else "stock_only", "seed": seed, "array_index": SEEDS.index(seed),
        "job_id": job, "paired_components": len(records), "worlds_per_case": WORLDS, "orders_per_world": ORDERS,
        "choices_per_order": len(CHOICES), "choice_token_ids": CHOICES, "stock_protocol_sha256": STOCK_PROTOCOL_PIN,
        "native_projection_exact": True, "full_flash_unchanged": True, "finite_score_words": True,
        "owner_orientation_opened": False, **pins,
    }
    if canary:
        require(len(records) == 2 and records[0]["width"] < records[1]["width"],
                "the safe repeatability receipt needs exactly two frozen distinct widths")
        return result | {"canary_widths": [item["width"] for item in records],
                         "repeated_stock_words_exact": True,
                         "repeated_score_word_count": len(records) * WORLDS * ORDERS * len(CHOICES)}
    require(len(records) == source.CASES, "the stock tape must retain all 48 frozen families")
    return result | {"records": records}


def run(args):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers.models.llama.modeling_llama import ALL_ATTENTION_FUNCTIONS
    from eval_kam_pretrained import next_logits
    from kam_direct_route_supervision import RUNS, load_updated
    from kam_live_token_factorial import GPU
    from kam_query_window_flash import WindowAttention

    os.umask(0o077)
    cases, pins = admit(args)
    require(os.environ.get("SLURM_ARRAY_TASK_ID") in (None, str(SEEDS.index(args.seed))),
            "stock Slurm array assignment and fixed fitted seed differ")
    require(torch.cuda.is_available() and torch.cuda.get_device_name() == GPU,
            "triad stock requires the original HPG RTX PRO 6000")
    filename = record_name(args.seed, canary=args.canary)
    output = args.stage / filename
    if output.exists() or output.is_symlink():
        raise FileExistsError("the triad stock receipt already exists")
    if args.canary:
        cases = canary_cases(cases)

    with torch.inference_mode():
        _, identity, adapter, model, stack, inherited_ab, attention = load_updated(
            args.root, args.source, args.work, RUNS.index((args.seed, "endpoint")),
            WindowAttention, position_train=True)
        require(adapter == pins["adapter_sha256"] and identity["source_checkpoint_sha256"] == pins["source_checkpoint_sha256"]
                and model.config._attn_implementation == "sdpa" and ALL_ATTENTION_FUNCTIONS["sdpa"] is attention.original,
                "the reader or untouched native attention registry differs from the earlier fixed fits")
        projection = abc_projection(model, inherited_ab)

        def infer(tokens, mask):
            return next_logits(model, stack, tokens, mask, projection=projection)[0]

        def native():
            return sdpa_kernel(SDPBackend.FLASH_ATTENTION)

        records = score(cases, infer, native, "cuda", repeat=args.canary)
        require(ALL_ATTENTION_FUNCTIONS["sdpa"] is attention.original
                and same_words(projection, model.lm_head.weight[CHOICES[0]:CHOICES[-1] + 1]),
                "the stock read altered the native attention registry or output projection")

    data = make_receipt(records, canary=args.canary, seed=args.seed, job=os.environ.get("SLURM_JOB_ID"), pins=pins)
    with TemporaryDirectory(prefix=".pending-triad-stock-", dir=args.stage) as temporary:
        pending = Path(temporary) / filename
        source.reserve.write_private(pending, data)
        os.link(pending, output)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "source", "work", "stage", "handoff", "stock-protocol", "development-receipt",
                 "edge-development-receipt"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--handoff-sha256", required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--canary", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
