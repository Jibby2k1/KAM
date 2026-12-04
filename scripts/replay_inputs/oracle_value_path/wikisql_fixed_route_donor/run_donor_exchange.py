"""Run blinded WikiSQL donor value exchanges with fixed recipient queries and keys."""

from argparse import ArgumentParser, Namespace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import donor_source
import fixed_route_attention as fixed
import stock_mass as stock


STUDY = "kam-wikisql-development-fixed-route-donor-worker-v1"
PROTOCOL_PIN = "a713c98fbcebe0c0fd32fe270c892f26d462c9109a0f41f8904af14f9079edfd"
HELD_BAND_PIN = "2a03ba8b62edc0c967edd1e4e545ba52253b4fab5303b87265acbd5e7ff50fef"
SEEDS, LAYERS = stock.SEEDS, stock.LAYERS
WORLDS, MIRRORS = stock.held.WORLDS, stock.held.MIRRORS
COUNTS = ("receiver_rows", "nonzero_rows", "zero_rows", "parallel_rows", "failed_rows", "rotatable_rows",
          "executed_rows", "dose_matched_rows", "result_norm_matched_rows", "both_norms_matched_rows")


def record_name(seed):
    return f"fixed-route-donor-{seed}.private.json"


def certification(audit, mode, width):
    if set(audit) != set(LAYERS):
        raise ValueError("the fixed-route exchange did not reach all eight nominated layers")
    for row in audit.values():
        if (row["outside_words_exact"] is not True or row["recipient_values_exact"] is not True
                or row["receiver_rows"] != width * MIRRORS
                or (mode == "self" and row["self_exact"] is not True)):
            raise ValueError("the fixed-route exchange failed its per-layer native reference check")
    if mode == "sham":
        return {key: sum(row[key] for row in audit.values()) for key in COUNTS}
    return None


def exchange(case, batch, recipient, donor, mode, hook, infer, margins):
    hook.start_exchange(case, recipient, donor, mode)
    terminal = infer(*batch).detach().to("cpu", copy=True)
    audit = certification(hook.finish_exchange(), mode, case["width"] - case["receiver"])
    return terminal, margins(terminal), audit


def replay(cases, archived, infer, hook, margins, exact, native_context, device):
    held, development = stock.held, stock.development
    clean_logits, clean_stock = held.clean_reference(cases, infer, margins, native_context, device)
    for baseline, historical in zip(clean_stock, archived, strict=True):
        if [development.signed_margin_words(pair) for pair in baseline["worlds"]] != historical:
            raise ValueError("fresh unhooked stock changed archived margin words")
    records = []
    with native_context(), hook.installed():
        for ordinal, (case, stock_logits, baseline) in enumerate(zip(cases, clean_logits, clean_stock, strict=True)):
            stock_pairs = baseline["worlds"]
            record = {"id": case["id"], "width": case["width"], "receivers": case["width"] - case["receiver"],
                      "eligible": case["eligible"], "stock": stock_pairs, "exchange": None}
            records.append(record)
            if not case["eligible"]:
                continue
            batches = [held.mirror_batch(case, world, device) for world in range(WORLDS)]
            captures = []
            for batch, native in zip(batches, stock_logits, strict=True):
                hook.start_capture(case)
                terminal = infer(*batch).detach().to("cpu", copy=True)
                captures.append(hook.finish_capture())
                if not exact(terminal, native):
                    raise ValueError("capturing route operands changed a native A/B logit")
            for batch, capture, native in zip(batches, captures, stock_logits, strict=True):
                self_terminal, _, _ = exchange(case, batch, capture, capture, "self", hook, infer, margins)
                if not exact(self_terminal, native):
                    raise ValueError("same-value replay changed a native A/B logit")
            record["exchange"] = [
                [score_cell(case, batch, recipient, donor, hook, infer, margins, stock_pairs[r], r == d)
                 for d, donor in enumerate(captures)]
                for r, (batch, recipient) in enumerate(zip(batches, captures, strict=True))
            ]
            del captures, batches
            print(f"Replayed fixed-route development case {ordinal + 1}/{len(cases)}", flush=True)
    return records


def score_cell(case, batch, recipient, donor, hook, infer, margins, self_margin, diagonal):
    if diagonal:
        return {"true": self_margin, "sham": self_margin, "post_projection": None}
    _, true, _ = exchange(case, batch, recipient, donor, "true", hook, infer, margins)
    _, sham, audit = exchange(case, batch, recipient, donor, "sham", hook, infer, margins)
    return {"true": true, "sham": sham, "post_projection": audit}


def admit(args):
    held = stock.held
    held.pinned_bytes(args.protocol, PROTOCOL_PIN)
    confirmed = json.loads(held.pinned_bytes(args.held_band_receipt, HELD_BAND_PIN))
    if (confirmed["decision"] != "held_band_pass" or confirmed["nominee"] != "9-16"
            or confirmed["development_nomination_sha256"] != stock.DEVELOPMENT_SHA256
            or confirmed["all_nine_blinded_pages_authenticated_before_owner_orientation"] is not True):
        raise ValueError("the fixed-route replay requires the independent 9–16 band confirmation")
    source_args = Namespace(**(vars(args) | {"protocol": args.geometry_protocol}))
    cases, archived, pins = stock.admit(source_args)
    _, eligibility = donor_source.load_worker(args.overlay_stage, args.overlay_manifest_sha256,
                                               args.geometry_manifest_sha256, cases)
    cases = [case | {"eligible": item["eligible"]} for case, item in zip(cases, eligibility, strict=True)]
    return cases, archived, pins | {"overlay_manifest_sha256": args.overlay_manifest_sha256,
                                    "held_band_receipt_sha256": HELD_BAND_PIN}


def run(args):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from eval_kam_pretrained import next_logits
    from kam_direct_route_supervision import RUNS, load_updated
    from kam_query_window_flash import WindowAttention
    from native_intervene import exact_logits, raw_margins
    from residual_patch import write_json

    os.umask(0o077)
    cases, archived, pins = admit(args)
    index = SEEDS.index(args.seed)
    if os.environ.get("SLURM_ARRAY_TASK_ID") not in (None, str(index)):
        raise ValueError("fixed-route array assignment and endpoint seed differ")
    if not torch.cuda.is_available() or "RTX PRO 6000" not in torch.cuda.get_device_name():
        raise ValueError("fixed-route donor exchange requires the registered HPG RTX PRO 6000")
    filename = f"fixed-route-donor-canary-{args.seed}.safe.json" if args.canary else record_name(args.seed)
    output = args.stage / filename
    if output.exists() or output.is_symlink():
        raise FileExistsError("fixed-route donor output already exists")
    if args.canary:
        ranked = sorted((i for i, row in enumerate(cases) if row["eligible"]), key=lambda i: cases[i]["width"])
        if len(ranked) < 2 or cases[ranked[0]]["width"] == cases[ranked[-1]]["width"]:
            raise ValueError("the native canary requires two eligible source widths")
        endpoints = ranked[0], ranked[-1]
        cases, archived = [cases[i] for i in endpoints], [archived[i] for i in endpoints]
    with torch.inference_mode():
        _, identity, adapter, model, stack, projection, hook = load_updated(
            args.root, args.source, args.work, RUNS.index((args.seed, "endpoint")),
            fixed.attention_type(WindowAttention), position_train=True)
        if (adapter != pins["adapter_sha256"] or identity["source_checkpoint_sha256"] != pins["source_checkpoint_sha256"]
                or not exact_logits(projection, model.lm_head.weight[32:34])):
            raise ValueError("fixed-route replay changed the pinned reader or A/B projection")

        def infer(tokens, mask):
            return next_logits(model, stack, tokens, mask, projection=projection)[0]

        def native():
            return sdpa_kernel(SDPBackend.FLASH_ATTENTION)

        records = replay(cases, archived, infer, hook, raw_margins, exact_logits, native, "cuda")
    result = {
        "study": STUDY, "phase": "canary" if args.canary else "blind_exchange", "seed": args.seed,
        "array_index": index, "job_id": os.environ.get("SLURM_JOB_ID"), "paired_components": len(records),
        "eligible_components": sum(row["eligible"] for row in records),
        "layers": LAYERS, "worlds_per_case": WORLDS, "mirrors_per_world": MIRRORS, "protocol_sha256": PROTOCOL_PIN,
        "stock_logits_exact": True, "archive_stock_margins_exact": True, "self_logits_exact": True,
        "donor_values_equal_by_mirror": True, "outside_receiver_words_exact": True,
        "recipient_sender_values_exact": True, **pins,
    }
    if args.canary:
        result["canary_widths"] = [row["width"] for row in records]
    else:
        result["records"] = records
    with TemporaryDirectory(prefix=".pending-fixed-route-donor-", dir=args.stage) as temporary:
        buffered = Path(temporary) / filename
        write_json(buffered, result)
        os.link(buffered, output)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "source", "work", "stage", "geometry-stage", "wire", "protocol", "geometry-protocol",
                 "development-receipt", "held-band-receipt", "edge-development-receipt", "archived-band-tape",
                 "overlay-stage"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("geometry-manifest-sha256", "overlay-manifest-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--canary", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
