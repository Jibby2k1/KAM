"""Measure sender attention mass while preserving every native Flash stock output."""

from argparse import ArgumentParser
from importlib import import_module
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import band_flash as development
import held_flash as held


STUDY = "kam-wikisql-development-band-stock-attention-mass-v1"
PROTOCOL_SHA256 = "08af147971d23ec67ed126e1a3e7acd3093af6c5ccb976d9ae5709292738030d"
DEVELOPMENT_SHA256 = "41fd39c9610127383844bf697282f488dddb9868c52affc50ae792da9623eb4a"
PARENT_CODE = development.PARENT_CODE | {
    "held_flash": "975f254cc35bafd7dbe2e3db614f4e93bfb58de5ea5fa4143bb21de0b6e786fd",
    "band_flash": "a0a4b0bffe4e62f47946822c7cbc49955f6eb7de924348cc76e3372215a78f00",
}
NOMINEE = (9, 16)
LAYERS = tuple(range(NOMINEE[0] - 1, NOMINEE[1]))
HEAD_LAYOUT = (32, 8, 128)
SEEDS = held.SEEDS
MAX_BACKGROUNDS = 8
MATCH_STATES = ("matched", "empty_nonanchor", "insufficient_pool", "no_caliper_assignment")


def sender_groups(case):
    anchor, evidence = tuple(case["anchor"]), tuple(case["evidence"])
    backgrounds = tuple(tuple(candidate["positions"]) for candidate in case["backgrounds"])
    groups = (anchor, evidence, *backgrounds)
    if (not anchor or not 0 < case["receiver"] < case["width"] or len(backgrounds) > MAX_BACKGROUNDS
            or len(set(backgrounds)) != len(backgrounds) or set(anchor).intersection(evidence)
            or any(not background or len(background) != len(evidence) or set(background).intersection(anchor + evidence)
                   for background in backgrounds)
            or any(tuple(sorted(set(group))) != group or any(type(pos) is not int or not 0 < pos < case["receiver"]
                                                          for pos in group) for group in groups)):
        raise ValueError("mass probes require exact, unique noncausal-excluded source groups")
    state = case["match_status"]
    if state not in MATCH_STATES or bool(backgrounds) != (state == "matched") or bool(evidence) == (state == "empty_nonanchor"):
        raise ValueError("mass group availability disagrees with frozen matching status")
    return (anchor, evidence, backgrounds), tuple(group for group in groups if group)


def indicator_columns(width, groups, *, device, dtype):
    columns = torch.zeros(width, len(groups), device=device, dtype=dtype)
    for channel, group in enumerate(groups):
        columns[list(group), channel] = 1
    return columns


def indicator_values(values, columns):
    """Write several value indicators while preserving the native V layout."""
    if (values.ndim != 4 or columns.ndim != 2 or columns.shape[0] != values.shape[2]
            or not 0 < columns.shape[1] <= values.shape[3] or columns.dtype != values.dtype or columns.device != values.device):
        raise ValueError("indicator channels do not fit the stock grouped-query V layout")
    probe = torch.zeros_like(values, memory_format=torch.preserve_format)
    if probe.stride() != values.stride():
        raise ValueError("indicator values changed the native V strides")
    probe[..., :columns.shape[1]].copy_(columns)
    return probe


def attention_type(parent, *, head_layout=HEAD_LAYOUT):
    class StockMassAttention(parent):
        def __init__(self, model):
            super().__init__(model)
            self.case = None

        def set_run(self, case):
            self.case = case
            self.groups = sender_groups(case)[1]
            self.columns = None
            self.audit = {}
            self.mode = "flash"

        def forward(self, module, q, k, v, mask, dropout=0., scaling=None, **kwargs):
            def stock_read(values):
                return self.original(module, q, k, values, mask, dropout=dropout, scaling=scaling, **kwargs)

            stock, aux = stock_read(v)
            layer = module.layer_idx
            if layer not in LAYERS:
                return stock, aux
            if self.case is None or layer in self.audit:
                raise ValueError("unexpected repetition or missing case in stock mass attestation")
            width = self.case["width"]
            heads, kv_heads, dimension = head_layout
            if (mask is not None or dropout or not module.is_causal or q.shape != (held.MIRRORS, heads, width, dimension)
                    or k.shape != (held.MIRRORS, kv_heads, width, dimension) or v.shape != k.shape
                    or q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype
                    or aux is not None or stock.shape != (held.MIRRORS, width, heads, dimension) or stock.dtype != v.dtype):
                raise ValueError("stock mass requires the frozen unpadded BF16 native Flash layout")
            if self.columns is None:
                self.columns = indicator_columns(width, self.groups, device=v.device, dtype=v.dtype)
            indicator, indicator_aux = stock_read(indicator_values(v, self.columns))
            if indicator_aux is not None or indicator.shape != stock.shape or indicator.dtype != stock.dtype:
                raise ValueError("probe Flash output did not preserve the native readout convention")
            observed = indicator[:, self.case["receiver"]:, :, :len(self.groups)].double()
            self.audit[layer] = (observed.sum(dim=(0, 1)).T, torch.stack((observed.amin(), observed.amax())))
            return stock, aux

        def world_sums(self):
            if set(self.audit) != set(LAYERS):
                raise ValueError("stock mass did not witness exactly the eight registered layers")
            sums, bounds = zip(*(self.audit[layer] for layer in LAYERS), strict=True)
            limits = torch.stack(bounds).cpu()
            if not bool(torch.isfinite(limits).all()) or bool((limits[:, 0] < 0).any()) or bool((limits[:, 1] > 1).any()):
                raise ValueError("a represented indicator mass is nonfinite or outside probability bounds")
            return torch.stack(sums, dim=1).cpu()

    return StockMassAttention


def admit_archived_stock(tape, cases, seed, adapter, source_checkpoint, nominee):
    if (tape["study"] != development.STUDY or tape["phase"] != "full" or tape["seed"] != seed
            or tape["paired_components"] != len(cases) or tape["adapter_sha256"] != adapter
            or tape["source_checkpoint_sha256"] != source_checkpoint or tape["stock_logits_exact"] is not True
            or tape["stock_margins_exact"] is not True or tape["archived_global_margins_exact"] is not True
            or any(tape[name] != nominee[name] for name in ("layout_manifest_sha256", "layout_wire_sha256", "boundary_sha256"))):
        raise ValueError("archived stock tape changed development fit or exact source geometry")
    references = []
    for case, row in zip(cases, tape["records"], strict=True):
        anchor, evidence, _ = sender_groups(case)[0]
        if (case["id"] != row["id"] or case["width"] != row["width"] or len(anchor) + len(evidence) != row["senders"]
                or case["width"] - case["receiver"] != row["receivers"] or len(row["worlds"]) != held.WORLDS):
            raise ValueError("stock tape lost the prior anonymous world roster or registered geometry")
        references.append([development.signed_margin_words(world["margins"][development.STOCK]) for world in row["worlds"]])
    return references


def family_profile(case, total):
    (_, evidence, backgrounds), groups = sender_groups(case)
    receivers = case["width"] - case["receiver"]
    if total.ndim != 3 or total.shape[:2] != (len(groups), len(LAYERS)):
        raise ValueError("family stock mass lost the layer and source group dimensions")
    profiles = (total / (held.WORLDS * held.MIRRORS * receivers)).tolist()
    tail = 2 if evidence else 1
    if len(profiles[tail:]) != len(backgrounds):
        raise ValueError("stock mass may not impute a missing candidate profile")
    return {"id": case["id"], "width": case["width"], "receivers": receivers, "match_status": case["match_status"],
            "group_profiles": {"anchor": profiles[0], "evidence": profiles[1] if evidence else None,
                               "backgrounds": profiles[tail:]}}


def score(cases, archived, infer, hook, margins, exact, native_context, device):
    clean_logits, clean_stock = held.clean_reference(cases, infer, margins, native_context, device)
    for stock, previous in zip(clean_stock, archived, strict=True):
        if [development.signed_margin_words(pair) for pair in stock["worlds"]] != previous:
            raise ValueError("fresh ordinary stock margin words differ from historical development Flash")
    output = []
    with native_context(), hook.installed():
        for index, (case, worlds, stock) in enumerate(zip(cases, clean_logits, clean_stock, strict=True)):
            parts = []
            for world_index, (known, known_margin) in enumerate(zip(worlds, stock["worlds"], strict=True)):
                tokens, mask = held.mirror_batch(case, world_index, device)
                hook.set_run(case)
                measured = infer(tokens, mask).detach().to("cpu", copy=True)
                if not exact(measured, known) or development.signed_margin_words(margins(measured)) != development.signed_margin_words(known_margin):
                    raise ValueError("the stock indicator hook changed independent A/B logit or margin words")
                parts.append(hook.world_sums())
            output.append(family_profile(case, torch.stack(parts).sum(dim=0)))
            print(f"Measured stock sender mass for case {index + 1}/{len(cases)}", flush=True)
    return output


def admit(args):
    from native_intervene import read_json
    from residual_patch import owner_directory
    from source_geometry import load_worker

    owner_directory(args.stage)
    held.pinned_bytes(args.protocol, PROTOCOL_SHA256)
    for name, pin in PARENT_CODE.items():
        held.pinned_bytes(Path(import_module(name).__file__), pin)
    nominee = json.loads(held.pinned_bytes(args.development_receipt, DEVELOPMENT_SHA256))
    if (nominee["study"] != "kam-wikisql-development-flash-layer-band-owner-grade-v1"
            or nominee["nominee"] != "9-16" or nominee["bands"]["9-16"]["gate"]["passes"] is not True
            or tuple(nominee["fixed_seeds"]) != SEEDS or nominee["sources_paired"] != held.HELD_CASES):
        raise ValueError("the stock experiment requires the fixed development nine-to-sixteen nominee")
    geometry, cases = load_worker(args.geometry_stage, args.geometry_manifest_sha256, args.wire)
    if (len(cases) != held.HELD_CASES or geometry["protocol_sha256"] != PROTOCOL_SHA256
            or geometry["development_receipt_sha256"] != DEVELOPMENT_SHA256
            or geometry["strict_layout_sha256"] != nominee["layout_manifest_sha256"]
            or geometry["wire_sha256"] != nominee["layout_wire_sha256"]
            or geometry["boundary_receipt_sha256"] != nominee["boundary_sha256"]):
        raise ValueError("mass source diverged from frozen development layout, wire or boundary")
    held.pinned_bytes(args.root / "model" / "tokenizer.json", nominee["tokenizer_sha256"])
    expected_adapter = held.development_adapter(args.edge_development_receipt, args.seed)
    source_checkpoint = nominee["worker_source_checkpoint_sha256_by_seed"][str(args.seed)]
    owner_directory(args.archived_band_tape.parent)
    stock, archived_pin = read_json(args.archived_band_tape, private=True)
    if archived_pin != nominee["worker_tape_sha256_by_seed"][str(args.seed)]:
        raise ValueError("the archived band stock tape differs from its public development commitment")
    archived = admit_archived_stock(stock, cases, args.seed, expected_adapter, source_checkpoint, nominee)
    return cases, archived, {"geometry_manifest_sha256": args.geometry_manifest_sha256, "wire_sha256": geometry["wire_sha256"],
                            "development_receipt_sha256": DEVELOPMENT_SHA256, "archived_worker_tape_sha256": archived_pin,
                            "adapter_sha256": expected_adapter, "source_checkpoint_sha256": source_checkpoint}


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
        raise ValueError("stock mass array assignment and endpoint seed differ")
    if not torch.cuda.is_available() or "RTX PRO 6000" not in torch.cuda.get_device_name():
        raise ValueError("stock mass requires its registered HPG RTX PRO 6000")
    filename = f"stock-mass-canary-{args.seed}.safe.json" if args.canary else f"stock-mass-{args.seed}.private.json"
    output = args.stage / filename
    if output.exists() or output.is_symlink():
        raise ValueError("stock mass output already exists")
    if args.canary:
        ranked = sorted(range(len(cases)), key=lambda i: cases[i]["width"])
        endpoints = (ranked[0], ranked[-1])
        cases = [cases[i] for i in endpoints]
        archived = [archived[i] for i in endpoints]
        if cases[0]["width"] == cases[1]["width"]:
            raise ValueError("stock mass canary requires two source widths")

    with torch.inference_mode():
        _, identity, adapter, model, stack, projection, hook = load_updated(
            args.root, args.source, args.work, RUNS.index((args.seed, "endpoint")),
            attention_type(WindowAttention), position_train=True)
        if (adapter != pins["adapter_sha256"] or identity["source_checkpoint_sha256"] != pins["source_checkpoint_sha256"]
                or not exact_logits(projection, model.lm_head.weight[32:34])):
            raise ValueError("stock mass reader lost the exact endpoint, parent or native A/B projection")

        def infer(tokens, mask):
            return next_logits(model, stack, tokens, mask, projection=projection)[0]

        def native_context():
            return sdpa_kernel(SDPBackend.FLASH_ATTENTION)

        records = score(cases, archived, infer, hook, raw_margins, exact_logits, native_context, "cuda")
    result = {"study": STUDY, "phase": "stock_only", "seed": args.seed, "array_index": index,
              "job_id": os.environ.get("SLURM_JOB_ID"), "paired_components": len(records), "nominee": NOMINEE,
              "layers": LAYERS, "query_heads": HEAD_LAYOUT[0], "worlds_per_case": held.WORLDS, "mirrors_per_world": held.MIRRORS,
              "protocol_sha256": PROTOCOL_SHA256, **pins, "stock_logits_exact": True, "stock_margins_exact": True,
              "archived_stock_margins_exact": True}
    if args.canary:
        result |= {"phase": "canary", "stock_profiles_exported": False}
    else:
        result["records"] = records
    with TemporaryDirectory(prefix=".pending-stock-mass-", dir=args.stage) as temporary:
        buffered = Path(temporary) / filename
        write_json(buffered, result)
        os.link(buffered, output)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "source", "work", "stage", "geometry-stage", "wire", "protocol", "development-receipt",
                 "edge-development-receipt", "archived-band-tape"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--geometry-manifest-sha256", required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--canary", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
