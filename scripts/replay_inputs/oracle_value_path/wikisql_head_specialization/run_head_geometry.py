"""Measure anonymous stock evidence-write geometry without delivering edited reads."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from edge_read import zero_senders
from head_cut import LLAMA_HEAD_LAYOUT
import stock_mass


STUDY = "kam-wikisql-development-block9-12-head-geometry-v1"
PROTOCOL_SHA256 = "cb2c861a0354dec7786ea3c28d1fc0598fc9799a411ca266b0ddae1f289ffe6b"
HELD_HALF_SHA256 = "7b76fd818966462de1b890b96b434a51f2b10a8aae86771305eea65a2e2312c3"
HEAD_LAYOUT = LLAMA_HEAD_LAYOUT
HALF = (9, 12)
LAYERS = tuple(range(HALF[0] - 1, HALF[1]))
SEEDS = stock_mass.SEEDS
FIELDS = ("projected_energy", "source_mass", "pre_norm", "post_norm")
ROW_CHUNK = 64


def output_columns(weight, heads, dimension):
    if (weight.ndim != 2 or weight.shape[0] < 1 or weight.shape[1] != heads * dimension
            or not weight.is_floating_point()):
        raise ValueError("out-projection columns disagree with the flat query-head layout")
    return weight.detach().unflatten(1, (heads, dimension)).permute(1, 2, 0).to(
        dtype=torch.float64, memory_format=torch.contiguous_format,
    )


def pair_squares(energy):
    squares = energy.unsqueeze(-1) + energy.unsqueeze(-2)
    squares.diagonal(dim1=-2, dim2=-1).copy_(energy)
    return squares


def row_geometry(stock, sender_zero, indicator, columns, receiver, *, row_chunk=ROW_CHUNK):
    """Return an equally weighted mirror/receiver mean of exact FP64 row formulas."""
    if (stock.ndim != 4 or stock.dtype != torch.bfloat16
            or any(words.shape != stock.shape or words.stride() != stock.stride()
                   or words.device != stock.device or words.dtype != stock.dtype
                   for words in (sender_zero, indicator))
            or type(receiver) is not int or not 0 < receiver < stock.size(1)
            or type(row_chunk) is not int or row_chunk < 1
            or columns.ndim != 3 or columns.shape[:2] != stock.shape[2:]
            or columns.size(-1) < 1 or columns.device != stock.device or columns.dtype != torch.float64):
        raise ValueError("stock, zero, indicator or projection lost its native row/head layout")
    heads, dimension = stock.shape[2:]
    stock_rows = stock[:, receiver:].reshape(-1, heads, dimension)
    zero_rows = sender_zero[:, receiver:].reshape_as(stock_rows)
    mass = indicator[:, receiver:, :, 0].double()
    projected_energy = columns.new_zeros(heads)
    pre_norm, post_norm = (columns.new_zeros(heads, heads) for _ in range(2))
    invalid = (~torch.isfinite(mass) | (mass < 0.) | (mass > 1.)).any()
    # A single row's H projected contributions require O(H * hidden) storage.
    # Chunk the receiver axis, keeping one full shared projection bank per layer.
    tolerance = 16 * columns.size(-1) * torch.finfo(torch.float64).eps
    for start in range(0, stock_rows.size(0), row_chunk):
        stop = start + row_chunk
        delta = stock_rows[start:stop].double() - zero_rows[start:stop].double()  # [receiver, head, dim]
        raw = delta.square().sum(-1)
        pre_norm.add_(pair_squares(raw).sqrt_().sum(0))
        projections = torch.bmm(delta.transpose(0, 1).contiguous(), columns).transpose(0, 1)  # [receiver, head, out]
        gram = torch.bmm(projections, projections.transpose(1, 2))
        energy = gram.diagonal(dim1=-2, dim2=-1)
        # In the projected space the same pair can reinforce or cancel.
        # Symmetrize the represented dot products before evaluating pair norms.
        raw_pair_energy = energy.unsqueeze(-1) + energy.unsqueeze(-2)
        after_sq = (gram + gram.transpose(1, 2)).add_(raw_pair_energy)
        invalid = invalid | (after_sq < -tolerance * raw_pair_energy).any() | (~torch.isfinite(after_sq)).any()
        after_sq.diagonal(dim1=-2, dim2=-1).copy_(energy)
        projected_energy.add_(energy.sum(0))
        post_norm.add_(after_sq.clamp_min_(0).sqrt_().sum(0))
    if bool(invalid) or not bool(torch.isfinite(pre_norm).all()):
        raise ValueError("stock geometry contains invalid mass, nonfinite rows or inconsistent projected Gram energy")
    rows = stock_rows.size(0)
    return projected_energy / rows, mass.mean(dim=(0, 1)), pre_norm / rows, post_norm / rows


def profile_add(total, contribution):
    if total is None:
        return tuple(item.clone() for item in contribution)
    for accumulator, item in zip(total, contribution, strict=True):
        accumulator.add_(item)
    return total


def sender_positions(case):
    (anchor, evidence, _), _ = stock_mass.sender_groups(case)
    return tuple(sorted((*anchor, *evidence)))


def attention_type(parent, *, head_layout=HEAD_LAYOUT):
    class HeadGeometryAttention(parent):
        def __init__(self, model):
            super().__init__(model)
            self.case = None
            self.columns = None
            self.projection_banks = {}

        def set_run(self, case):
            if self.case is not case:
                self.case = case
                self.senders = sender_positions(case)
                self.columns = None
            self.audit = {}
            self.mode = "flash"

        def forward(self, module, q, k, v, mask, dropout=0., scaling=None, **kwargs):
            def read(values):
                return self.original(module, q, k, values, mask, dropout=dropout, scaling=scaling, **kwargs)

            stock, auxiliary = read(v)
            layer = module.layer_idx
            if layer not in LAYERS:
                return stock, auxiliary
            if self.case is None or layer in self.audit:
                raise ValueError("missing or repeated registered head geometry layer")
            heads, kv_heads, dimension = head_layout
            width = self.case["width"]
            mirrors = stock_mass.held.MIRRORS
            if (mask is not None or dropout or not module.is_causal or auxiliary is not None
                    or q.shape != (mirrors, heads, width, dimension)
                    or k.shape != (mirrors, kv_heads, width, dimension) or v.shape != k.shape
                    or not q.dtype == k.dtype == v.dtype == stock.dtype == torch.bfloat16
                    or stock.shape != (mirrors, width, heads, dimension)):
                raise ValueError("head geometry requires the original unpadded native BF16 Flash layout")

            if self.columns is None:
                self.columns = stock_mass.indicator_columns(width, (self.senders,), device=v.device, dtype=v.dtype)
            no_evidence, zero_aux = read(zero_senders(v, self.senders))
            indicator, indicator_aux = read(stock_mass.indicator_values(v, self.columns))
            if zero_aux is not None or indicator_aux is not None:
                raise ValueError("auxiliary attention output changed during stock geometry replay")

            weight = module.o_proj.weight
            if layer not in self.projection_banks:
                self.projection_banks[layer] = weight, output_columns(weight, heads, dimension)
            source_weight, columns = self.projection_banks[layer]
            if source_weight is not weight:
                raise ValueError("the stock output-projection bank changed")
            self.audit[layer] = row_geometry(stock, no_evidence, indicator, columns, self.case["receiver"])
            return stock, auxiliary

        def world_profile(self):
            if set(self.audit) != set(LAYERS):
                raise ValueError("the geometry hook must visit blocks 9–12 exactly once")
            return tuple(torch.stack(part) for part in zip(*(self.audit[layer] for layer in LAYERS), strict=True))

    return HeadGeometryAttention


def check_held_gate(receipt):
    half = receipt["half_band"]
    if (receipt["study"] != "kam-wikisql-held-half-confirmation-owner-grade-v1"
            or receipt["decision"] != "held_half_band_pass" or receipt["nominee"] != "9-12"
            or receipt["parent_band_interval"] != "9-16" or receipt["other_bands_closed"] is not True
            or receipt["paired_families"] != stock_mass.held.HELD_CASES
            or receipt["mirrors_per_world"] != stock_mass.held.MIRRORS
            or tuple(receipt["fixed_seeds"]) != SEEDS or receipt["stock_gate"]["passed"] is not True
            or half["passed"] is not True or not all(
                half["primary"][name]["gate"]["passed"] is True
                for name in ("rotated_cut_minus_cut", "retain_minus_rotated_add_back"))):
        raise ValueError("the registered held half-band result does not authorize a stock head geometry pass")


def admit(args):
    held = stock_mass.held
    held.pinned_bytes(args.head_protocol, PROTOCOL_SHA256)
    check_held_gate(json.loads(held.pinned_bytes(args.held_half_receipt, HELD_HALF_SHA256)))
    return stock_mass.admit(args)


def score(cases, archived, infer, hook, margins, exact, native_context, device, *, canary):
    held, development = stock_mass.held, stock_mass.development
    clean, prior_words = held.clean_reference(cases, infer, margins, native_context, device)
    for stock, previous in zip(prior_words, archived, strict=True):
        if [development.signed_margin_words(pair) for pair in stock["worlds"]] != previous:
            raise ValueError("ordinary stock margins did not exactly replay the historical development fit")
    total = None
    with native_context(), hook.installed():
        for case, clean_worlds, recorded in zip(cases, clean, prior_words, strict=True):
            family_sum = None
            for world, (known, known_margin) in enumerate(zip(clean_worlds, recorded["worlds"], strict=True)):
                tokens, mask = held.mirror_batch(case, world, device)
                hook.set_run(case)
                projected = infer(tokens, mask).detach().to("cpu", copy=True)
                if (not exact(projected, known) or development.signed_margin_words(margins(projected))
                        != development.signed_margin_words(known_margin)):
                    raise ValueError("stock observation changed native A/B words or signed margins")
                measured = hook.world_profile()
                if not canary:
                    family_sum = profile_add(family_sum, measured)
            if not canary:
                total = profile_add(total, tuple(tensor.div_(held.WORLDS) for tensor in family_sum))
    return None if canary else {name: item.div_(len(cases)).cpu().tolist() for name, item in zip(FIELDS, total, strict=True)}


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
        raise ValueError("head geometry array index does not match the registered fit seed")
    if not torch.cuda.is_available() or "RTX PRO 6000" not in torch.cuda.get_device_name():
        raise ValueError("head geometry requires its registered HPG RTX PRO 6000")
    filename = f"head-geometry-canary-{args.seed}.safe.json" if args.canary else f"head-geometry-{args.seed}.safe.json"
    output = args.stage / filename
    if output.exists() or output.is_symlink():
        raise ValueError("head geometry receipt already exists")
    if args.canary:
        first = min(range(len(cases)), key=lambda i: cases[i]["width"])
        last = max(range(len(cases)), key=lambda i: cases[i]["width"])
        if cases[first]["width"] == cases[last]["width"]:
            raise ValueError("the technical canary requires two distinct native widths")
        cases, archived = [cases[first], cases[last]], [archived[first], archived[last]]

    with torch.inference_mode():
        _, identity, adapter, model, stack, projection, hook = load_updated(
            args.root, args.source, args.work, RUNS.index((args.seed, "endpoint")),
            attention_type(WindowAttention), position_train=True,
        )
        if (adapter != pins["adapter_sha256"] or identity["source_checkpoint_sha256"] != pins["source_checkpoint_sha256"]
                or not exact_logits(projection, model.lm_head.weight[32:34])):
            raise ValueError("stock geometry reader differs from the archived development endpoint or native A/B rows")

        def infer(tokens, mask):
            return next_logits(model, stack, tokens, mask, projection=projection)[0]

        def native_context():
            return sdpa_kernel(SDPBackend.FLASH_ATTENTION)

        profiles = score(cases, archived, infer, hook, raw_margins, exact_logits, native_context, "cuda",
                         canary=args.canary)
    result = {
        "study": STUDY, "phase": "canary" if args.canary else "stock_only", "seed": args.seed, "array_index": index,
        "job_id": os.environ.get("SLURM_JOB_ID"), "paired_components": len(cases),
        "layers": [layer + 1 for layer in LAYERS], "query_heads": HEAD_LAYOUT[0], "kv_heads": HEAD_LAYOUT[1],
        "head_dimension": HEAD_LAYOUT[2], "worlds_per_case": stock_mass.held.WORLDS,
        "mirrors_per_world": stock_mass.held.MIRRORS, "protocol_sha256": PROTOCOL_SHA256,
        "held_half_receipt_sha256": HELD_HALF_SHA256, **pins, "stock_logits_exact": True, "stock_margins_exact": True,
        "archived_stock_margins_exact": True, "all_registered_geometry_layers_checked": True,
        "stock_output_unchanged": True, "held_worlds_accessed": False, "outcomes_exported": False,
    }
    if args.canary:
        result |= {"distinct_native_widths_checked": True, "stock_profiles_exported": False}
    else:
        result |= {"profiles": profiles, "stock_profiles_exported": True}
    with TemporaryDirectory(prefix=".pending-head-geometry-", dir=args.stage) as temporary:
        buffered = Path(temporary) / filename
        write_json(buffered, result)
        os.link(buffered, output)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "source", "work", "stage", "geometry-stage", "wire", "protocol", "development-receipt",
                 "edge-development-receipt", "archived-band-tape", "head-protocol", "held-half-receipt"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--geometry-manifest-sha256", required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--canary", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
