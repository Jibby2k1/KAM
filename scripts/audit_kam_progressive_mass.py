#!/usr/bin/env python3
"""Measure how early exact coordinate groups can certify protected-shortlist mass."""

import argparse
import math
from pathlib import Path

from audit_kam_natural_data import digest
from audit_kam_quantized_mass import CORPORA
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, SEEDS, keyed, read

PROTOCOL = "kam-progressive-mass-v1"
ORDERS = ("high-frequency-first", "low-frequency-first", "query-norm-first")
GROUP_SIZE = 32
LEVELS = (0, 32, 64, 96, 128)
TARGET = 0.95


def compare(q, k, route, lengths, scale):
    import torch

    from kam_backbone_block_attention import BLOCK, QUERY_TILE

    batch, heads, width, dim = q.shape
    _, kv, key_width, key_dim = k.shape
    assert (batch, key_width, key_dim, dim, QUERY_TILE) == (BATCH, width, 128, 128, 32)
    sharing = heads // kv
    positions = torch.tensor(lengths, device=q.device)[:, None] + torch.arange(-QUERY_TILE, 0, device=q.device)
    keys = torch.arange(width, device=q.device)
    causal = (keys <= positions[:, :, None])[:, None]
    selected = route.gather(2, (positions // QUERY_TILE)[:, None, :, None].expand(batch, heads, QUERY_TILE, route.size(-1)))
    retained = selected[..., None].eq(keys // BLOCK).any(dim=-2) & causal
    omitted = causal & ~retained
    queries = q.gather(2, positions[:, None, :, None].expand(batch, heads, QUERY_TILE, dim)).double()
    k = k.double()

    def score(a, b):
        return scale * torch.einsum("bhgqd,bhtd->bhgqt",
            a.reshape(batch, kv, sharing, QUERY_TILE, -1), b).reshape(batch, heads, QUERY_TILE, width)

    def log_ratio(kept, missed):
        return kept.masked_fill(~retained, -torch.inf).logsumexp(dim=-1) - missed.masked_fill(
            ~omitted, -torch.inf).logsumexp(dim=-1)

    # Llama's rotate-half representation pairs each index in the first half with the second half.
    # A group uses 16 complete rotary pairs, preserving their placement in frequency order.
    half = GROUP_SIZE // 2
    groups = [torch.cat((torch.arange(i, i + half), torch.arange(i, i + half) + dim // 2)).to(q.device)
              for i in range(0, dim // 2, half)]
    qgroups, kgroups = ([vector.index_select(-1, group) for group in groups] for vector in (queries, k))
    dots = torch.stack([score(a, b) for a, b in zip(qgroups, kgroups, strict=True)], dim=2)
    qnorm = torch.stack([x.norm(dim=-1) for x in qgroups], dim=2)
    knorm = torch.stack([x.norm(dim=-1) for x in kgroups], dim=2).repeat_interleave(sharing, dim=1)
    budgets = scale * qnorm[..., None] * knorm[..., None, :]
    exact = score(queries, k)
    assert (exact - dots.sum(dim=2)).abs().max() < 1e-10
    threshold = math.log(TARGET / (1 - TARGET))
    true = log_ratio(exact, exact) >= threshold
    key_counts = (positions + 1)[:, None].expand_as(true)
    # GPU work is coarser than an arbitrary row. The last 32 queries may straddle two physical tiles.
    physical = positions // QUERY_TILE
    tile_masks = tuple((physical == which[:, None])[:, None] for which in (physical[:, 0], physical[:, 0] + 1))
    tile_weights = tuple((((positions + 1) * mask[:, 0]).amax(dim=1) * QUERY_TILE)[:, None].expand(batch, heads)
                         for mask in tile_masks)
    order_indices = torch.arange(len(groups), device=q.device).expand(batch, heads, -1)
    order = dict(zip(ORDERS, (order_indices, order_indices.flip(-1),
                            qnorm.square().mean(dim=-1).argsort(dim=-1, descending=True, stable=True)), strict=True))

    def measure(chosen):
        dot = torch.zeros_like(exact)
        error = budgets.sum(dim=2)
        best_low, best_high = -error, error
        used = torch.full_like(true, dim, dtype=torch.long)
        new = torch.ones_like(true)
        curve = []
        for level in LEVELS:
            if level:
                group = chosen[..., level // GROUP_SIZE - 1]
                pick = group[..., None, None, None].expand(batch, heads, 1, QUERY_TILE, width)
                dot = dot + dots.gather(2, pick).squeeze(2)
                error = (error - budgets.gather(2, pick).squeeze(2)).clamp_min_(0.)
                best_low = torch.maximum(best_low, dot - error)
                best_high = torch.minimum(best_high, dot + error)
            assert ((best_low <= exact + 1e-10) & (best_high >= exact - 1e-10)).all()
            lower_ratio = log_ratio(best_low, best_high)
            upper_ratio = log_ratio(best_high, best_low)
            above, below = lower_ratio >= threshold, upper_ratio < threshold
            assert not ((above & ~true) | (below & true)).any()
            finished = (above | below) & new
            used[finished] = level
            new &= ~finished
            curve.append({"accept": int(above.sum()), "reject": int(below.sum()),
                          "all_rows_in_head_tile_decided": sum(
                              int(((above | below | ~mask).all(dim=-1) & mask.any(dim=-1)).sum())
                              for mask in tile_masks)})
        assert not new.any()
        return {"by_dimensions": curve,
                "coordinate_key_work": int((used * key_counts).sum()),
                "tile_coordinate_key_work": sum(
                    int((used.masked_fill(~mask, 0).amax(dim=-1) * weight).sum())
                    for mask, weight in zip(tile_masks, tile_weights, strict=True))}

    return {"rows": true.numel(), "true_mass": int(true.sum()),
            "nonempty_head_tiles": sum(int(mask.any(dim=-1).sum()) * heads for mask in tile_masks),
            "dense_coordinate_key_work": int((dim * key_counts).sum()),
            "dense_tile_coordinate_key_work": sum(int(dim * weight.sum()) for weight in tile_weights),
            "orders": {label: measure(indices) for label, indices in order.items()}}


def run(work, qasper, native, qasper_fit, root, source, checkpoints, corpus, seed):
    import torch

    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens, project
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_backbone_block_attention import block_routes
    from kam_live_token_factorial import GPU

    lock = work / "quantized-mass-manifest.json"
    spec = read(lock)
    assert spec["protocol"] == "kam-quantized-mass-audit-v1" and torch.cuda.get_device_name() == GPU
    if corpus == "qasper":
        public, fixture = qasper / "manifest.json", qasper / "test.json"
        documents = {r["question_id"]: r for r in read(fixture)}
    else:
        public, fixture = native / "nq-native-layout-manifest.json", native / "nq-native-layout-cases.json"
        documents = {r["id"]: r for p in read(fixture) for r in p.values()}
    assert spec["sources"][corpus] == {"spec_sha256": digest(public), "tokens_sha256": digest(fixture)}
    panel = spec["contexts_by_corpus"][corpus]
    chosen = panel[:BATCH] + panel[-BATCH:]
    rows = [documents[row["id"]] for row in chosen]
    for row, case in zip(rows, chosen, strict=True):
        assert len(row["ids"]) == case["input_tokens"] and keyed(row["ids"]) == case["input_sha256"]

    class Observe(RaggedAttention):
        def forward(self, module, q, k, v, mask, dropout=0., scaling=None, **kwargs):
            assert module.layer_idx not in self.audit and scaling == q.size(-1)**-.5
            routes = block_routes(q, k, keep_first=True)
            self.audit[module.layer_idx] = compare(q, k, routes, self.lengths, scaling)
            return super().forward(module, q, k, v, mask, dropout, scaling, **kwargs)

    packets = []
    with torch.inference_mode():
        _, model, stack, _, receipt = load_trained(root, source, checkpoints, RUNS.index((seed, "answer_and_abstention")))
        assert receipt["adapter_sha256"] == read(qasper_fit / "choice.json")["adapter_sha256"][str(seed)]
        stack.context(None, False)
        attention = Observe(model)
        attention.mode = "tail-32"
        with attention.installed():
            for at in range(0, len(rows), BATCH):
                data, indices, cursor, lengths = batch_tokens(attention, rows[at:at + BATCH])
                attention.lengths = lengths
                attention.audit = {}
                logits = project(model, data, indices, cursor - 1)
                assert torch.isfinite(logits).all() and len(attention.audit) == 32
                packets.append({"ids": [row["id"] for row in chosen[at:at + BATCH]],
                                "lengths": lengths, "layers": attention.audit})
    write_json(work / f"progressive-mass-{corpus}-{seed}.json",
        {"protocol": PROTOCOL, "corpus": corpus, "seed": seed, "checkpoint_sha256": receipt["adapter_sha256"],
         "manifest_sha256": digest(lock), "source_sha256": digest(Path(__file__)),
         "target": TARGET, "dimensions": LEVELS, "batches": packets})


def summarize(work):
    lock = work / "quantized-mass-manifest.json"
    manifest = read(lock)
    choice = read(work / "qasper-choice.json")
    hashes, summary = {}, {}
    for corpus in CORPORA:
        panel = manifest["contexts_by_corpus"][corpus]
        cells = []
        for seed in SEEDS:
            path = work / f"progressive-mass-{corpus}-{seed}.json"
            packet = read(path)
            assert (packet["protocol"], packet["corpus"], packet["seed"]) == (PROTOCOL, corpus, seed)
            assert packet["target"] == TARGET and tuple(packet["dimensions"]) == LEVELS
            assert packet["manifest_sha256"] == digest(lock)
            assert packet["checkpoint_sha256"] == choice["adapter_sha256"][str(seed)]
            assert [i for batch in packet["batches"] for i in batch["ids"]] == [r["id"] for r in panel[:BATCH] + panel[-BATCH:]]
            assert all(len(batch["layers"]) == 32 for batch in packet["batches"])
            hashes[path.stem] = digest(path)
            cells.extend(row for batch in packet["batches"] for row in batch["layers"].values())
        out = {field: sum(cell[field] for cell in cells) for field in ("rows", "true_mass", "nonempty_head_tiles",
            "dense_coordinate_key_work", "dense_tile_coordinate_key_work")}
        out["orders"] = {}
        for order in ORDERS:
            modes = [cell["orders"][order] for cell in cells]
            curve = [{field: sum(mode["by_dimensions"][idx][field] for mode in modes) for field in
                      ("accept", "reject", "all_rows_in_head_tile_decided")} for idx in range(len(LEVELS))]
            row_fraction = sum(x["coordinate_key_work"] for x in modes) / out["dense_coordinate_key_work"]
            tile_fraction = sum(x["tile_coordinate_key_work"] for x in modes) / out["dense_tile_coordinate_key_work"]
            half_certified = curve[2]["accept"] / out["true_mass"]
            out["orders"][order] = {"by_dimensions": curve, "row_work_fraction": row_fraction,
                "tile_work_fraction": tile_fraction, "half_width_true_mass_certified": half_certified,
                "passes_kernel_gate": half_certified >= .5 and tile_fraction <= .7}
        summary[corpus] = out
    return {"protocol": PROTOCOL, "manifest_sha256": digest(lock), "target": TARGET, "dimensions": LEVELS,
            "raw_sha256": hashes, "corpora": summary}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    launch = actions.add_parser("run")
    for name in ("work", "qasper", "native", "qasper_fit", "root", "source", "checkpoints"):
        launch.add_argument(name, type=Path)
    launch.add_argument("corpus", choices=CORPORA)
    launch.add_argument("seed", type=int, choices=SEEDS)
    aggregate = actions.add_parser("summary")
    aggregate.add_argument("work", type=Path)
    aggregate.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.action == "run":
        run(args.work, args.qasper, args.native, args.qasper_fit, args.root, args.source, args.checkpoints, args.corpus, args.seed)
    else:
        write_json(args.output, summarize(args.work))
