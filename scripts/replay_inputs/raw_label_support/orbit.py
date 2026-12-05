"""Measure terminal-query routing across fixed cyclic moves of intact records."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from panel import WIDTH, digest, make, verify
from raw_base import amp, atomic_json
from raw_labels import AGES, ARCH, OBJECTIVES, REGIMES, SEEDS, build, tensors


def orbits(n):
    view = make(np.random.default_rng(983279), n, WIDTH, "test", True)
    verify(view, "test")
    words, labels, gold, sham, slots = view
    rows, queries = np.indices(gold.shape)
    displacements = np.arange(-2, 1)
    source_spans = slots[..., None] + displacements
    original = np.take_along_axis(
        words[..., None, :], source_spans[:, :, None, :, :], axis=-1
    )
    combined = []
    for shift in range(4):
        moved = words.copy()
        for column in range(4):
            dst = source_spans[:, :, column]
            moved[rows[..., None], queries[..., None], :, dst] = (
                original[:, :, :, (column - shift) % 4].transpose(0, 1, 3, 2)
            )
        gold_slot = (slots == gold[..., None]).argmax(-1)
        sham_slot = (slots == sham[..., None]).argmax(-1)
        new_gold = slots[rows, queries, (gold_slot + shift) % 4]
        new_sham = slots[rows, queries, (sham_slot + shift) % 4]
        moved_view = moved, labels, new_gold, new_sham, slots
        verify(moved_view, "test")
        combined.append(moved_view)
    assert np.array_equal(combined[0][0], words)
    assert np.array_equal(np.sort(np.stack([v[2] for v in combined], -1), -1), slots)
    untouched = np.ones(words.shape, dtype=bool)
    np.put_along_axis(untouched, source_spans.reshape(n, 4, 1, -1), False, -1)
    assert all(np.array_equal(v[0][untouched], words[untouched]) for v in combined)
    return tuple(np.concatenate(parts, axis=1) for parts in zip(*combined, strict=True))


@torch.inference_mode()
def measure(net, inputs, device):
    totals = {}
    count = 0
    for x, y, gold, _, slots in zip(*(a.split(256) for a in inputs), strict=True):
        at = torch.arange(len(y), device=device)
        gold_slot = (gold[:, None] == slots).long().argmax(-1)
        match1 = x[at[:, None], slots - 2] == x[:, -3, None]
        match2 = x[at[:, None], slots - 1] == x[:, -2, None]
        role = 2 * (~match1).long() + (~match2).long()
        assert torch.equal(role.sort(dim=-1).values, torch.arange(4, device=device).expand_as(role))
        role_order = role.argsort(dim=-1)
        with amp(device):
            logits = net(x)[:, -1, 48:50]
        correct = logits.argmax(-1) == y
        pointer, masses, entropies, margins, record = [], [], [], [], []
        for block in net.blocks:
            mixed, head = block.attn.read
            block.attn.read = None
            head_slots = head.gather(-1, slots[:, None, :].expand(-1, head.shape[1], -1))
            semantic = head_slots.gather(-1, role_order[:, None, :].expand_as(head_slots))
            conditional = head_slots.log_softmax(-1)
            masses.append(semantic.exp())
            record.append(head_slots.logsumexp(-1).exp())
            entropies.append(-(conditional.exp() * conditional).sum(-1) / np.log(4))
            margins.append(semantic[..., 0] - semantic[..., 1:].logsumexp(-1) + np.log(3))
            pointer.append(mixed[at[:, None], slots].softmax(-1))
        matrix = torch.stack(pointer, dim=1)
        true_slot = torch.nn.functional.one_hot(gold_slot, 4).to(matrix.dtype)
        batch = {
            "accuracy": correct.double().sum() * 0.5,
            "both": correct.reshape(-1, 2).all(-1).double().sum(),
            "pointer_top1": (mixed.argmax(-1) == gold).double().sum() * 0.5,
            "head_role_mass": torch.stack(masses, 1).double().sum(0) * 0.5,
            "head_record_mass": torch.stack(record, 1).double().sum(0) * 0.5,
            "head_slot_entropy": torch.stack(entropies, 1).double().sum(0) * 0.5,
            "head_gold_log_gap": torch.stack(margins, 1).double().sum(0) * 0.5,
            "slot_matrix": torch.einsum("bi,blj->lij", true_slot.double(), matrix.double()) * 2,
        }
        for k, v in batch.items():
            totals[k] = totals.get(k, 0) + v
        count += len(y) // 2
    result = {k: (v / count).tolist() for k, v in totals.items()}
    torch.testing.assert_close(totals["slot_matrix"].sum(-1) / count,
                               torch.ones_like(totals["slot_matrix"].sum(-1)), atol=2e-6, rtol=0)
    return result


def run(root, seed, regime, device, short):
    view = orbits(13 if short else 128)
    inputs = tensors(view, device)
    home = root / str(seed) / regime
    fit = json.loads((home / "fit.safe.json").read_text())
    report = {}
    for arm in ARCH:
        by_objective = {}
        for mode in OBJECTIVES:
            net = build(seed, arm).to(device).eval()
            trace = {}
            for age in ((0, 2, 4) if short else AGES):
                ck = torch.load(home / f"{arm}-{mode}-{age}.pt", weights_only=True, map_location="cpu")
                assert (ck["seed"], ck["step"], ck["arm"], ck["mode"], ck["regime"], ck["train_sha256"]) == (
                    seed, age, arm, mode, regime, fit["train_sha256"])
                net.load_state_dict(ck["weights"])
                trace[age] = measure(net, inputs, device)
            by_objective[mode] = trace
        report[arm] = by_objective
    atomic_json(home / "orbit.safe.json", {"sha256": digest(view), "pairs": view[1].size // 2, "arms": report})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("regime", choices=REGIMES)
    parser.add_argument("--short", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cpu" if args.short else "cuda")
    with torch.nn.attention.sdpa_kernel(
        torch.nn.attention.SDPBackend.MATH if args.short else torch.nn.attention.SDPBackend.FLASH_ATTENTION
    ):
        run(args.root, args.seed, args.regime, device, args.short)
