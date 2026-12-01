#!/usr/bin/env python3
"""Move the same association evidence and grade both one-token mirror edits."""

import argparse
from pathlib import Path

import numpy as np
import torch

from audit_kam_mixed_support_use import turn_off
from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import OPTIONS, ROOT, bundle_hash, extract, file_hash, model
from kam_mixed_rotary_replication import ARMS, SEEDS, rotary
from prepare_kam_qasper_sufficiency import read
from summarize_kam_mixed_rotary_replication import paired_intervals

PROTOCOL = "kam-ld04-mixed-evidence-distance-v1"
WIDTHS = (80, 112, 160)
PLACEMENTS = ("far", "middle", "near")
PANEL = 512
SOURCES = ("scripts/audit_kam_rotary_evidence_distance.py", "scripts/kam_mixed_rotary_replication.py",
           "scripts/kam_mixed_capability_acquisition.py", "kam/transformer/positional_controls.py")


def material(width):
    rng = np.random.default_rng(np.random.SeedSequence([907237, width]))
    query = rng.integers(12, size=PANEL)
    keys = rng.random((PANEL, 16)).argsort(axis=1)[:, :12]+24
    values = rng.integers(OPTIONS, size=keys.shape)
    base = rng.integers(56, 64, size=(PANEL, width), dtype=np.uint8)
    rows = np.arange(PANEL)
    gold = values[rows, query]
    flipped = (gold+rng.integers(1, OPTIONS, size=PANEL)) % OPTIONS
    labels = np.stack((gold, flipped)).astype(np.uint8)
    base[:, 0] = 66
    base[:, -1] = keys[rows, query]
    for name, start in zip(PLACEMENTS, (3, (width-25)//2, width-27), strict=True):
        entries = start+2*np.arange(keys.shape[1])
        x = base.copy()
        x[:, entries] = keys
        x[:, entries+1] = values
        y = x.copy()
        edits = entries[query]+1
        y[rows, edits] = flipped
        assert (np.count_nonzero(x != y, axis=1) == 1).all()
        for side, target in zip((x, y), labels, strict=True):
            assert all(extract(row, 2) == value for row, value in zip(side, target, strict=True))
        yield name, np.stack((x, y)), labels, width-1-edits


def pins():
    return {str(width): {name: bundle_hash(rows, labels) for name,rows,labels,_ in material(width)}
            for width in WIDTHS}


def freeze(work, parent):
    manifest = parent/"manifest.json"
    panel = pins()
    for width in WIDTHS:
        data = list(material(width))
        assert data[0][-1].min() >= width-27
        assert data[-1][-1].max() <= 25
        # Every width's three placements have exactly the same labeled values.
        assert all(np.array_equal(data[0][2], d[2]) for d in data)
    write_json(work/"manifest.json", {
        "protocol": PROTOCOL, "parent_manifest_sha256": file_hash(manifest),
        "sources": {p: file_hash(ROOT/p) for p in SOURCES},
        "heldout_sha256": panel, "widths": WIDTHS, "placements": PLACEMENTS,
        "examples_per_cell": PANEL, "maximum_training_value_delay": 45,
        "primary": "width-112 far-association, both mirrors correct, K1 minus T1",
        "minimum_improvement_points": 5, "minimum_positive_fit_seeds": 4,
        "causal_secondary": "same-checkpoint native minus bank-disabled, far width 112",
    })


@torch.inference_mode()
def evaluate(net, panel):
    result = {}
    for width, variants in panel.items():
        for name, examples, labels, delay in variants:
            flat = torch.as_tensor(examples.reshape(-1,width), dtype=torch.long)
            logits = torch.cat([net(x)[:, -1, :OPTIONS] for x in flat.split(64)]).double().log_softmax(-1)
            scores = logits.numpy().reshape(2, PANEL, OPTIONS)
            methods = scores.argmax(axis=-1)
            right = methods == labels
            gold_margin = np.take_along_axis(scores, labels[...,None], axis=-1)[:, :, 0]
            mirror_margin = np.take_along_axis(scores, labels[::-1,...,None], axis=-1)[:, :, 0]
            result.setdefault(str(width), {})[name] = {
                "joint_correct": right.all(axis=0).tolist(),
                "single_correct": right.mean(axis=0).tolist(),
                "reflects_edit": (methods[0] != methods[1]).tolist(),
                "paired_truth_nll": (-gold_margin.mean(axis=0)).tolist(),
                "average_margin_over_mirrored_label": (gold_margin-mirror_margin).mean(axis=0).tolist(),
                "delay_range": [int(delay.min()), int(delay.max())],
            }
    return result


def run(work, parent, arm, seed):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    manifest = work/"manifest.json"
    p = read(manifest)
    assert p["protocol"] == PROTOCOL and p["heldout_sha256"] == pins()
    assert all(file_hash(ROOT/f) == h for f, h in p["sources"].items())
    assert file_hash(parent/"manifest.json") == p["parent_manifest_sha256"]
    key = f"ld-rotary-{arm}-{seed}"
    path = parent/f"{key}.json"
    receipt = read(path)
    assert receipt["manifest_sha256"] == p["parent_manifest_sha256"] and (receipt["arm"], receipt["seed"]) == (arm, seed)
    ckpt = parent/f"{key}.pt"
    ckpt_sig = file_hash(ckpt)
    assert ckpt_sig == receipt["checkpoint_sha256"]
    net = model(seed, arm, "cpu").requires_grad_(False)
    rotary(net, "cpu")
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)["model"])
    panel = {w: list(material(w)) for w in WIDTHS}
    native = evaluate(net, panel)
    disabled = None
    if net.memory_layers:
        with turn_off(net):
            disabled = evaluate(net, panel)
    write_json(work/f"ld-evidence-distance-{arm}-{seed}.json", {
        "protocol": PROTOCOL, "manifest_sha256": file_hash(manifest), "checkpoint_sha256": ckpt_sig,
        "source_fit_receipt": file_hash(path), "arm": arm, "seed": seed, "native": native, "disabled": disabled,
    })


def summarize(work, parent, output):
    manifest = work/"manifest.json"
    lock = read(manifest)
    sig = file_hash(manifest)
    assert lock["protocol"] == PROTOCOL and lock["parent_manifest_sha256"] == file_hash(parent/"manifest.json")
    rows, digests = {}, {}
    for a in ARMS:
        for s in SEEDS:
            path = work/f"ld-evidence-distance-{a}-{s}.json"
            row = read(path)
            assert (row["arm"], row["seed"], row["manifest_sha256"]) == (a, s, sig)
            assert row["source_fit_receipt"] == file_hash(parent/f"ld-rotary-{a}-{s}.json")
            rows[a,s] = row
            digests[path.stem] = file_hash(path)
    out = {}
    for width in WIDTHS:
        for placement in PLACEMENTS:
            for metric in ("joint_correct", "single_correct", "reflects_edit", "paired_truth_nll"):
                def matrix(a, kind):
                    v = np.asarray([rows[a,s][kind][str(width)][placement][metric] for s in SEEDS], dtype=float)
                    assert v.shape == (len(SEEDS),PANEL)
                    return v
                native = {a: matrix(a, "native") for a in ARMS}
                comparisons = {
                    "learned_vs_widened": native["K1"]-native["T1"],
                    "learned_vs_fixed": native["K1"]-native["K0"],
                    "learned_native_vs_disabled": native["K1"]-matrix("K1", "disabled"),
                    "fixed_native_vs_disabled": native["K0"]-matrix("K0", "disabled"),
                }
                out.setdefault(str(width), {}).setdefault(placement, {})[metric] = {
                    "means": {a: float(v.mean()) for a, v in native.items()},
                    "contrasts": {key: paired_intervals(val, 907253) for key, val in comparisons.items()},
                }
    primary = out["112"]["far"]["joint_correct"]["contrasts"]["learned_vs_widened"]
    write_json(output, {"protocol": PROTOCOL+"-summary", "manifest_sha256": sig, "raw_sha256": digests,
                        "results": out, "primary": primary,
                        "primary_passed": (primary["delta"] >= lock["minimum_improvement_points"]/100
                            and primary["paired_seed_and_episode_interval"][0] > 0
                            and sum(v > 0 for v in primary["per_seed"]) >= lock["minimum_positive_fit_seeds"])})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "run", "summary"))
    parser.add_argument("work", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--output", type=Path)
    a = parser.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    if a.phase == "freeze":
        freeze(a.work, a.parent)
    elif a.phase == "run":
        run(a.work, a.parent, a.arm, a.seed)
    else:
        summarize(a.work, a.parent, a.output)
