"""Counterfactual field-gap and order changes on frozen raw-token models."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from local_bind import TAPS, build
from panel import WIDTH, digest, make, verify
from raw_base import atomic_json
from raw_labels import AGES, ARCH, OBJECTIVES, SEEDS, metric, tensors


def views(n):
    base = make(np.random.default_rng(817701), n, WIDTH, "test", True)
    verify(base, "test")
    words, labels, gold, sham, slots = base
    cases = {}
    for tag, lags, query_reverse in (
        ("intact", (2, 1), False),
        ("reverse_records", (1, 2), False),
        ("reverse_joint", (1, 2), True),
        ("record_gap", (3, 1), False),
    ):
        x = words.copy()
        if lags != (2, 1):
            at1 = np.broadcast_to((slots - 2)[:, :, None, :], (*x.shape[:-1], 4))
            at2 = np.broadcast_to((slots - (3 if tag == "record_gap" else 1))[:, :, None, :], at1.shape)
            one = np.take_along_axis(x, at1, -1)
            two = np.take_along_axis(x, at2, -1)
            if tag == "record_gap":
                assert (two >= 56).all()
            np.put_along_axis(x, at1, two, -1)
            np.put_along_axis(x, at2, one, -1)
        if query_reverse:
            x[..., [-3, -2]] = x[..., [-2, -3]]
        assert np.array_equal(np.sort(x, axis=-1), np.sort(words, axis=-1))
        assert np.array_equal(x[:, :, 0, -32:], x[:, :, 1, -32:])
        ix = lambda v: np.broadcast_to(v[:, :, None, :], (*x.shape[:-1], v.shape[-1]))
        first = np.take_along_axis(x, ix(slots - lags[0]), -1)
        second = np.take_along_axis(x, ix(slots - lags[1]), -1)
        hit = ((first == x[..., -2 if query_reverse else -3, None]) &
               (second == x[..., -3 if query_reverse else -2, None]))
        assert (hit.sum(-1) == 1).all()
        matches = np.take_along_axis(ix(slots), hit.argmax(-1)[..., None], -1)[..., 0]
        assert (matches == gold[..., None]).all()
        cases[tag] = x, labels, gold, sham, slots
    return cases


def main(root, seed, taps, short):
    panel = views(13 if short else 512)
    device = torch.device("cpu" if short else "cuda")
    prepared = {k: tensors(v, device) for k, v in panel.items()}
    home = root / str(seed) / taps
    fit = json.loads((home / "fit.safe.json").read_text())
    age = 4 if short else AGES[-1]
    result = {}
    for arm in ARCH:
        scores = {}
        for mode in OBJECTIVES:
            net = build(seed, arm, taps).to(device).eval()
            ck = torch.load(home / f"{arm}-{mode}-{age}.pt", weights_only=True, map_location="cpu")
            assert ck["stamp"] == (seed, taps, arm, mode, age, fit["train_sha256"])
            net.load_state_dict(ck["state"])
            scores[mode] = {k: metric(net, d, device, causal=True) for k, d in prepared.items()}
        result[arm] = scores
    atomic_json(home / "layout.safe.json", {"panels": {k: digest(v) for k, v in panel.items()}, "arms": result})


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("seed", type=int, choices=SEEDS)
    ap.add_argument("taps", choices=TAPS)
    ap.add_argument("--short", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    alg = torch.nn.attention.SDPBackend
    with torch.nn.attention.sdpa_kernel(alg.MATH if a.short else alg.FLASH_ATTENTION):
        main(a.root, a.seed, a.taps, a.short)
