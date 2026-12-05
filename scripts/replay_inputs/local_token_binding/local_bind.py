"""Compare learned adjacent-token binding with a matched distant-tap control."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import raw_labels as raw
from label_balance import all_panels
from orbit_check import measure as measure_orbit, orbits
from panel import A, FAR, WIDTH, digest, make, verify
from raw_base import amp, atomic_json, parameter_count
from regime import alter, audit, layout_sha, plan
from run import ARCHIVED_TRAIN, ARCHIVED_DEV

TAPS = {"local": (1, 2), "delayed": (5, 6)}


class TokenMixer(nn.Module):
    def __init__(self, base, taps):
        super().__init__()
        self.base = base
        self.taps = taps
        d = base.embedding_dim
        self.mix = nn.Linear(2 * d, d, bias=False)
        nn.init.zeros_(self.mix.weight)
        self.ablate = None

    def forward(self, input_ids):
        emb = self.base(input_ids)
        shifted = [F.pad(emb[:, :-lag], (0, 0, lag, 0)) for lag in self.taps]
        addition = self.mix(torch.cat(shifted, dim=-1))
        if self.ablate is not None:
            addition = addition.masked_fill(self.ablate[..., None], 0)
        return emb + addition


def build(seed, arm, taps):
    net = raw.build(seed, arm)
    net.token_embedding = TokenMixer(net.token_embedding, TAPS[taps])
    return net


def check_symbolic_lookup(data):
    x, y, gold, _, _ = data
    first = F.pad(x[:, :-2], (2, 0), value=-1)
    second = F.pad(x[:, :-1], (1, 0), value=-1)
    value = (x == A) | (x == A + 1)
    score = (first == first[:, -1:]).long() + (second == second[:, -1:]).long()
    score = score.masked_fill(~value, -1)
    scored = score.argmax(-1)
    batch = torch.arange(len(x), device=x.device)
    assert (score == 2).sum(-1).eq(1).all()
    assert torch.equal(gold, scored)
    assert torch.equal(x[batch, scored] - A, y)


def test():
    x = torch.randint(96, (3, 64))
    for arm in raw.ARCH:
        baseline = raw.build(raw.SEEDS[0], arm).eval()
        models = [build(raw.SEEDS[0], arm, taps).eval() for taps in TAPS]
        assert raw.init_sha(models[0]) == raw.init_sha(models[1])
        with torch.no_grad():
            for net in models:
                torch.testing.assert_close(net(x), baseline(x), atol=0, rtol=0)
                # Construct a known lag read and check that altering future tokens is harmless.
                d = net.config.d_model
                net.token_embedding.mix.weight[:, :d].copy_(torch.eye(d))
                shifted = net.token_embedding.base(x)
                lag = net.token_embedding.taps[0]
                mixed = net.token_embedding(x)
                torch.testing.assert_close(mixed[:, lag:], shifted[:, lag:] + shifted[:, :-lag])
                changed = x.clone()
                changed[:, 10:] = (changed[:, 10:] + 1) % 96
                torch.testing.assert_close(net(x)[:, :10], net(changed)[:, :10], atol=0, rtol=0)


def fit(base, seed, taps, device, short):
    ages = (0, 2, 4) if short else raw.AGES
    original = make(np.random.default_rng(seed + 35000), ages[-1] * raw.GROUPS, WIDTH, "train")
    dev = make(np.random.default_rng(182273), 16 if short else 256, WIDTH, "dev", True)
    verify(original, "train")
    verify(dev, "dev")
    if not short:
        assert digest(original) == ARCHIVED_TRAIN[seed] and digest(dev) == ARCHIVED_DEV
    assignment = plan(len(original[0]), seed)
    tape = alter(original, "iid_full", assignment)
    support = audit(original, tape, "iid_full", assignment)
    hexdigest = digest(tape)
    data = raw.tensors(tape, device)
    develop = raw.tensors(dev, device)
    out = base / str(seed) / taps
    out.mkdir(parents=True, exist_ok=False)
    scores = {}
    for arm in raw.ARCH:
        scores[arm] = {}
        for mode in raw.OBJECTIVES:
            net = build(seed, arm, taps)
            init = raw.init_sha(net)
            net = net.to(device)
            optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01, fused=device.type == "cuda")
            start = raw.timer(device)
            training = 0.
            checkpoint = {}
            losses = []
            for step in range(ages[-1] + 1):
                if step in ages:
                    training += raw.timer(device) - start
                    checkpoint[step] = raw.metric(net, develop, device)
                    stamp = (seed, taps, arm, mode, step, hexdigest)
                    filename = out / f"{arm}-{mode}-{step}.pt"
                    tmp = filename.with_suffix(".pending")
                    torch.save({"stamp": stamp, "state": net.state_dict()}, tmp)
                    tmp.replace(filename)
                    start = raw.timer(device)
                if step == ages[-1]:
                    break
                net.train()
                batch = slice(step * raw.GROUPS * 2, (step + 1) * raw.GROUPS * 2)
                x, y, gold, _, _ = (tensor[batch] for tensor in data)
                logits, pointer, _ = raw.model_call(net, x, device)
                loss = F.cross_entropy(logits, y) + (0.5 if mode == "pointer" else 0.0) * F.nll_loss(pointer, gold)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(loss.detach())
            assert torch.isfinite(torch.stack(losses)).all()
            scores[arm][mode] = {"init_sha256": init, "parameters": parameter_count(net),
                                 "optimizer_seconds": training, "dev": checkpoint}
            print(seed, taps, arm, mode, checkpoint[ages[-1]], flush=True)
        assert scores[arm]["answer"]["init_sha256"] == scores[arm]["pointer"]["init_sha256"]
    assert scores["kam"]["answer"]["init_sha256"] == scores["live_qk"]["answer"]["init_sha256"]
    atomic_json(out / "fit.safe.json", {"arms": scores, "train_sha256": hexdigest,
                                       "layout_sha256": layout_sha(tape), "targets": len(data[0]),
                                       "audit": support})


@torch.inference_mode()
def remove_mixer(net, data, device, size=256):
    hits = {name: [] for name in ("query", "query_sham", "gold", "sham")}
    at_query = -1
    # The final marker is causal-final, so its adjacent filler cannot match the two query fields.
    at_filler = -5
    for x, y, gold, sham, _ in zip(*(t.split(size) for t in data), strict=True):
        b = torch.arange(len(y), device=device)
        for name, pos in (("query", at_query), ("query_sham", at_filler), ("gold", gold), ("sham", sham)):
            mask = torch.zeros_like(x, dtype=torch.bool)
            mask[b, pos] = True
            try:
                net.token_embedding.ablate = mask
                logits, pointer, _ = raw.model_call(net, x, device)
            finally:
                net.token_embedding.ablate = None
            corr = (logits.argmax(-1) == y).reshape(-1, 2)
            hits[name].append(torch.stack((corr.all(-1), (pointer.argmax(-1) == gold).reshape(-1, 2).all(-1)), -1))
    return {k: torch.cat(v).double().mean(0).tolist() for k, v in hits.items()}


def verify_held(base, seed, taps, device, short):
    n = 13 if short else 512
    ages = (0, 2, 4) if short else raw.AGES
    controls = [(seed, taps)] if short else [(s, t) for s in raw.SEEDS for t in TAPS]
    for s, t in controls:
        assert (base / str(s) / t / "fit.safe.json").is_file()
    original = make(np.random.default_rng(seed + 35000), ages[-1] * raw.GROUPS, WIDTH, "train")
    taped = alter(original, "iid_full", plan(len(original[0]), seed))
    prefix = 128 if short else 2048
    panels = {"replay": tuple(p[:prefix] for p in taped),
              "fresh_fit_role": make(np.random.default_rng(757431), n, WIDTH, "train", True),
              "unbalanced": all_panels(13 if short else 128)["unbalanced"],
              "9x128": raw.larger_panel(n)}
    for panel in ("replay", "fresh_fit_role"):
        # Replay includes all 16 allowed value assignments, unlike the classic generator check.
        tape = panels[panel]
        assert np.array_equal(tape[1][..., 0] + tape[1][..., 1], np.ones(tape[1].shape[:-1]))
    for i, width in enumerate((WIDTH, FAR)):
        panel = make(np.random.default_rng(812787 + i), n, width, "test", True)
        verify(panel, "test")
        panels[str(width)] = panel
    fresh = make(np.random.default_rng(762307), n, WIDTH, "test", True)
    verify(fresh, "test")
    panels["fresh_64"] = fresh
    prepared = {k: raw.tensors(v, device) for k, v in panels.items()}
    for d in prepared.values():
        check_symbolic_lookup(d)
    movements = {"fixed": orbits(13 if short else 128), "fresh": orbits(13 if short else 128, 395569)}
    moved = {name: raw.tensors(v, device) for name, v in movements.items()}
    for d in moved.values():
        check_symbolic_lookup(d)
    out = base / str(seed) / taps
    receipt = json.loads((out / "fit.safe.json").read_text())
    assert receipt["train_sha256"] == digest(taped)
    result = {"panels": {k: digest(v) for k, v in panels.items()},
              "movement_panels": {k: digest(v) for k, v in movements.items()},
              "pairs": {k: v[1].size // 2 for k, v in panels.items()}, "arms": {}}
    for arm in raw.ARCH:
        result["arms"][arm] = {}
        for mode in raw.OBJECTIVES:
            net = build(seed, arm, taps).to(device).eval()
            trace = {}
            for age in ages:
                ck = torch.load(out / f"{arm}-{mode}-{age}.pt", weights_only=True, map_location="cpu")
                assert ck["stamp"] == (seed, taps, arm, mode, age, receipt["train_sha256"])
                net.load_state_dict(ck["state"])
                trace[age] = {k: raw.metric(net, d, device, causal=k in ("64", "unbalanced") and age == ages[-1])
                              for k, d in prepared.items()}
                if age in (0, ages[-1]):
                    trace[age]["movement"] = {name: measure_orbit(net, d, device) for name, d in moved.items()}
                if age == ages[-1]:
                    trace[age]["remove_mixer"] = remove_mixer(net, prepared["64"], device)
            result["arms"][arm][mode] = trace
    atomic_json(out / "held.safe.json", result)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("fixture", "fixture_cuda", "fit", "held"))
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int, choices=raw.SEEDS)
    p.add_argument("taps", choices=TAPS)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    short = args.role.startswith("fixture")
    device = torch.device("cpu" if args.role == "fixture" else "cuda")
    backend = torch.nn.attention.SDPBackend
    with torch.nn.attention.sdpa_kernel(backend.MATH if device.type == "cpu" else backend.FLASH_ATTENTION):
        if args.role == "fixture":
            test()
        if short or args.role == "fit":
            fit(args.out, args.seed, args.taps, device, short)
        if short or args.role == "held":
            verify_held(args.out, args.seed, args.taps, device, short)
