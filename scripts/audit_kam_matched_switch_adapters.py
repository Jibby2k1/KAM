#!/usr/bin/env python3
"""Compare support-only adaptation with equal-budget tokenwise residuals."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn.functional import silu

from audit_kam_markov_recency import scores
from kam.data.markov_switching import draw, weighted_switch_predictive
from kam.transformer.positional_controls import TranslatedSinusoid
from kam_learning_dynamics_markov import STATES, construct, hash_file
from kam_markov_switch_adaptation import (
    AGES, BATCH, DEFAULT_LR, FIT_WIDTH, GPU, PRIOR, RETENTION, SEEDS, SWITCHES, TARGETS, UPDATES,
    data_paths, digest, training_parameters,
)
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld12-matched-switch-adapters-v1"
MODES = ("bank", "silu", "linear")
WIDTHS = (64, 128, 192, 256)
COHORTS = {"test": (580331, 32, 96), "late": (580339, 64, 144)}
N = 512
CAP = .02
LOCAL_NEURONS = 32
COUNT = 6242


class LocalResidual(nn.Module):
    def __init__(self, width, seed, mode):
        super().__init__()
        self.mode = mode
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.input = nn.Linear(width, LOCAL_NEURONS, bias=False)
            self.output = nn.Linear(LOCAL_NEURONS, width)
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)
        self.gate = nn.Parameter(torch.tensor(.10))

    def forward(self, x, return_diagnostics=False):
        assert not return_diagnostics
        hidden = self.input(x)
        return self.gate.tanh() * self.output(silu(hidden) if self.mode == "silu" else hidden)


def panel(name):
    seed, lo, hi = COHORTS[name]
    return draw(seed, N, max(WIDTHS), STATES, PRIOR, tuple(range(lo, hi + 1)), RETENTION)


def fixtures():
    random = torch.Generator().manual_seed(580351)
    x = torch.randn((3, 9), generator=random).mul(2).to(torch.int64) % STATES
    base = construct(SEEDS[0], "T0", torch.device("cpu"))
    initial = base(x)
    for mode in MODES[1:]:
        trained = construct(SEEDS[0], "T0", torch.device("cpu"))
        attach(trained, SEEDS[0], mode, torch.device("cpu"))
        assert sum(p.numel() for p in trained.memory_layers.parameters()) == COUNT
        torch.testing.assert_close(trained(x), initial, rtol=0, atol=0)
    return True


def attach(model, seed, mode, device):
    width = model.config.d_model
    model.memory_layers.extend(LocalResidual(width, seed + 76171 + i, mode).to(device)
                               for i in range(len(model.blocks)))


def freeze(work, adapted, parent):
    before = parent/"ld-curriculum-manifest.json"
    teacher = adapted/"ld-switch-adapt-manifest.json"
    previous = read(teacher)
    assert previous["parent_sha256"] == hash_file(before)
    past = set(sum((a["identities"] for a in previous["registered"].values()), []))
    locks = {}
    for name in COHORTS:
        p = panel(name)
        found = set(p.identities())
        assert len(found) == N and not past & found
        past.update(found)
        locks[name] = {"matrix_ids": p.identities(), "symbols_sha256": symbol_hash(p.symbols)}
    selected = {}
    for seed in SEEDS:
        f = adapted/f"ld-switch-adapt-teacher-{seed}.json"
        r = read(f)
        assert r["manifest_sha256"] == hash_file(teacher)
        selected[str(seed)] = {"id": hash_file(f), "inputs": r["outcome_sha256"],
                               "weights": previous["pins"][str(seed)]["checkpoint"]}
    write_json(work/"matched-switch-adapters-manifest.json", {"protocol": PROTOCOL,
               "source_sha256": hash_file(Path(__file__)), "teacher_manifest_sha256": hash_file(teacher),
               "parent_manifest_sha256": hash_file(before), "test_panels": locks, "seeds": SEEDS,
               "train_labels": BATCH * TARGETS * UPDATES[-1], "modes": MODES, "trainable": COUNT,
               "tensors": selected, "fixture": fixtures(), "primary_bank_margin_nats": CAP})


def symbol_hash(x):
    from hashlib import sha256
    return sha256(x.astype("<i8", copy=False).tobytes()).hexdigest()


def run(work, adapted, parent, seed):
    mark = work/"matched-switch-adapters-manifest.json"
    lock = read(mark)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == hash_file(Path(__file__))
    assert lock["teacher_manifest_sha256"] == hash_file(adapted/"ld-switch-adapt-manifest.json")
    assert lock["parent_manifest_sha256"] == hash_file(parent/"ld-curriculum-manifest.json")
    assert torch.cuda.get_device_name() == GPU
    device = torch.device("cuda")
    pin = lock["tensors"][str(seed)]
    f = adapted/f"ld-switch-adapt-teacher-{seed}.json"
    assert hash_file(f) == pin["id"]
    files = data_paths(adapted, seed)
    assert {k: digest(p) for k, p in files.items()} == pin["inputs"]
    fit = {k: torch.tensor(np.load(path, allow_pickle=False), device=device) for k, path in files.items()}
    fit["tokens"] = fit["tokens"].long()
    fit["offsets"] = fit["offsets"].long()
    assert fit["tokens"].shape[1:] == (BATCH, FIT_WIDTH)
    test = {}
    for name in COHORTS:
        a = panel(name)
        assert list(a.identities()) == lock["test_panels"][name]["matrix_ids"]
        assert symbol_hash(a.symbols) == lock["test_panels"][name]["symbols_sha256"]
        teacher, _ = weighted_switch_predictive(a.symbols[:, :-1], STATES, PRIOR, SWITCHES, RETENTION)
        test[name] = a, teacher, a.active_probabilities()

    def evaluate(m):
        out = {}
        m.eval()
        with torch.inference_mode():
            for name, (case, truth, actual) in test.items():
                subs = {}
                for width in WIDTHS:
                    m.position.offset = 0 if width <= 128 else 128 - (width - 1)
                    s = scores(m, case.symbols[:, :width])
                    p = truth[:, width - 1]
                    subs[str(width)] = {"expected_nll": (-(actual[:, width - 1] * s).sum(axis=1)).tolist(),
                                        "oracle_kl": (p * (np.log(p) - s)).sum(axis=1).tolist()}
                out[name] = subs
        return out

    reports = {}
    for mode in MODES:
        arm = "K1" if mode == "bank" else "T0"
        path = parent/"snapshots"/f"{seed}-{arm}-mixed"/f"{AGES}.pt"
        assert hash_file(path) == pin["weights"][arm]
        model = construct(seed, arm, device)
        model.position = TranslatedSinusoid(model.config.d_model, minimum=-256, maximum=1024).to(device)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
        if mode != "bank":
            attach(model, seed, mode, device)
        active, frozen = training_parameters(model, "bank")
        trainable = sum(p.numel() for p in active)
        assert trainable == COUNT
        before = evaluate(model)
        state = torch.optim.AdamW(active, lr=DEFAULT_LR, weight_decay=.01, fused=True)
        model.train()
        torch.cuda.synchronize()
        start = perf_counter()
        for batch in range(UPDATES[-1]):
            model.position.offset = fit["offsets"][batch]
            state.zero_grad(set_to_none=True)
            logp = model(fit["tokens"][batch])[:, -TARGETS:].log_softmax(-1)
            loss = -(fit["posterior"][batch] * logp).sum(dim=-1).mean()
            loss.backward()
            state.step()
        torch.cuda.synchronize()
        seconds = perf_counter() - start
        assert all(torch.equal(dict(model.named_parameters())[k], v) for k, v in frozen.items())
        stored = sum(p.numel() for p in model.parameters())
        reports[mode] = {"trainable": trainable, "stored": stored, "initial": before, "trained": evaluate(model),
                         "training_seconds": seconds}
        print(seed, mode, stored, seconds, flush=True)
    assert len({r["stored"] for r in reports.values()}) == 1
    assert reports["silu"]["initial"] == reports["linear"]["initial"]
    write_json(work/f"matched-switch-adapters-{seed}.json", {"protocol": PROTOCOL, "manifest_sha256": hash_file(mark),
               "seed": seed, "gpu": GPU, "torch": str(torch.__version__), "results": reports})


def summary(work, output):
    f = work/"matched-switch-adapters-manifest.json"
    s = read(f)
    assert s["protocol"] == PROTOCOL and s["source_sha256"] == hash_file(Path(__file__))
    signed = {f.stem: hash_file(f)}
    samples = []
    for seed in SEEDS:
        p = work/f"matched-switch-adapters-{seed}.json"
        r = read(p)
        assert r["seed"] == seed and r["protocol"] == PROTOCOL and r["manifest_sha256"] == hash_file(f)
        samples.append(r["results"])
        signed[p.stem] = hash_file(p)
    indices = np.random.default_rng(580353).integers(N,size=(10000,N))

    def stats(z):
        assert z.shape == (len(SEEDS), N) and np.isfinite(z).all()
        return {"mean": float(z.mean()), "by_seed": z.mean(axis=1).tolist(),
                "paired95": np.quantile(z.mean(axis=0)[indices].mean(axis=1), (.025,.975)).tolist()}

    report = {}
    for cohort, width in product(COHORTS, map(str, WIDTHS)):
        def get(mode, phase, field):
            return np.asarray([cell[mode][phase][cohort][width][field] for cell in samples])
        cells = {}
        for mode in MODES:
            a = get(mode, "trained", "expected_nll")
            b = get(mode, "initial", "expected_nll")
            cells[mode] = {"expected_nll": stats(a), "gain_over_matched_initial": stats(b-a),
                           "oracle_kl": stats(get(mode, "trained", "oracle_kl"))}
        bank = get("bank", "trained", "expected_nll")
        c = {}
        for mode in MODES[1:]:
            c[mode] = stats(bank - get(mode, "trained", "expected_nll"))
        report.setdefault(cohort, {})[width] = {"arms": cells, "bank_minus": c}
    primary = report["test"]["128"]["bank_minus"]["silu"]
    gate = primary["mean"] <= -CAP and primary["paired95"][1] < 0 and sum(x < 0 for x in primary["by_seed"]) >= 2
    write_json(output, {"protocol": PROTOCOL, "raw_sha256": signed, "primary_bank_gate": gate, "results": report,
                        "profiles": [{mode: {k: q[k] for k in ("stored", "trainable", "training_seconds")}
                                      for mode, q in p.items()} for p in samples]})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("fixture", "freeze", "run", "summary"))
    p.add_argument("work", type=Path)
    p.add_argument("--adapted", type=Path)
    p.add_argument("--parent", type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.phase == "fixture":
        print(fixtures())
    elif a.phase == "freeze":
        freeze(a.work, a.adapted, a.parent)
    elif a.phase == "run":
        run(a.work, a.adapted, a.parent, a.seed)
    else:
        summary(a.work, a.output)
