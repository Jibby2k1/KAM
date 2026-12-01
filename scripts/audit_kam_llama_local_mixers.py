#!/usr/bin/env python3
"""Refit matched tokenwise and eight-token controls on the Llama schedule."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn import functional as F

from audit_kam_natural_data import digest
from eval_kam_wikitext_full import DEVICE
from kam_adapter_preservation import LOW_RATE_KL_RECIPE, SEEDS, key
from kam_math_kl_protocol import write_json
from kam_pretrained_adapters import AdapterStack, HEADS, ResidualAdapter, WIDTH
from prepare_kam_qasper_sufficiency import keyed, read

PROTOCOL = "kam-ld06-llama-local-mixers-v1"
ARMS = ("mlp", "local-dot")
WINDOW = 8
DOMAINS = ("wiki", "code")


class LocalAdapter(ResidualAdapter):
    def __init__(self, hidden, arm, seed):
        super().__init__(hidden, "dot", seed)
        self.arm = arm
        if arm == "mlp":
            del self.qkv
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + 99073)
                self.in_projection = nn.Linear(WIDTH, 2 * WIDTH, bias=False)
                self.out = nn.Linear(2 * WIDTH, WIDTH, bias=False)
        else:
            assert arm == "local-dot"

    def forward(self, x):
        if self.cache_enabled or self.cache is not None:
            raise ValueError("This comparison uses uncached causal prefill")
        z = self.down(F.rms_norm(x, (x.shape[-1],)))
        if self.arm == "mlp":
            value = F.silu(self.in_projection(z))
        else:
            q, k, v = (r.unflatten(-1, (HEADS, WIDTH // HEADS)).transpose(1, 2)
                       for r in self.qkv(z).chunk(3, dim=-1))
            positions = torch.arange(x.size(1), device=x.device)
            delta = positions[:, None] - positions[None, :]
            mask = (delta >= 0) & (delta < WINDOW)
            if self.mask is not None:
                mask = mask & self.mask[:, None, None, :x.size(1)]
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                value = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape_as(z)
        return x + self.up(self.out(value)).to(x.dtype)


class ResearchStack(AdapterStack):
    def __init__(self, model, arm, *, seed, layers):
        self.active = True
        self.modules = nn.ModuleList(LocalAdapter(model.config.hidden_size, arm, seed + index) for index in layers)
        self.handles = [model.model.layers[index].register_forward_hook(self.hook(adapter))
                        for index, adapter in zip(layers, self.modules, strict=True)]
        self.modules.cuda()
        expected = len(layers) * (2 * model.config.hidden_size * WIDTH + 4 * WIDTH**2)
        assert sum(p.numel() for p in self.modules.parameters()) == expected


def fixture():
    random = torch.Generator().manual_seed(574763)
    a = torch.randn(2, 20, 96, generator=random)
    b = a.clone()
    b[:, :8] += 100
    with torch.no_grad():
        for arm in ARMS:
            control = ResidualAdapter(96, "dot", 900)
            m = LocalAdapter(96, arm, 900)
            assert sum(p.numel() for p in m.parameters()) == sum(p.numel() for p in control.parameters())
            torch.testing.assert_close(m.down.weight, control.down.weight, rtol=0, atol=0)
            torch.testing.assert_close(m(a), a, rtol=0, atol=0)
            m.up.weight.copy_(torch.randn(m.up.weight.shape, generator=random))
            exact_from = 8 if arm == "mlp" else 8 + WINDOW - 1
            torch.testing.assert_close(m(a)[:, exact_from:], m(b)[:, exact_from:], rtol=0, atol=0)
    return True



def read_panels(lock, readers, holdout, root):
    panel = readers / "llama-layer-support-manifest.json"
    spec = holdout / "support-ablation-manifest.json"
    inputs = holdout / "support-ablation-inputs.json"
    assert digest(panel) == lock["test_512"] and digest(spec) == lock["test_4096"]
    assert digest(inputs) == lock["test_4096_inputs"]
    archive = {}
    for domain, row in read(panel)["test"].items():
        source = root / f"{domain}-test.u32"
        assert digest(source) == row["token_sha256"]
        tape = np.fromfile(source, dtype="<u4")
        archive[domain] = [tape[i:i + 513].astype(np.int64).tolist() for i in row["positions"]]
    cells, indexes = read(inputs), read(spec)["checks"]
    for domain, rows in cells.items():
        assert [(r["id"], keyed(r["tokens"])) for r in rows] == [(r["id"], r["digest"]) for r in indexes[domain]]
    return {512: archive, 4096: {domain: [r["tokens"] for r in rows] for domain, rows in cells.items()}}


def score_panels(model, inputs):
    from kam_pretrained_adapters import mixed_precision

    result = {}
    with torch.inference_mode(), mixed_precision(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for width, sources in inputs.items():
            output = {}
            target = 128 if width == 512 else 1024
            mini = 4 if width == 512 else 1
            for domain, sequences in sources.items():
                losses = []
                for rows in torch.tensor(sequences, device="cuda").split(mini):
                    hidden = model.model(input_ids=rows[:, :-1], use_cache=False).last_hidden_state[:, -target:]
                    pieces = []
                    for h, y in zip(hidden.split(128, dim=1), rows[:, -target:].split(128, dim=1), strict=True):
                        logits = model.lm_head(h).float()
                        nll = F.cross_entropy(logits.flatten(0, 1), y.reshape(-1), reduction="none")
                        pieces.append(nll.view(len(rows), -1))
                    losses.extend(torch.cat(pieces, dim=1).double().mean(dim=1).tolist())
                output[domain] = losses
            result[str(width)] = output
    return result


def freeze(work, history, root):
    f = history / "llama-live-history-manifest.json"
    s = read(f)
    source = Path(__file__)
    prior = {}
    for seed in SEEDS:
        p = history / f"llama-live-history-{seed}.json"
        r = read(p)
        assert r["manifest_sha256"] == digest(f)
        original = {}
        for arm in ("kam", "dot"):
            trainfile = root / f"train-{key(seed, LOW_RATE_KL_RECIPE, arm)}.json"
            assert trainfile.exists()
            q = read(trainfile)
            original[arm] = {"receipt_sha256": digest(trainfile),
                             "fields": {k: q[k] for k in ("new_trainable_parameters", "train_tokens",
                                     "exposure_sha256", "token_manifest_sha256", "revision", "layers")}}
        assert original["kam"]["fields"] == original["dot"]["fields"]
        prior[str(seed)] = {"history_sha256": digest(p), "fit_identity": original["dot"]["fields"]}
    write_json(work / "llama-local-mixer-manifest.json", {
        "protocol": PROTOCOL, "source_sha256": digest(source), "panel_sha256": digest(f),
        "locked_geometries": {k: s[k] for k in ("test_512", "test_4096", "test_4096_inputs", "panel_counts")},
        "baseline": prior, "fixture_passed": fixture(), "window": WINDOW, "modes": ARMS,
        "primary_domains": DOMAINS, "primary_fraction_of_dot_gain": .5,
    })


def run(work, history, readers, holdout, root, seed, arm):
    from kam_adapter_preservation import layers_for, load_registered_model
    from train_kam_adapter_preservation import train

    assert torch.cuda.get_device_name() == DEVICE
    p = work / "llama-local-mixer-manifest.json"
    lock = read(p)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == digest(Path(__file__))
    assert lock["panel_sha256"] == digest(history / "llama-live-history-manifest.json")
    prior = lock["baseline"][str(seed)]
    assert prior["history_sha256"] == digest(history / f"llama-live-history-{seed}.json")
    study = work / f"{seed}-{arm}"
    study.mkdir(exist_ok=True)
    for name in ("model", "token-manifest.json", "model-sha256.txt", "model-origin.txt", *(p.name for p in root.glob("*.u32"))):
        src, dst = root / name, study / name
        if not dst.is_symlink():
            dst.symlink_to(src)
        assert dst.resolve() == src.resolve()
    result = study / f"train-{key(seed, LOW_RATE_KL_RECIPE, arm)}.json"
    if not result.exists():
        train(study, seed, LOW_RATE_KL_RECIPE, arm, adapter_factory=ResearchStack,
              intervention={"protocol": PROTOCOL, "manifest_sha256": digest(p)})
    receipt = read(result)
    assert all(receipt[k] == v for k, v in prior["fit_identity"].items())
    model, _ = load_registered_model(root)
    stack = ResearchStack(model, arm, seed=seed, layers=layers_for(model))
    artifact = study / f"adapter-{key(seed, LOW_RATE_KL_RECIPE, arm)}.pt"
    assert digest(artifact) == receipt["adapter_sha256"]
    stack.modules.load_state_dict(torch.load(artifact, map_location="cpu", weights_only=True)["adapter"])
    stack.context(None, False)
    inputs = read_panels(lock["locked_geometries"], readers, holdout, root)
    panels = score_panels(model, inputs)
    stack.close()
    write_json(work / f"llama-local-mixer-{seed}-{arm}.json", {
        "protocol": PROTOCOL, "manifest_sha256": digest(p), "source_sha256": lock["source_sha256"],
        "seed": seed, "arm": arm, "gpu": DEVICE, "torch": str(torch.__version__), "fit": receipt, "panels": panels,
    })


def summary(work, history, out):
    f = work / "llama-local-mixer-manifest.json"
    lock = read(f)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == digest(Path(__file__))
    h = history / "llama-live-history-manifest.json"
    assert lock["panel_sha256"] == digest(h)
    pins = {f.stem: digest(f), h.stem: digest(h)}
    data = {}
    for seed in SEEDS:
        p = history / f"llama-live-history-{seed}.json"
        assert digest(p) == lock["baseline"][str(seed)]["history_sha256"]
        old = read(p)["measurements"]
        data[seed] = {arm: old[f"{arm}-native"] for arm in ("kam", "dot")}
        pins[p.stem] = digest(p)
        for arm in ARMS:
            p = work / f"llama-local-mixer-{seed}-{arm}.json"
            r = read(p)
            assert r["seed"] == seed and r["arm"] == arm and r["protocol"] == PROTOCOL
            assert r["manifest_sha256"] == digest(f) and r["source_sha256"] == lock["source_sha256"]
            assert all(r["fit"][k] == v for k, v in lock["baseline"][str(seed)]["fit_identity"].items())
            data[seed][arm] = r["panels"]
            pins[p.stem] = digest(p)
    rng = np.random.default_rng(574763)
    table = {}
    for width, domains in lock["locked_geometries"]["panel_counts"].items():
        for domain, n in domains.items():
            draws = rng.integers(n, size=(10000, n))
            def pair(arm):
                values = np.asarray([data[s][arm][width][domain] for s in SEEDS])
                assert values.shape == (len(SEEDS), n) and np.isfinite(values).all()
                return values
            def estimate(values):
                return {"mean": float(values.mean()), "by_seed": values.mean(axis=1).tolist(),
                        "paired95": np.quantile(values.mean(axis=0)[draws].mean(axis=1), (.025, .975)).tolist()}
            kam, dot = (pair(a) for a in ("kam", "dot"))
            result = {"reference_dot_gain": estimate(kam - dot)}
            for arm in ARMS:
                proposed = pair(arm)
                result[arm] = {"nll": estimate(proposed), "gain_over_kam": estimate(kam - proposed),
                               "loss_over_dot": estimate(proposed - dot),
                               "fraction_of_dot_gain": float((kam - proposed).mean() / (kam - dot).mean())}
            table.setdefault(width, {})[domain] = result
    gates = {}
    for arm in ARMS:
        tests = [table["512"][domain][arm] for domain in DOMAINS]
        gates[arm] = all(r["fraction_of_dot_gain"] >= .5 and r["gain_over_kam"]["paired95"][0] > 0
                         and sum(x > 0 for x in r["gain_over_kam"]["by_seed"]) >= 2 for r in tests)
    write_json(out, {"protocol": PROTOCOL, "raw_sha256": pins, "primary_gates": gates, "domains": table})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("fixture", "freeze", "run", "summary"))
    p.add_argument("work", type=Path)
    p.add_argument("--history", type=Path)
    p.add_argument("--readers", type=Path)
    p.add_argument("--holdout", type=Path)
    p.add_argument("--original", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--index", type=int, choices=range(len(SEEDS) * len(ARMS)))
    a = p.parse_args()
    if a.phase == "fixture":
        print(fixture())
    elif a.phase == "freeze":
        freeze(a.work, a.history, a.original)
    elif a.phase == "run":
        seed, arm = list(product(SEEDS, ARMS))[a.index]
        run(a.work, a.history, a.readers, a.holdout, a.original, seed, arm)
    else:
        summary(a.work, a.history, a.output)
