#!/usr/bin/env python3
"""Test whether a continuous local map rescues a constant support dictionary."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit_kam_llama_local_mixers import LocalAdapter, ResearchStack, read_panels, score_panels
from audit_kam_natural_data import digest
from eval_kam_wikitext_full import DEVICE
from kam.memory.experts import VectorExperts
from kam_adapter_preservation import LOW_RATE_KL_RECIPE, SEEDS, key
from kam_math_kl_protocol import write_json
from kam_pretrained_adapters import AdapterStack, ResidualAdapter, WIDTH
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld05-ld06-local-rank-rescue-v1"
ARMS = ("linear", "bank-linear", "bank-silu")
REFERENCES = ("kam", "mlp")
FITTED_ARMS = (*ARMS, *REFERENCES)
RECOVERY_MIN = .5
BANK_DROP = .005


class RankAdapter(LocalAdapter):
    def __init__(self, hidden, arm, seed):
        if arm == "linear":
            super().__init__(hidden, "mlp", seed)
        else:
            ResidualAdapter.__init__(self, hidden, "kam", seed)
            self.router.validate_generated_indices = False
            self.keys = self.keys[:2 * WIDTH].clone()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + 99073)
                subset = VectorExperts(2 * WIDTH, WIDTH)
                with torch.no_grad():
                    subset.values.copy_(self.experts.values[:2 * WIDTH])
                self.experts = subset
                self.in_projection = nn.Linear(WIDTH, WIDTH, bias=False)
                self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.arm = arm
        self.intervention = "none"

    def forward(self, x):
        z = self.down(F.rms_norm(x, (x.shape[-1],)))
        value = 0.
        if self.intervention != "no-local":
            h = self.in_projection(z)
            value = self.out(F.silu(h) if self.arm == "bank-silu" else h)
        if self.arm != "linear" and self.intervention != "no-bank":
            flat = z.reshape(-1, WIDTH)
            value = value + self.experts(flat, self.router(flat, self.keys)).reshape_as(z)
        return x + self.up(value).to(x.dtype)


class RankStack(AdapterStack):
    def __init__(self, model, arm, *, seed, layers):
        self.active = True
        self.modules = nn.ModuleList(RankAdapter(model.config.hidden_size, arm, seed + k) for k in layers)
        self.handles = [model.model.layers[k].register_forward_hook(self.hook(adapter))
                        for k, adapter in zip(layers, self.modules, strict=True)]
        self.modules.cuda()
        n = len(layers) * (2 * model.config.hidden_size * WIDTH + 4 * WIDTH**2)
        assert sum(p.numel() for p in self.modules.parameters()) == n


def inner_read_and_jacobian(z, layer, arm):
    z = z.double()
    jacobian = z.new_zeros((len(z), WIDTH, WIDTH))
    margin = None
    if arm in ("kam", "bank-linear", "bank-silu"):
        scores = z @ layer.keys.double().T
        values, locs = scores.topk(5, dim=-1)
        locs = locs[:, :4]
        margin = values[:, 3] - values[:, 4]
        weights = values[:, :4].softmax(dim=-1)
        keys = layer.keys[locs].double()
        data = layer.experts.values[locs].double()
        vbar = (weights[:, :, None] * data).sum(dim=1)
        kbar = (weights[:, :, None] * keys).sum(dim=1)
        derivatives = weights[:, :, None] * (keys - kbar[:, None])
        jacobian += (data - vbar[:, None]).transpose(1, 2) @ derivatives
    if arm != "kam":
        first, second = layer.in_projection.weight.double(), layer.out.weight.double()
        if arm in ("mlp", "bank-silu"):
            states = z @ first.T
            sigmoid = states.sigmoid()
            derivative = sigmoid * (1. + states * (1. - sigmoid))
            jacobian += second[None] @ (derivative[:, :, None] * first[None])
        else:
            jacobian += second @ first
    return jacobian, margin


def fixtures():
    z = torch.randn(3, WIDTH, dtype=torch.float64, generator=torch.Generator().manual_seed(577103))
    for arm in FITTED_ARMS:
        model = ResidualAdapter(96, "kam", 129) if arm == "kam" else (
            LocalAdapter(96, "mlp", 129) if arm == "mlp" else RankAdapter(96, arm, 129))
        model.double()
        reference = ResidualAdapter(96, "dot", 129)
        assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in reference.parameters())
        if arm == "linear":
            m = LocalAdapter(96, "mlp", 129).double()
            for l, r in zip(model.parameters(), m.parameters(), strict=True):
                torch.testing.assert_close(l, r, rtol=0, atol=0)
        def value(x):
            if arm != "kam":
                y = model.in_projection(x)
                result = model.out(F.silu(y) if arm in ("mlp", "bank-silu") else y)
            else:
                result = 0.
            if arm in ("kam", "bank-linear", "bank-silu"):
                result = result + model.experts(x[None], model.router(x[None], model.keys)).squeeze(0)
            return result
        j, margin = inner_read_and_jacobian(z, model, arm)
        if margin is not None:
            assert float(margin.min()) > 1e-7
        expected = torch.autograd.functional.jacobian(value, z[0], vectorize=True)
        torch.testing.assert_close(j[0], expected, rtol=1e-7, atol=1e-10)
        numerical_rank = (torch.linalg.svdvals(j) > 1e-8).sum(dim=-1)
        assert int(numerical_rank.max()) <= 3 if arm == "kam" else int(numerical_rank.min()) >= WIDTH - 1
    return True


def freeze(work, previous, history, original):
    old = previous / "llama-local-mixer-manifest.json"
    base = history / "llama-live-history-manifest.json"
    a, b = read(old), read(base)
    assert a["panel_sha256"] == digest(base)
    pins = {}
    for seed in SEEDS:
        f = previous / f"llama-local-mixer-{seed}-mlp.json"
        h = history / f"llama-live-history-{seed}.json"
        r = read(f)
        assert r["manifest_sha256"] == digest(old) and read(h)["manifest_sha256"] == digest(base)
        stamp = original / f"train-{key(seed, LOW_RATE_KL_RECIPE, 'kam')}.json"
        pins[str(seed)] = {"mlp_reference": digest(f), "history_reference": digest(h),
                           "kam_reference": digest(stamp), "kam_checkpoint": read(stamp)["adapter_sha256"],
                           "mlp_checkpoint": r["fit"]["adapter_sha256"],
                           "fit_identity": a["baseline"][str(seed)]["fit_identity"]}
    write_json(work / "llama-local-rank-manifest.json", {
        "protocol": PROTOCOL, "source_sha256": digest(Path(__file__)), "local_fit_manifest_sha256": digest(old),
        "history_manifest_sha256": digest(base), "geometries": a["locked_geometries"], "pins": pins,
        "baseline_source": "recomputed archived kam plus trained mlp", "fixture": fixtures(),
        "fit_arms": ARMS, "reference_arms": REFERENCES, "bank_size": 2 * WIDTH,
        "minimum_gap_recovery": RECOVERY_MIN, "bank_removal_minimum_nats": BANK_DROP,
    })


def audit_jacobians(stack, model, frames, arm):
    quantiles = {}
    captures = []
    widths = frames[512]
    selection = {k: torch.tensor(values[:8], device="cuda")[:, :-1] for k, values in widths.items()}
    for mod in stack.modules:
        container = []
        def capture(module, args, row=container):
            x = args[0][:, -128::32]
            z = module.down(F.rms_norm(x, (x.shape[-1],)))
            row.append(z.flatten(0, 1).detach())
        captures.append((container, mod.register_forward_pre_hook(capture)))
    try:
        from kam_pretrained_adapters import mixed_precision

        with torch.inference_mode(), mixed_precision():
            for domain, inputs in selection.items():
                for mini in inputs.split(4):
                    model.model(input_ids=mini, use_cache=False)
                quantiles[domain] = []
                for mod, (captured, _) in zip(stack.modules, captures, strict=True):
                    j, margin = inner_read_and_jacobian(torch.cat(captured), mod, arm)
                    captured.clear()
                    spectrum = torch.linalg.svdvals(j)
                    jrank = (spectrum >= spectrum[:, :1] * 1e-4).sum(dim=-1)
                    energy = spectrum.square()
                    retained = energy.cumsum(dim=-1) / energy.sum(dim=1, keepdim=True).clamp(min=1e-200)
                    threshold = (retained < .9).sum(dim=-1) + 1
                    quantiles[domain].append({"numerical_rank_1e_4": jrank.tolist(), "rank_for_90pct_energy": threshold.tolist(),
                                               "largest_singular_value": spectrum[:, 0].tolist(),
                                               "route_margin": None if margin is None else margin.tolist()})
    finally:
        for _, handle in captures:
            handle.remove()
    return quantiles


def run(work, prior, readers, holdout, history, root, seed, arm):
    from kam_adapter_preservation import layers_for, load_registered_model
    from train_kam_adapter_preservation import train

    assert torch.cuda.get_device_name() == DEVICE
    file = work / "llama-local-rank-manifest.json"
    lock = read(file)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == digest(Path(__file__))
    assert lock["local_fit_manifest_sha256"] == digest(prior / "llama-local-mixer-manifest.json")
    assert lock["history_manifest_sha256"] == digest(history / "llama-live-history-manifest.json")
    receipt = lock["pins"][str(seed)]
    if arm in ARMS:
        folder = work / f"{seed}-{arm}"
        folder.mkdir(exist_ok=True)
        for name in ("model", "token-manifest.json", "model-sha256.txt", "model-origin.txt", *(f.name for f in root.glob("*.u32"))):
            dst = folder / name
            if not dst.is_symlink():
                dst.symlink_to(root / name)
            assert dst.resolve() == (root / name).resolve()
        fit = folder / f"train-{key(seed, LOW_RATE_KL_RECIPE, arm)}.json"
        if not fit.exists():
            train(folder, seed, LOW_RATE_KL_RECIPE, arm, adapter_factory=RankStack,
                  intervention={"protocol": PROTOCOL, "manifest_sha256": digest(file)})
        score = read(fit)
        assert all(score[k] == v for k, v in receipt["fit_identity"].items())
        checkpoint = folder / f"adapter-{key(seed, LOW_RATE_KL_RECIPE, arm)}.pt"
        expected = score["adapter_sha256"]
    else:
        folder = root if arm == "kam" else prior / f"{seed}-mlp"
        checkpoint = folder / f"adapter-{key(seed, LOW_RATE_KL_RECIPE, arm)}.pt"
        expected = receipt[f"{arm}_checkpoint"]
        score = None
    assert digest(checkpoint) == expected
    model, _ = load_registered_model(root)
    factory = (AdapterStack if arm == "kam" else ResearchStack) if arm in REFERENCES else RankStack
    stack = factory(model, arm, seed=seed, layers=layers_for(model))
    stack.modules.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["adapter"])
    stack.reset()
    frames = read_panels(lock["geometries"], readers, holdout, root)
    jac = audit_jacobians(stack, model, frames, arm)
    results = {"native": score_panels(model, frames)}
    if arm.startswith("bank"):
        for name in ("no-bank", "no-local"):
            for layer in stack.modules:
                layer.intervention = name
            results[name] = score_panels(model, {512: frames[512]})
    stack.close()
    write_json(work / f"llama-local-rank-{seed}-{arm}.json", {
        "protocol": PROTOCOL, "manifest_sha256": digest(file), "source_sha256": lock["source_sha256"],
        "seed": seed, "arm": arm, "gpu": DEVICE, "torch": str(torch.__version__),
        "fit": score, "checkpoint_sha256": expected, "nll": results, "jacobians": jac,
    })


def summary(work, history, output):
    p = work / "llama-local-rank-manifest.json"
    lock = read(p)
    assert lock["source_sha256"] == digest(Path(__file__)) and lock["protocol"] == PROTOCOL
    assert lock["history_manifest_sha256"] == digest(history / "llama-live-history-manifest.json")
    pins = {p.stem: digest(p)}
    runs = {}
    for seed in SEEDS:
        f = history / f"llama-live-history-{seed}.json"
        assert digest(f) == lock["pins"][str(seed)]["history_reference"]
        runs[seed, "dot"] = {"nll": {"native": read(f)["measurements"]["dot-native"]}}
        pins[f.stem] = digest(f)
        for arm in FITTED_ARMS:
            f = work / f"llama-local-rank-{seed}-{arm}.json"
            q = read(f)
            assert (q["seed"], q["arm"]) == (seed, arm)
            assert q["protocol"] == PROTOCOL and q["manifest_sha256"] == digest(p)
            if q["fit"] is not None:
                assert all(q["fit"][k] == v for k, v in lock["pins"][str(seed)]["fit_identity"].items())
            pins[f.stem] = digest(f)
            runs[seed, arm] = q
    rng = np.random.default_rng(577103)
    table = {}
    set_arms = ("dot", *FITTED_ARMS)
    for width, corpora in lock["geometries"]["panel_counts"].items():
        table[width] = {}
        for domain, count in corpora.items():
            choice = rng.integers(count, size=(10000, count))
            def cases(arm, condition="native"):
                a = np.asarray([runs[s, arm]["nll"][condition][width][domain] for s in SEEDS])
                assert a.shape == (len(SEEDS), count) and np.isfinite(a).all()
                return a
            def estimate(a):
                return {"mean": float(a.mean()), "by_seed": a.mean(axis=1).tolist(),
                        "paired95": np.quantile(a.mean(axis=0)[choice].mean(axis=1), (.025, .975)).tolist()}
            k, d, m = (cases(a) for a in ("kam", "dot", "mlp"))
            arms = {}
            for arm in set_arms:
                z = cases(arm)
                gain = k - z
                armrow = {"nll": estimate(z), "gain_over_kam": estimate(gain), "loss_over_mlp": estimate(z - m),
                          "gap_recovery": float(gain.mean() / (k - d).mean())}
                if width == "512" and arm != "dot":
                    spectra = [runs[s, arm]["jacobians"][domain] for s in SEEDS]
                    armrow["layerwise_median_rank"] = {
                        field: [float(np.median([r for a in spectra for r in a[j][field]])) for j in range(len(spectra[0]))]
                        for field in ("numerical_rank_1e_4", "rank_for_90pct_energy")}
                    if arm.startswith("bank"):
                        armrow["bank_removed_delta"] = estimate(cases(arm, "no-bank") - z)
                        armrow["local_removed_delta"] = estimate(cases(arm, "no-local") - z)
                arms[arm] = armrow
            table[width][domain] = arms
    decisions = {}
    for arm in ARMS:
        natural = [table["512"][k][arm] for k in ("wiki", "code")]
        decisions[arm] = {"recovery_gate": all(r["gap_recovery"] >= RECOVERY_MIN and r["gain_over_kam"]["paired95"][0] > 0
                                               and sum(v > 0 for v in r["gain_over_kam"]["by_seed"]) >= 2 for r in natural),
                          "mechanistic_bank_gate": arm.startswith("bank") and all(r["bank_removed_delta"]["mean"] >= BANK_DROP and
                                    r["bank_removed_delta"]["paired95"][0] > 0 for r in natural)}
    write_json(output, {"protocol": PROTOCOL, "raw_sha256": pins, "results": table, "decisions": decisions})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("fixture", "freeze", "run", "summary"))
    p.add_argument("work", type=Path)
    p.add_argument("--previous", type=Path)
    p.add_argument("--history", type=Path)
    p.add_argument("--readers", type=Path)
    p.add_argument("--holdout", type=Path)
    p.add_argument("--original", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--index", type=int, choices=range(len(SEEDS) * len(FITTED_ARMS)))
    args = p.parse_args()
    if args.phase == "fixture":
        print(fixtures())
    elif args.phase == "freeze":
        freeze(args.work, args.previous, args.history, args.original)
    elif args.phase == "run":
        seed, arm = list(product(SEEDS, FITTED_ARMS))[args.index]
        run(args.work, args.previous, args.readers, args.holdout, args.history, args.original, seed, arm)
    else:
        summary(args.work, args.history, args.output)
