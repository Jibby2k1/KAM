#!/usr/bin/env python3
"""Measure how much of a learned linear correction fits the active KAM subspace."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch

from audit_kam_natural_data import digest
from eval_kam_wikitext_full import DEVICE
from kam_adapter_preservation import LOW_RATE_KL_RECIPE, SEEDS, key
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld05-active-value-span-v1"
WIDTH = 4096
CASES = 24
LIMIT = .50
TOKENS = (-113, -81, -49, -17)


def sources(root, owner, seed):
    base = root / f"adapter-{key(seed, LOW_RATE_KL_RECIPE, 'kam')}.pt"
    linear = owner / f"{seed}-linear" / f"adapter-{key(seed, LOW_RATE_KL_RECIPE, 'linear')}.pt"
    fit = root / f"train-{key(seed, LOW_RATE_KL_RECIPE, 'kam')}.json"
    trial = owner / f"llama-local-rank-{seed}-linear.json"
    assert digest(base) == read(fit)["adapter_sha256"]
    assert digest(linear) == read(trial)["checkpoint_sha256"]
    return base, linear, fit, trial


def freeze(work, root, owner, wiki, gov):
    pins = {}
    rng = np.random.default_rng(580013)
    wspec, winputs = wiki/"wikitext-manifest.json", wiki/"wikitext-tokens.json"
    gspec, ginputs = gov/"govreport-ppl-manifest.json", gov/"govreport-tokens.u32"
    w, g = read(wspec), read(gspec)
    assert digest(winputs) == w["input_sha256"] and digest(ginputs) == g["inputs_sha256"]
    wstart = np.arange(0, w["token_count"] - WIDTH, WIDTH + 32)
    clip = [int(i) for i in sorted(rng.choice(wstart, size=CASES, replace=False))]
    good = [d for d in g["reports"] if d["tokens"] > WIDTH]
    selection = [good[i] for i in sorted(rng.choice(len(good), size=CASES, replace=False))]
    ranges = [{"id": a["id"], "offset": int(a["start"] + rng.integers(a["tokens"] - WIDTH)),
               "hash": a["document_sha256"]} for a in selection]
    for seed in SEEDS:
        entries = sources(root, owner, seed)
        pins[str(seed)] = {k: digest(v) for k, v in zip(("kam", "linear", "kam_fit", "linear_fit"), entries, strict=True)}
    write_json(work/"fixed-local-span-manifest.json", {"protocol": PROTOCOL, "source_sha256": digest(Path(__file__)),
            "width": WIDTH, "query_indices": TOKENS, "model_pins": pins, "rank_3_energy_upper_threshold": LIMIT,
            "wiki": {"spec": digest(wspec), "tokens": digest(winputs), "offsets": clip},
            "gov": {"spec": digest(gspec), "tokens": digest(ginputs), "offsets": ranges}, "fixture": fixture()})


def spectrum(up, down):
    _, r_up = torch.linalg.qr(up, mode="reduced")
    _, r_down = torch.linalg.qr(down.T, mode="reduced")
    middle = r_up @ r_down.T
    return torch.linalg.svdvals(middle)


def projection(plane, up, down):
    gram = plane.transpose(-1, -2) @ plane
    vals, directions = torch.linalg.eigh(gram)
    valid = vals > 1e-10 * vals[:, -1:].clamp(min=1e-100)
    normalization = vals.clamp(min=1e-100).rsqrt() * valid
    basis = (plane @ directions) * normalization[:, None]
    reduced = basis.transpose(-1, -2) @ up
    return ((reduced @ down) ** 2).sum(dim=(-1, -2)), valid.sum(dim=-1)


def fixture():
    r = torch.Generator().manual_seed(580013)
    up = torch.randn(31, 8, generator=r, dtype=torch.float64)
    down = torch.randn(8, 31, generator=r, dtype=torch.float64)
    mat = up @ down
    a = spectrum(up, down)
    torch.testing.assert_close(a, torch.linalg.svdvals(mat)[:8], rtol=1e-12, atol=1e-12)
    selected = torch.randn((3, 31, 3), generator=r, dtype=torch.float64)
    selected[1, :, 2] = selected[1, :, 1]
    selected[2].zero_()
    energy, ranks = projection(selected, up, down)
    assert ranks.tolist() == [3, 2, 0]
    assert all(torch.isfinite(energy)) and float(energy[2]) == 0.
    p = torch.linalg.qr(selected[0]).Q
    truth = (p.T @ mat).square().sum()
    torch.testing.assert_close(energy[0], truth, rtol=1e-12, atol=1e-12)
    assert float(energy[0]) <= float(a[:3].square().sum())
    return True


def run(work, root, owner, wiki, gov, seed):
    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_pretrained_adapters import AdapterStack, mixed_precision
    from audit_kam_llama_local_rank import RankStack
    from torch.nn.functional import rms_norm

    mark = work/"fixed-local-span-manifest.json"
    lock = read(mark)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == digest(Path(__file__))
    assert torch.cuda.get_device_name() == DEVICE
    base, trained, r1, r2 = sources(root, owner, seed)
    assert lock["model_pins"][str(seed)] == {k: digest(v) for k, v in zip(
        ("kam", "linear", "kam_fit", "linear_fit"), (base, trained, r1, r2), strict=True)}
    wspec, wdata = wiki/"wikitext-manifest.json", wiki/"wikitext-tokens.json"
    gspec, gdata = gov/"govreport-ppl-manifest.json", gov/"govreport-tokens.u32"
    for kind, a, b in (("wiki", wspec, wdata), ("gov", gspec, gdata)):
        assert lock[kind]["spec"] == digest(a) and lock[kind]["tokens"] == digest(b)
    raw = np.asarray(read(wdata)["tokens"], dtype=np.int64)
    source = np.fromfile(gdata, dtype="<u4").astype(np.int64)
    panels = {"wiki": np.stack([raw[i:i+WIDTH] for i in lock["wiki"]["offsets"]]),
              "gov": np.stack([source[r["offset"]:r["offset"]+WIDTH] for r in lock["gov"]["offsets"]])}
    model, _ = load_registered_model(root)
    layer_ids = layers_for(model)
    bank = AdapterStack(model, "kam", seed=seed, layers=layer_ids)
    line = RankStack(model, "linear", seed=seed, layers=layer_ids)
    bank.modules.load_state_dict(torch.load(base, map_location="cpu", weights_only=True)["adapter"])
    line.modules.load_state_dict(torch.load(trained, map_location="cpu", weights_only=True)["adapter"])
    bank.active = line.active = False
    locations = torch.tensor(TOKENS, device="cuda")
    captures = [[] for _ in layer_ids]
    hooks = []
    for i, layer in enumerate(layer_ids):
        def grab(_block, _args, result, n=i):
            y = result[0] if isinstance(result, tuple) else result
            captures[n].append(y[:, locations].detach())
        hooks.append(model.model.layers[layer].register_forward_hook(grab))
    cells = {}
    with torch.inference_mode(), mixed_precision():
        for name, value in panels.items():
            for cells_in in torch.tensor(value, device="cuda").split(2):
                model.model(input_ids=cells_in, use_cache=False)
            layers = []
            for i, (fixed, control, used) in enumerate(zip(bank.modules, line.modules, captures, strict=True)):
                h = torch.cat(used).flatten(0, 1)
                used.clear()
                native = fixed.down(rms_norm(h, (h.shape[-1],)))
                route = fixed.router(native, fixed.keys)
                boundaries = (native @ fixed.keys.T).topk(5, dim=-1).values
                ties = (boundaries[:, 3] == boundaries[:, 4]).view(CASES, len(TOKENS))
                values = fixed.experts.values[route.indices].double()
                oriented = values[:, 1:] - values[:, :1]
                space = fixed.up.weight.double() @ oriented.transpose(1, 2)
                up = control.up.weight.double()
                down = control.out.weight.double() @ control.in_projection.weight.double() @ control.down.weight.double()
                sigma = spectrum(up, down).square()
                optimum = sigma[:3].sum() / sigma.sum()
                retained, effective_rank = projection(space, up, down)
                fraction = retained / sigma.sum()
                assert float(fraction.max()) <= float(optimum) + 1e-10
                layers.append({"layer": layer_ids[i], "optimal_rank3_fraction": float(optimum),
                               "actual_active_span_fraction": fraction.view(CASES, len(TOKENS)).mean(dim=1).tolist(),
                               "minimum_active_span_rank": int(effective_rank.min()),
                               "native_boundary_tie_fraction": float(ties.float().mean()),
                               "rank_for_90pct_energy": int((sigma.cumsum(0) / sigma.sum() < .9).sum()) + 1})
            cells[name] = layers
    for h in hooks:
        h.remove()
    bank.close()
    line.close()
    write_json(work/f"fixed-local-span-{seed}.json", {"protocol": PROTOCOL, "manifest_sha256": digest(mark),
               "source_sha256": lock["source_sha256"], "seed": seed, "gpu": DEVICE, "results": cells})


def summary(work, output):
    p = work/"fixed-local-span-manifest.json"
    m = read(p)
    assert m["protocol"] == PROTOCOL and m["source_sha256"] == digest(Path(__file__))
    at = {p.stem: digest(p)}
    records = []
    for s in SEEDS:
        f = work/f"fixed-local-span-{s}.json"
        r = read(f)
        assert r["seed"] == s and r["protocol"] == PROTOCOL and r["manifest_sha256"] == digest(p)
        at[f.stem] = digest(f)
        records.append(r["results"])
    table = {}
    for dataset in ("wiki", "gov"):
        rng = np.random.default_rng(580013)
        samples = rng.integers(CASES, size=(10000, CASES))
        groups = []
        for replicas in zip(*(r[dataset] for r in records), strict=True):
            values = np.array([x["actual_active_span_fraction"] for x in replicas])
            ideals = [v["optimal_rank3_fraction"] for v in replicas]
            groups.append({"layer": replicas[0]["layer"], "actual_fraction": float(values.mean()),
                           "paired95": np.quantile(values.mean(axis=0)[samples].mean(axis=1), (.025, .975)).tolist(),
                           "optimal_rank3_fraction_by_seed": ideals, "optimum_max": max(ideals),
                           "rank_for_90pct_energy_by_seed": [x["rank_for_90pct_energy"] for x in replicas]})
        table[dataset] = groups
    threshold = m["rank_3_energy_upper_threshold"]
    passed = all(float(r["optimum_max"]) < threshold for group in table.values() for r in group)
    write_json(output, {"protocol": PROTOCOL, "raw_sha256": at, "results": table,
                        "optimal_rank3_below_half_in_all_layers": passed})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("fixture", "freeze", "run", "summary"))
    p.add_argument("work", type=Path)
    p.add_argument("--original", type=Path)
    p.add_argument("--owner", type=Path)
    p.add_argument("--wiki", type=Path)
    p.add_argument("--gov", type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.phase == "fixture":
        print(fixture())
    elif args.phase == "freeze":
        freeze(args.work, args.original, args.owner, args.wiki, args.gov)
    elif args.phase == "run":
        run(args.work, args.original, args.owner, args.wiki, args.gov, args.seed)
    else:
        summary(args.work, args.output)
