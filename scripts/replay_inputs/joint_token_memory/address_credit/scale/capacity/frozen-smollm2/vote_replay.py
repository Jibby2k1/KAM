"""Decompose fixed-receiver comparisons using the sealed heads and opened scores."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from address_head import AddressHead, CAP, target_read
from fit_address import FitInputs, GATE, SEEDS, load, read, sha, write

PAIRS = (("dot-correct", "dot-nll"), ("product-correct", "product-nll"),
         ("product-correct", "dot-correct"))
EVENTS = ("both_miss", "gained", "lost", "common_hit")
BINS = torch.tensor([.001, .01, .1], dtype=torch.float64)
DOSES = (.1, .25, .5)
BATCH = 8


def vote_mass(net, x, geometry):
    raw = x["tokens"].long()
    truth = raw[:, -(x["query"].shape[1]):]
    values = raw[:, None, 1:-1].expand(-1, truth.shape[-1], -1)
    _, indices, votes = net(x["query"].float(), x["key"].float(), *geometry)
    hits = values.gather(-1, indices) == truth[..., None]
    available = ((values == truth[..., None]) & (geometry[0] | geometry[1])).any(-1)
    return dict(mass=(hits * votes).sum(-1), hit=hits.any(-1), eligible=available & ~x["lex_hit"],
                score=target_read(x["body"].exp(), x["lexical"].exp(), GATE, votes,
                                  values.gather(-1, indices), truth).log())


def decompose(body_lp, lexical_lp, treated, control):
    body, lexical = body_lp.double().exp(), lexical_lp.double().exp()
    assert torch.equal(treated["eligible"], control["eligible"])
    zero = (1 - GATE) * lexical + GATE * (1 - CAP) * body
    dose = GATE * CAP
    mass_t, mass_c = (v["mass"].double() for v in (treated, control))
    hit_t, hit_c = (v["hit"] for v in (treated, control))
    predicted_t, predicted_c = zero + dose * mass_t, zero + dose * mass_c
    actual = predicted_t.log() - predicted_c.log()
    replay = treated["score"].double() - control["score"].double()
    torch.testing.assert_close(actual, replay, rtol=0, atol=1e-5)
    support = torch.stack([torch.log1p(dose * v * hit_t / zero) -
                           torch.log1p(dose * v * hit_c / zero) for v in DOSES])
    baseline = lexical.log()
    positive_t = predicted_t > lexical
    positive_c = predicted_c > lexical
    above_threshold = mass_t > (lexical - (1 - CAP) * body) / CAP
    torch.testing.assert_close((predicted_t - lexical) / GATE,
                               (mass_t - (lexical - (1 - CAP) * body) / CAP) * CAP,
                               rtol=0, atol=1e-14)
    mask = hit_t.long() + 2 * hit_c.long()
    torch.testing.assert_close(actual[mask == 0], torch.zeros_like(actual[mask == 0]), rtol=0, atol=0)
    bad = (positive_t != above_threshold) & ((predicted_t - lexical).abs() > 1e-15)
    assert not bool(bad.any())
    breakdown = dict(actual=actual, archived_gain=replay, body=body_lp.double(), lexical=lexical_lp.double(),
                     receiver=zero.log(), mass_t=mass_t, mass_c=mass_c,
                     treat_over_copy=predicted_t.log() - baseline,
                     control_over_copy=predicted_c.log() - baseline,
                     profitable_treatment=positive_t, profitable_control=positive_c)
    for value, effect in zip(DOSES, support, strict=True):
        breakdown[f"support_{value}"] = effect
        breakdown[f"vote_{value}"] = actual - effect
    return mask, torch.bucketize(zero.contiguous(), BINS.to(zero.device)), breakdown


def collect(out, groups, treated, control, x):
    event, stratum, metrics = decompose(x["body"], x["lexical"], treated, control)
    eligible = treated["eligible"]
    mask = ((4 * eligible.long() + event) * 4 + stratum).cpu().numpy()
    data = torch.stack([value.double() for value in metrics.values()], dim=1).cpu().numpy()
    for batch_index, group in enumerate(groups):
        labels = mask[batch_index]
        counts = np.bincount(labels, minlength=32)
        totals = {name: np.bincount(labels, weights=values, minlength=32)
                  for name, values in zip(metrics, data[batch_index], strict=True)}
        for index, count in enumerate(counts):
            if not count:
                continue
            subset, event_id = divmod(index // 4, 4)
            key = f"{'eligible' if subset else 'other'}/{EVENTS[event_id]}/{index % 4}"
            row = out[group][key]
            row["n"] += int(count)
            for name in totals:
                row[name] += totals[name][index]


def heads(root, seal, width, device):
    loaded = {}
    for arm in sorted(set(sum(PAIRS, ()))):
        for seed in SEEDS:
            pair = f"{arm}-{seed}"
            f = root / "fits" / pair
            step = seal["selections"][pair]
            assert sha(f / "RECEIPT.json") == step["receipt"]
            path = f / f"step-{step['step']}.pt"
            assert sha(path) == step["checkpoint"]
            model = AddressHead(width, arm.startswith("product")).to(device).eval()
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            loaded[pair] = model
    return loaded


def pair_key(treatment, control, seed):
    return f"{treatment} vs {control}/{seed}"


@torch.inference_mode()
def evaluate_validation(root):
    full = read(root / "FIT_SEAL.json")
    chosen = np.random.default_rng(781763).permutation(384)[:32]
    bank = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(float))))
    for seed in SEEDS:
        x, _, receipt = load(root / "features", "validation", seed, "cpu")
        assert receipt["sha256"] == full["inputs"]["validation"]
        masks = FitInputs(x)
        chosen_x = {k: v[chosen] for k, v in x.items()}
        net = heads(root, full, x["query"].shape[-1], "cpu")
        arms = {a: vote_mass(net[f"{a}-{seed}"], chosen_x, (masks.near,masks.far))
                for a in set(sum(PAIRS,()))}
        for t,c in PAIRS:
            collect(bank[pair_key(t,c,seed)], list(map(str,chosen)), arms[t], arms[c], chosen_x)
    for pair, groups in bank.items():
        cells = [v for g in groups.values() for v in g.values()]
        assert sum(v["n"] for v in cells) == len(chosen) * 128
        for v in DOSES:
            assert abs(sum(c["actual"]-c[f"support_{v}"]-c[f"vote_{v}"] for c in cells)) < 1e-10
        print(pair, "NLL gain (nats/token)", round(sum(v["actual"] for v in cells)/(len(chosen)*128),7))


@torch.inference_mode()
def evaluate(prior, previous, learned, root, role):
    # Imported here so the CPU verification uses only the pinned feature cache.
    from capture_inputs import batch
    from capture_complement import archived_copy
    from learn_capture import load_model

    sealpath = root / "FIT_SEAL.json"
    seal = read(sealpath)
    a, b = root / "held_tape", root / "held_bank"
    assert sha(a / "receipt.json") == seal["inputs"]["holdout"]
    assert sha(b / "receipt.json") == seal["inputs"]["held_bank"]
    source, address = a / f"{role}.npz", b / f"{role}.npy"
    reference = root / "held_scores" / f"{role}.json"
    archived = read(reference)
    assert archived["seal"] == sha(sealpath) and sha(source) == archived["tape"]
    assert sha(address) == archived["bank"]
    with np.load(source, allow_pickle=False) as data:
        raw, groups = data["tokens"], data["hosts"]
    bank = np.load(address, mmap_mode="r")
    body, checkpoint = load_model(prior)
    assert checkpoint == archived["checkpoint"]
    gate_basis, adaptive = archived_copy(prior, previous, learned)
    qualified = read(root / "QUALIFIED.json")
    assert sha(learned / "basis.npz") == qualified["basis"]
    with np.load(learned / "basis.npz", allow_pickle=False) as data:
        basis = torch.as_tensor(data["pca"], device="cuda")
    net = heads(root, seal, basis.shape[-1], "cuda")
    result = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(float))))
    for i in range(0, len(raw), BATCH):
        tokens = raw[i:i+BATCH]
        x = batch(body, basis, gate_basis, adaptive, tokens, bank[i:i+BATCH])
        x["tokens"] = torch.as_tensor(tokens.astype(np.int64), device="cuda")
        x["body"] = x["short_lp"]
        masks = FitInputs(x)
        for seed in SEEDS:
            x["lexical"] = x[f"lexical_{seed}"]
            previous_scores = {arm: vote_mass(net[f"{arm}-{seed}"], x, (masks.near, masks.far))
                               for arm in sorted(set(sum(PAIRS, ())))}
            for treatment,control in PAIRS:
                key = pair_key(treatment, control, seed)
                collect(result[key], groups[i:i+BATCH], previous_scores[treatment],
                        previous_scores[control], x)
    for treatment,control in PAIRS:
        for seed in SEEDS:
            values = result[pair_key(treatment,control,seed)]
            assert len(values) == archived["groups"]
            for g, strata in values.items():
                tx = archived["rows"][f"{treatment}-{seed}"][g]
                cx = archived["rows"][f"{control}-{seed}"][g]
                assert sum(r["n"] for r in strata.values()) == tx["targets"] == cx["targets"]
                compare = sum(r["archived_gain"] for r in strata.values())
                assert abs(compare - (cx["nll"] - tx["nll"])) <= 2e-6 * tx["targets"]
    out = root / "vote_replay"
    out.mkdir(exist_ok=True)
    path = out / f"{role}.json"
    assert not path.exists()
    write(path, dict(seal=sha(sealpath), archived=sha(reference), role=role, code=sha(Path(__file__)),
                     targets=archived["targets"], groups=archived["groups"], comparisons=result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("role", choices=("validation","web","policy"))
    for name in ("prior","previous","learned"):
        p.add_argument(f"--{name}", type=Path)
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    if args.role == "validation":
        torch.set_num_threads(4)
        evaluate_validation(args.root)
    else:
        evaluate(args.prior,args.previous,args.learned,args.root,args.role)
