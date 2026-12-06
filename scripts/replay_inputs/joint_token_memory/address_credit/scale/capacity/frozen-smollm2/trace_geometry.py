"""Measure causal score margins and representation drift on fixed validation inputs."""
import argparse
from pathlib import Path

import numpy as np
import torch

from address_head import AddressHead, NEAR_SLOTS, FAR_SLOTS
from fit_address import AGES, ARMS, SEEDS, FitInputs, load, read, sha, write

WINDOWS = 64
BATCH = 8


def score_metrics(net, initial, x, masks):
    t = x["tokens"].long()
    y = t[:, -x["query"].shape[1]:]
    near, far = masks
    legal = near | far
    hits = t[:, None, 1:-1] == y[..., None]
    eligible = (hits & legal).any(-1) & ~x["lex_hit"]
    score, _, _ = net(x["query"].float(), x["key"].float(), near, far)
    origin, _, _ = initial(x["query"].float(), x["key"].float(), near, far)
    margins = []
    for mask, capacity in zip(masks, (NEAR_SLOTS, FAR_SLOTS), strict=True):
        correct = score.masked_fill(~(mask & hits), -torch.inf).amax(-1)
        kth_wrong = score.masked_fill(~(mask & ~hits), -torch.inf).topk(capacity, dim=-1).values[..., -1]
        margins.append(correct - kth_wrong)
    margin = torch.maximum(*margins)
    finite = eligible & torch.isfinite(margin)
    rows = []
    for s in (score, origin):
        mean = (s * legal).sum(-1, keepdim=True) / legal.sum(-1, keepdim=True)
        rows.append(torch.nn.functional.normalize((s - mean) * legal, dim=-1))
    cosine = (rows[0] * rows[1]).sum(-1)
    return dict(eligible=int(eligible.sum()), finite_margin=int(finite.sum()),
                positive=int((eligible & (margin > 0)).sum()), ties=int((eligible & (margin == 0)).sum()),
                margins=margin[finite].cpu().numpy(), centered_cosine=float(cosine[eligible].double().sum()))


def singular_summary(weight):
    sig = torch.linalg.svdvals(weight.detach().cpu().double())
    probability = sig.square() / sig.square().sum()
    return dict(effective_rank=float(torch.exp(-torch.special.xlogy(probability, probability).sum())),
                singular_values=sig.tolist())


@torch.inference_mode()
def run(root, arm, seed, device):
    seal = root / "FIT_SEAL.json"
    sealed = read(seal)
    pair = f"{arm}-{seed}"
    winner = sealed["selections"][pair]
    directory = root / "fits" / pair
    receipt_path = directory / "RECEIPT.json"
    assert sha(receipt_path) == winner["receipt"]
    receipt = read(receipt_path)
    raw, _, reference = load(root / "features", "validation", seed, device)
    assert reference["sha256"] == sealed["inputs"]["validation"]
    subsample = np.random.default_rng(873551).permutation(len(raw["tokens"]))[:WINDOWS]
    source = FitInputs(raw)
    nonlinear = arm.startswith("product")
    initial = AddressHead(48, nonlinear).to(device).eval()
    curves = []
    for raw_row, age in zip(receipt["trajectory"], AGES, strict=True):
        path = directory / f"step-{age}.pt"
        assert raw_row["step"] == age and sha(path) == raw_row["sha256"]
        net = AddressHead(48, nonlinear).to(device).eval()
        net.load_state_dict(torch.load(path, weights_only=True, map_location=device))
        results = [score_metrics(net,initial,{k:v[ix] for k,v in raw.items()},(source.near,source.far))
                   for ix in np.array_split(subsample, WINDOWS // BATCH)]
        count = sum(v["eligible"] for v in results)
        margins = np.concatenate([v["margins"] for v in results])
        assert count and len(margins)
        curves.append(dict(step=age, full_validation_nll=raw_row["nll"],
                           full_validation_recovery=raw_row["recovered"] / raw_row["eligible"],
                           eligible=count, finite_margin=len(margins),
                           strict_topk_support=sum(v["positive"] for v in results) / count,
                           ties=sum(v["ties"] for v in results),
                           margin_quantiles=np.quantile(margins, [.1, .5, .9]).tolist(),
                           centered_score_cosine=sum(v["centered_cosine"] for v in results) / count,
                           query=singular_summary(net.query.weight), key=singular_summary(net.key.weight)))
    output = root / "geometry"
    output.mkdir(exist_ok=True)
    write(output / f"{pair}.json", dict(arm=arm, seed=seed, validation=reference["sha256"], seal=sha(seal),
                                       code=sha(Path(__file__)), windows=WINDOWS, points=curves))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    run(args.root, args.arm, args.seed, "cuda")
