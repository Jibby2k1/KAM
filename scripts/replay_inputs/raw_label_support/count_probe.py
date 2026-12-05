"""Read the frozen models with exact count-only and count-preserving controls."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import raw_labels as raw
from label_balance import all_panels
from panel import A, WIDTH, digest, make, verify
from raw_base import atomic_json


@torch.inference_mode()
def score(net, view, device):
    data = raw.tensors(view, device)
    observed = {}
    probabilities = []
    for x, y, gold, _, slots in zip(*(part.split(256) for part in data), strict=True):
        at = torch.arange(len(x), device=device)
        logits, pointer, _ = raw.model_call(net, x, device)
        log_p = F.log_softmax(logits.double(), -1)
        pointer = pointer.double()
        model = log_p[:, 1].exp().double()
        probabilities.append(model.cpu())
        signs = (x[at[:, None], slots] - A).double()
        positive = signs.mean(-1)
        true_p = torch.where(y == 1, positive, 1 - positive)
        assert (true_p > 0).all()
        is_unequal = positive != .5
        result = {
            "accuracy": logits.argmax(-1) == y,
            "answer_nll": -log_p[at, y],
            "count_nll": -true_p.log(),
            "brier_to_count": (model - positive).square(),
            "majority_disagree": ((model > .5) != (positive > .5))[is_unequal],
            "value_token_nll": -pointer[at[:, None], slots].logsumexp(-1),
            "position_nll": -pointer[at, gold],
        }
        result["among_values_nll"] = result["position_nll"] - result["value_token_nll"]

        opposite = (signs != y[:, None])
        both_exist = opposite.any(-1)
        other = slots[at, opposite.long().argmax(-1)]
        x_swap = x.clone()
        valid = at[both_exist]
        g, s = gold[both_exist], other[both_exist]
        x_swap[valid, g], x_swap[valid, s] = x[valid, s], x[valid, g]
        assert torch.equal(x_swap[:, -32:], x[:, -32:])
        assert torch.equal(x_swap[at[:, None], slots].sum(-1), x[at[:, None], slots].sum(-1))
        assert torch.equal(x_swap[valid, g] - A, 1 - y[valid])
        if len(valid):
            after, _, _ = raw.model_call(net, x_swap[both_exist], device)
            before = logits[both_exist]
            truth = y[both_exist]
            advantage = (2 * truth - 1) * ((before[:, 1] - before[:, 0]) - (after[:, 1] - after[:, 0]))
            result.update({
                "swap_signed_response": advantage,
                "swap_native_and_changed_correct": (before.argmax(-1) == truth) & (after.argmax(-1) == 1 - truth),
            })
        for k, v in result.items():
            observed.setdefault(k, []).append(v.cpu())
    values = {k: float(v.double().mean()) for k, parts in observed.items() if len(v := torch.cat(parts))}
    assert abs(values["position_nll"] - values["among_values_nll"] - values["value_token_nll"]) < 1e-8
    words = view[0]
    assignments = words.shape[1] // 4
    # The panel lists the same assignment for consecutive queries by striding over assignment index.
    fixed = words.reshape(len(words), 4, assignments, 2, -1)[..., :-4]
    assert np.array_equal(fixed, np.broadcast_to(fixed[:, :1], fixed.shape))
    grouped = torch.cat(probabilities).reshape(len(words), 4, assignments, 2)
    values["within_table_query_rms"] = grouped.var(dim=1, unbiased=False).mean().sqrt().item()
    return values


def main(root, seed, short):
    device = torch.device("cpu" if short else "cuda")
    seeds = raw.SEEDS
    assert seed in seeds
    age_list = (0, 2, 4) if short else raw.AGES
    home = root / str(seed) / "iid_full"
    source = json.loads((home / "fit.safe.json").read_text())
    checker = make(np.random.default_rng(812787), 13 if short else 512, WIDTH, "test", True)
    verify(checker, "test")
    panels = {"64": checker, "unbalanced": all_panels(13 if short else 128)["unbalanced"]}
    report = {}
    for arm in raw.ARCH:
        report[arm] = {}
        for mode in raw.OBJECTIVES:
            net = raw.build(seed, arm).to(device).eval()
            trace = {}
            for age in age_list:
                ck = torch.load(home / f"{arm}-{mode}-{age}.pt", weights_only=True, map_location="cpu")
                assert (ck["seed"], ck["arm"], ck["mode"], ck["step"], ck["train_sha256"]) == (
                    seed, arm, mode, age, source["train_sha256"])
                net.load_state_dict(ck["weights"])
                trace[age] = {k: score(net, v, device) for k, v in panels.items()}
            report[arm][mode] = trace
    atomic_json(home / "count.safe.json", {"panels": {k: digest(v) for k, v in panels.items()}, "arms": report})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int, choices=raw.SEEDS)
    p.add_argument("--short", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    kernel = torch.nn.attention.SDPBackend
    with torch.nn.attention.sdpa_kernel(kernel.MATH if args.short else kernel.FLASH_ATTENTION):
        main(args.root, args.seed, args.short)
