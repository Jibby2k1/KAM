"""Cross trained decoders and receiver corrections on archived validation only."""
import argparse
from pathlib import Path

import numpy as np
import torch

from fit_address import read, sha, write
from joint_factor_receiver import JointFactorReceiver
from train_joint_factor import ARMS, BATCH, SEEDS, STEPS, TARGETS, WIDTHS, inputs, origin


@torch.inference_mode()
def replay(parent, root, width, seed):
    seal_path = root / "JOINT_TRAIN_SEAL.json"
    seal = read(seal_path)
    device = torch.device("cuda")
    net, old_seal, old_checkpoint = origin(parent, width, seed, device, training=True)
    fixed = read(old_seal)
    assert seal["protocol"] == sha(root / "JOINT_FACTOR_PROTOCOL.md")
    capacity = parent / "capacity_scale"
    tape, bank = capacity / "tape", capacity / "bank"
    assert sha(tape / "receipt.json") == fixed["tape"]
    assert sha(bank / "receipt.json") == fixed["bank"]
    x, b, *_ = inputs(tape, bank, "validation", device)
    take = np.random.default_rng(970447).permutation(len(x))[:256]
    x, b = x[take], b[take]
    assert len(x) == 256
    paths = {m: root / "joint_train" / f"{width}-{seed}-{m}" for m in ARMS}
    training = {}
    for arm, path in paths.items():
        key = f"{width}-{seed}-{arm}"
        assert seal["runs"][key]["origin"] == sha(old_checkpoint)
        assert seal["runs"][key]["receipt"] == sha(path / "receipt.json")
        training[arm] = read(path / "receipt.json")

    receivers = {arm: JointFactorReceiver(arm).to(device).eval() for arm in ARMS}
    rows = {}
    for step in STEPS:
        decoders = {}
        for arm, path in paths.items():
            file = path / f"step-{step}.pt"
            assert sha(file) == training[arm]["checkpoints"][str(step)]["sha256"]
            saved = torch.load(file, map_location="cpu", weights_only=True)
            receivers[arm].load_state_dict(saved["receiver"])
            decoders[arm] = saved["decoder"]

        losses = {}
        for body, weights in decoders.items():
            net.load_state_dict(weights)
            net.eval()
            names = ("neutral", *ARMS)
            sums = dict.fromkeys(names, 0.0)
            for i in range(0, len(x), BATCH):
                tokens, addresses = x[i:i+BATCH].long(), b[i:i+BATCH].long()
                truth = tokens[:, -TARGETS:]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logp, cache = net(tokens, addresses)
                    factorized, neutral_f = receivers["factorized"](logp, cache, truth)
                    mixture, neutral_m = receivers["mixture"](logp, cache, truth)
                torch.testing.assert_close(neutral_f, neutral_m, rtol=0, atol=0)
                for name, prob in zip(names, (neutral_f, factorized, mixture), strict=True):
                    assert bool(torch.isfinite(prob).all() and (prob > 0).all())
                    sums[name] += float(-prob.double().log().sum())
            losses[body] = {name: val / (len(x) * TARGETS) for name, val in sums.items()}
            original = training[body]["checkpoints"][str(step)]
            np.testing.assert_allclose(
                [losses[body][body], losses[body]["neutral"]],
                [original["nll"], original["global_uncorrected_nll"]],
                atol=3e-6, rtol=0,
            )
        f, m = (losses[arm] for arm in ARMS)
        effect_f = f["mixture"] - f["factorized"]
        effect_m = m["mixture"] - m["factorized"]
        if step == 0:
            np.testing.assert_allclose(list(f.values()) + list(m.values()), f["neutral"],
                                       atol=3e-6, rtol=0)
        rows[str(step)] = dict(losses=losses, factorized_advantage_on_factorized=effect_f,
                               factorized_advantage_on_mixture=effect_m,
                               interaction=effect_f-effect_m,
                               factorized_advantage_on_neutral=m["neutral"]-f["neutral"])
    return dict(width=width, seed=seed, seal=sha(seal_path), code=sha(Path(__file__)),
                source="archival-validation", targets=len(x) * TARGETS, checkpoints=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("width", type=int, choices=WIDTHS)
    p.add_argument("seed", type=int, choices=SEEDS)
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    out = args.root / "joint_crossover"
    out.mkdir(exist_ok=True)
    dest = out / f"{args.width}-{args.seed}.json"
    assert not dest.exists()
    write(dest, replay(args.parent, args.root, args.width, args.seed))
