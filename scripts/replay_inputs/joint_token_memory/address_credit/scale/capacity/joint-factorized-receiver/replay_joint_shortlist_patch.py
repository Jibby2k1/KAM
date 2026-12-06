"""Move realized shortlist IDs and votes between frozen matched decoders."""
import argparse
from pathlib import Path

import numpy as np
import torch

from fit_address import read, sha, write
from joint_factor_receiver import JointFactorReceiver
from train_joint_factor import ARMS, BATCH, SEEDS, STEPS, TARGETS, WIDTHS, inputs, origin


def patch(recipient, donor):
    for key in ("old", "valid"):
        torch.testing.assert_close(recipient[key], donor[key], rtol=0, atol=0)
    return {**recipient, "new": donor["new"], "new_w": donor["new_w"]}


def difference_by_hit(factorized, mixture, f_hit, m_hit):
    """Return per-window counts and signed losses for the four disjoint cases."""
    delta = factorized.double().log() - mixture.double().log()
    categories = (f_hit & ~m_hit, ~f_hit & m_hit, f_hit & m_hit, ~f_hit & ~m_hit)
    counts = torch.stack([mask.sum(-1) for mask in categories], -1)
    terms = torch.stack([(delta * mask).sum(-1) for mask in categories], -1)
    assert bool((counts.sum(-1) == delta.size(-1)).all())
    torch.testing.assert_close(terms.sum(-1), delta.sum(-1), atol=1e-10, rtol=0)
    return counts.cpu().numpy(), terms.cpu().numpy()


@torch.inference_mode()
def replay(parent, root, width, seed):
    device = torch.device("cuda")
    seal_path = root / "JOINT_TRAIN_SEAL.json"
    joint = read(seal_path)
    assert joint["protocol"] == sha(root / "JOINT_FACTOR_PROTOCOL.md")
    models = {}
    training = {}
    for name in ARMS:
        net, old_seal, old_state = origin(parent, width, seed, device, training=True)
        key = f"{width}-{seed}-{name}"
        folder = root / "joint_train" / key
        receipt = folder / "receipt.json"
        assert joint["runs"][key]["origin"] == sha(old_state)
        assert joint["runs"][key]["receipt"] == sha(receipt)
        models[name] = (net.eval(), JointFactorReceiver(name).to(device).eval(), folder)
        training[name] = read(receipt)
    capacity = parent / "capacity_scale"
    tape, bank = capacity / "tape", capacity / "bank"
    fixed = read(old_seal)
    assert sha(tape / "receipt.json") == fixed["tape"] and sha(bank / "receipt.json") == fixed["bank"]
    x, b, *_ = inputs(tape, bank, "validation", device)
    take = np.random.default_rng(970447).permutation(len(x))[:256]
    assert len(take) == 256
    x, b = x[take], b[take]
    output = {}
    for step in (STEPS[0], STEPS[-1]):
        for arm, (net, receiver, folder) in models.items():
            checkpoint = folder / f"step-{step}.pt"
            assert sha(checkpoint) == training[arm]["checkpoints"][str(step)]["sha256"]
            state = torch.load(checkpoint, weights_only=True, map_location="cpu")
            net.load_state_dict(state["decoder"])
            receiver.load_state_dict(state["receiver"])
        sums = {body: {receiver: {donor: 0. for donor in ARMS}
                       for receiver in ARMS} for body in ARMS}
        cases = {body: {receiver: [] for receiver in ARMS} for body in ARMS}
        for i in range(0, len(x), BATCH):
            tok, addr = x[i:i+BATCH].long(), b[i:i+BATCH].long()
            truth = tok[:, -TARGETS:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                values = {name: net(tok, addr) for name, (net, _, _) in models.items()}
                hits = {name: (cache["new"] == truth[..., None]).any(-1)
                        for name, (_, cache) in values.items()}
                for body, (lp, cache) in values.items():
                    patched = {name: patch(cache, donor) for name, (_, donor) in values.items()}
                    for receiver, (_, head, _) in models.items():
                        probs = {name: head(lp, p, truth)[0] for name, p in patched.items()}
                        if i == 0:
                            torch.testing.assert_close(head(lp, cache, truth)[0], probs[body],
                                                       atol=0, rtol=0)
                        assert all(bool(torch.isfinite(p).all() and (p > 0).all())
                                   for p in probs.values())
                        if step == 0:
                            torch.testing.assert_close(*probs.values(), atol=3e-6, rtol=0)
                        for donor, p in probs.items():
                            sums[body][receiver][donor] += float(-p.double().log().sum())
                        counts, terms = difference_by_hit(*(probs[a] for a in ARMS),
                                                          *(hits[a] for a in ARMS))
                        cases[body][receiver].extend(np.c_[counts, terms].tolist())
        n = len(x) * TARGETS
        for body in ARMS:
            for receiver in ARMS:
                gain = sums[body][receiver]["mixture"] - sums[body][receiver]["factorized"]
                np.testing.assert_allclose(gain, np.array(cases[body][receiver])[:, 4:].sum(),
                                           atol=1e-8, rtol=0)
                sums[body][receiver] = {donor: v/n for donor, v in sums[body][receiver].items()}
            np.testing.assert_allclose(sums[body][body][body],
                                       training[body]["checkpoints"][str(step)]["nll"],
                                       atol=3e-6, rtol=0)
        output[str(step)] = dict(nll=sums, paired_windows=cases)
    return dict(width=width, seed=seed, targets=len(x)*TARGETS, seal=sha(seal_path),
                code=sha(Path(__file__)), source="archival-validation", stages=output,
                cases=["factorized_only", "mixture_only", "both_hit", "both_miss"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("width", type=int, choices=WIDTHS)
    p.add_argument("seed", type=int, choices=SEEDS)
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    out = args.root / "joint_shortlist_patch"
    out.mkdir(exist_ok=True)
    dest = out / f"{args.width}-{args.seed}.json"
    assert not dest.exists()
    write(dest, replay(args.parent, args.root, args.width, args.seed))
