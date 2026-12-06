"""Seal matched address-objective fits and score the previously opened panels."""
import argparse
from pathlib import Path

import numpy as np
import torch

from complement_model import Decoder, target_loss
from joint_train import AGES, BATCH
from prepare import TARGETS, WINDOW, sha_file
from score_joint import ROLES, intervene, signature
from train import SEEDS, inputs, read, write

ARMS = ("dot", "positive", "sham")
STEP = str(AGES[-1])
COLUMNS = ("targets", "loss", "body_loss", "lexical_loss", "gate", "shortlist_hit",
           "eligible_lexical_miss", "recovered_eligible_miss", "miss_loss", "miss_lexical_loss",
           "transport_targets", "transport_loss_increase")


def checkpoint(root, seed, arm):
    folder = root / ("runs" if arm == "dot" else "auxiliary/runs")
    return folder / f"{seed}-{arm}-{STEP}.pt"


def signature_aux(root, prior):
    primary_path = root / "SEALED.json"
    primary = read(primary_path)
    assert primary == signature(root, prior)
    protocols = {name: sha_file(root / "auxiliary" / name) for name in
                 ("PROTOCOL.md", "SCORING.md", "train_address.py", "score_address.py")}
    fits = {}
    for seed in SEEDS:
        reference = read(root / "runs" / f"{seed}-dot.json")
        for arm in ARMS:
            key = f"{seed}-{arm}"
            cp = checkpoint(root, seed, arm)
            digest = sha_file(cp)
            if arm == "dot":
                assert digest == reference["ages"][STEP]["sha256"]
                fits[key] = dict(checkpoint=digest, receipt=primary["fits"][key])
                continue
            receipt = cp.with_name(f"{key}.json")
            report = read(receipt)
            at = report["stages"][STEP]
            assert report["initial"] == reference["initial"]
            assert report["schedule"] == reference["exposure_sha256"]
            assert report["protocol"] == protocols["PROTOCOL.md"]
            assert report["seed"] == seed and report["arm"] == arm
            assert at["hash"] == digest and at["exposures"] == int(STEP) * BATCH * TARGETS
            taught, overlap, labels = at["aux_counts"]
            assert taught > 0 and labels >= taught and 0 < overlap <= labels
            assert (overlap == labels) == (arm == "positive")
            fits[key] = dict(checkpoint=digest, receipt=sha_file(receipt))
        pos, sham = [read(checkpoint(root, seed, arm).with_name(f"{seed}-{arm}.json"))
                     for arm in ("positive", "sham")]
        assert pos["stages"][STEP]["aux_counts"][::2] == sham["stages"][STEP]["aux_counts"][::2]
    return dict(parent=sha_file(primary_path), protocol=protocols, fits=fits, age=STEP)


@torch.inference_mode()
def aggregate(model, source):
    raw, banks, groups = source
    out = {}
    for i in range(0, len(raw), BATCH):
        tokens = raw[i:i+BATCH].long()
        y = tokens[:, -TARGETS:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lp, info = model(tokens, banks[i:i+BATCH].long())
            loss, base, lexical, _ = target_loss(lp, info, y)
        short = (info["new"] == y[..., None]).any(-1)
        old = ((info["old"] == y[..., None]) & info["valid"]).any(-1)
        loc = torch.arange(1, WINDOW - 1, device=tokens.device)
        target = torch.arange(WINDOW - TARGETS, WINDOW, device=tokens.device)
        prior = ((tokens[:, None, 1:-1] == y[..., None]) & (loc < target[:, None])).any(-1)
        miss = prior & ~old
        edited, effect = intervene(info, lp, y)
        stats = torch.stack((torch.ones_like(loss), loss, base, lexical, info["gate"], short,
                             miss, miss & short, loss * miss, lexical * miss, edited, effect), -1)
        for name, values in zip(groups[i:i+BATCH], stats.double().sum(1).cpu().numpy(), strict=True):
            out.setdefault(str(name), np.zeros(len(COLUMNS)))[:] += values
    return {name: row.tolist() for name, row in sorted(out.items())}


def score(root, prior, seed, arm, seal):
    cp = checkpoint(root, seed, arm)
    assert sha_file(cp) == read(seal)["fits"][f"{seed}-{arm}"]["checkpoint"]
    device = torch.device("cuda")
    net = Decoder("dot", seed).to(device).eval()
    net.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True))
    out = {}
    take = np.random.default_rng(771221)
    for role in ("validation", *ROLES):
        prefix = "" if role in ("test", "validation") else "transfer_"
        source = inputs(prior / (prefix + "tape"), prior / (prefix + "bank"), role, device)
        if role == "validation":
            selected = take.permutation(len(source[0]))[:192]
            source = tuple(a[selected] for a in source)
        out[role] = aggregate(net, source)
    folder = root / "auxiliary" / "opened"
    folder.mkdir(exist_ok=True)
    write(folder / f"{seed}-{arm}.json", dict(seed=seed, arm=arm, age=STEP,
          seal=sha_file(seal), columns=COLUMNS, roles=out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("mode", choices=("seal", "score"))
    parser.add_argument("seed", type=int, choices=SEEDS, nargs="?")
    parser.add_argument("arm", choices=ARMS, nargs="?")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    path = args.root / "auxiliary" / "SEALED.json"
    record = signature_aux(args.root, args.prior)
    if args.mode == "seal":
        assert not path.exists()
        write(path, record)
    else:
        assert read(path) == record
        score(args.root, args.prior, args.seed, args.arm, path)
