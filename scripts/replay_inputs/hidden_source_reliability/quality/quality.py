"""Train and score matched readers given the audit-error probability."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from model import INPUTS, WIDTH, Reader, pack
from run import digest, expected, model_digest, serial
from source import CROSSED, FIT, SEEDS, draw, oracle
from stress import oracle_audit

ARMS = ("raw", "scaled", "gru")
AGES = (0, 32, 128, 320, 640)
LEVELS = (0., .15, .30, .50)
BATCH = 80


def instrument(data, error, u):
    return {**data, "outcome": np.where(u < np.asarray(error)[..., None],
                                       -data["outcome"], data["outcome"])}


def features(data, error, arm, device):
    a, r, source, sign, h = pack(data, device)
    rate = np.broadcast_to(error, (len(h),)).copy()
    attenuation = 1 - 2 * torch.as_tensor(rate, dtype=a.dtype, device=device)
    strength = attenuation[:, None, None].expand(-1, a.shape[1], 1)
    audit = a[:, :, :3] * strength if arm == "scaled" else a[:, :, :3]
    return torch.cat((audit, a[:, :, 3:], strength), 2), r, source, sign, h


def make(arm, seed, device):
    torch.manual_seed(seed)
    m = Reader(arm != "gru")
    m.encoder = nn.GRU(INPUTS + 1, WIDTH, batch_first=True)
    return m.to(device)


def fit(seed, root, device):
    place = root / str(seed)
    place.mkdir(exist_ok=False)
    n = AGES[-1] * BATCH
    base = draw((935309, 540203, seed), n, 24, FIT)
    rng = np.random.default_rng(np.random.SeedSequence((49816, seed)))
    error = rng.choice((0., .10, .25, .40), size=n)
    data = instrument(base, error, rng.random(base["outcome"].shape))
    y = torch.as_tensor(data["target"], dtype=torch.float32, device=device)
    results = {}
    for arm in ARMS:
        model = make(arm, seed, device)
        ini = model_digest(model)
        x = features(data, error, arm, device)
        opt = torch.optim.AdamW(model.parameters(), lr=.006, weight_decay=.003)
        stamps = {}
        for age in range(AGES[-1] + 1):
            if age in AGES:
                p = place / f"{arm}-{age}.pt"
                torch.save({"step": age, "weights": model.state_dict()}, p)
                stamps[age] = sha256(p.read_bytes()).hexdigest()
            if age == AGES[-1]:
                break
            idx = slice(age * BATCH, (age + 1) * BATCH)
            loss = F.binary_cross_entropy(model(tuple(a[idx] for a in x)), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        results[arm] = {"initial": ini, "params": sum(v.numel() for v in model.parameters()), "ages": stamps}
    assert len({v["initial"] for v in results.values()}) == 1
    serial(place / "fit.safe.json", {"seed": seed, "targets": y.numel(),
                                    "fit_sha256": digest([*data.values(), error]), "arms": results})


def panels():
    p = draw((935309, 552893), 2304, 28, CROSSED)
    noise = np.random.default_rng(741437).random(p["outcome"].shape)
    return [(z, instrument(p, z, noise)) for z in LEVELS]


@torch.inference_mode()
def held(seed, root, device):
    place = root / str(seed)
    f = place / "fit.safe.json"
    stamp = json.loads(f.read_bytes())
    data = panels()
    exact = {z: oracle_audit(p, z) for z, p in data}
    controls = {z: float((expected(exact[z], oracle(p)[0]) - expected(exact[z], exact[z])).mean())
                for z, p in data}
    out = {}
    for arm in ARMS:
        m = make(arm, seed, device).eval()
        track = {}
        for age in AGES:
            cp = place / f"{arm}-{age}.pt"
            assert sha256(cp.read_bytes()).hexdigest() == stamp["arms"][arm]["ages"][str(age)]
            state = torch.load(cp, weights_only=True, map_location=device)
            assert state["step"] == age
            m.load_state_dict(state["weights"])
            results = {}
            for rate, p in data:
                guess = m(features(p, rate, arm, device)).cpu().numpy()
                q = exact[rate]
                row = (expected(q, guess) - expected(q, q)).mean(1)
                dx = None
                if rate == .5:
                    empty = dict(p, outcome=np.zeros_like(p["outcome"]))
                    other = m(features(empty, rate, arm, device)).cpu().numpy()
                    dx = float(abs(guess - other).mean())
                    if arm == "scaled":
                        assert dx == 0
                results[rate] = {"row_regret": row.tolist(), "regret": float(row.mean()), "erase_delta": dx}
            track[age] = results
        out[arm] = track
    serial(place / "held.safe.json", {"seed": seed, "fit_receipt_sha256": sha256(f.read_bytes()).hexdigest(),
                                     "panel_sha256": digest(data[0][1].values()), "results": out,
                                     "misspecified_oracle": controls})


def fixture(device):
    data = panels()
    p = data[-1][1]
    empty = dict(p, outcome=np.zeros_like(p["outcome"]))
    np.testing.assert_allclose(oracle(empty)[0], oracle_audit(p, .5), atol=2e-14, rtol=0)
    x = features(p, .5, "scaled", device)
    y = features(empty, .5, "scaled", device)
    assert all(torch.equal(a,b) for a,b in zip(x, y, strict=True))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("fit", "held", "fixture"))
    cli.add_argument("root", type=Path)
    cli.add_argument("seed", type=int, choices=SEEDS)
    cli.add_argument("--cpu", action="store_true")
    a = cli.parse_args()
    d = torch.device("cpu" if a.cpu else "cuda")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.role == "fixture":
        fixture(d)
    else:
        (fit if a.role == "fit" else held)(a.seed, a.root, d)
