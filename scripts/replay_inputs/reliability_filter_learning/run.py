"""Checkpoint matched reliability gates and evaluate independent trajectories."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from panels import AGES, CROSSED, FIT, SEEDS, SHIFT, SHIFT_HAZARDS, SHIFT_PROFILES
from panels import draw, fixture, predict_oracle, select_contradictions


ARMS = ("product", "additive", "gru")
BATCH = 96


def pack(panel, device):
    h = torch.as_tensor(panel["h"], dtype=torch.float32, device=device)
    r = torch.as_tensor(panel["r"], dtype=torch.float32, device=device).logit()
    s = torch.as_tensor(panel["y"] * 2. - 1., dtype=torch.float32, device=device)
    return s, r, torch.logit(2 * h)


class FilterHead(nn.Module):
    def __init__(self, factored):
        super().__init__()
        self.factored = factored
        self.hazard = nn.Parameter(torch.tensor([-1., 0.]))
        self.emission = nn.Parameter(torch.zeros(5))

    def forward(self, x, intervention="native"):
        s, r, h = x
        a = self.hazard
        carry = 1. - torch.sigmoid(a[0] + a[1] * h)
        x1 = r * (s if self.factored else torch.ones_like(s))
        emission = torch.stack((torch.ones_like(s), s, x1, x1 * r, x1 * r * r), dim=-1)
        if intervention == "drop":
            coeff = self.emission * self.emission.new_tensor([1, 1, 0, 0, 0])
        elif intervention == "only":
            coeff = self.emission * self.emission.new_tensor([0, 0, 1, 1, 1])
        else:
            coeff = self.emission
        impulse = emission @ coeff
        state = torch.full_like(h, .5)
        results = []
        for evidence in impulse.unbind(1):
            posterior = .5 + carry * (state - .5)
            # The first observation has a uniform predictive prior.
            state = torch.sigmoid(torch.logit(posterior, eps=1e-7) + evidence)
            results.append(.5 + carry * (state - .5))
        return torch.stack(results, 1)


class GRUHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.GRU(3, 1, batch_first=True)
        self.read = nn.Linear(1, 1)
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)

    def forward(self, x):
        s, r, h = x
        y, _ = self.hidden(torch.stack((s, r, h[:, None].expand_as(s)), dim=-1))
        return torch.sigmoid(self.read(y)[..., 0])


def make(arm, seed, device):
    torch.manual_seed(seed)
    return (GRUHead() if arm == "gru" else FilterHead(arm == "product")).to(device)


def expected(y, p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def forget(panel, weight):
    y = panel["y"] * 2. - 1.
    r = panel["r"]
    h = panel["h"][:, None]
    score = y * (np.log(r) - np.log1p(-r))
    state = np.zeros(len(h))
    report = []
    for impulse in score.T:
        state = weight * state + impulse
        report.append(state.copy())
    return h + (1 - 2 * h) / (1 + np.exp(-np.stack(report, 1)))


def metric(q, p, y, cell):
    e = expected(q, p)
    oracle = expected(q, q)
    loss = e - oracle
    return {"expected_nll": float(e.mean()), "regret": float(loss.mean()),
            "sampled_nll": float(expected(y, p).mean()),
            "by_history_regret": loss.mean(1).tolist(),
            "by_cell": {f"{i},{j}": float(loss[(cell[:, 0] == i) & (cell[:, 1] == j)].mean())
                        for i, j in sorted(set(map(tuple, cell)))},
            "mean_abs_posterior_error": float(np.abs(p - q).mean())}


def fit(seed, root, device):
    destination = root / str(seed)
    destination.mkdir(exist_ok=False)
    p = draw((91357, seed), AGES[-1] * BATCH, 24, FIT)
    x = pack(p, device)
    y = torch.as_tensor(p["z"], dtype=torch.float32, device=device)
    public = {"seed": seed, "train_steps": AGES[-1], "rows": len(y), "targets": y.numel(),
              "train_sha256": sha256(b"".join(p[k].tobytes() for k in ("h", "r", "y", "z", "cell"))).hexdigest(),
              "arms": {}}
    for name in ARMS:
        model = make(name, seed, device)
        opt = torch.optim.AdamW(model.parameters(), lr=.012, weight_decay=0.)
        trace = []
        files = []
        for step in range(AGES[-1] + 1):
            if step in AGES:
                cp = destination / f"{name}-{step}.pt"
                torch.save({"step": step, "state": model.state_dict()}, cp)
                files.append({"step": step, "sha256": sha256(cp.read_bytes()).hexdigest(),
                              "latest_batch_nll": trace[-1] if trace else None})
            if step == AGES[-1]:
                break
            use = slice(step * BATCH, (step + 1) * BATCH)
            pred = model(tuple(a[use] for a in x))
            risk = F.binary_cross_entropy(pred, y[use])
            opt.zero_grad(set_to_none=True)
            risk.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            opt.step()
            if step + 1 in AGES:
                trace.append(float(risk.detach().cpu()))
        public["arms"][name] = {"parameters": sum(v.numel() for v in model.parameters()), "trajectory": files}
    (destination / "fit.safe.json").write_text(json.dumps(public, sort_keys=True, allow_nan=False) + "\n")


def test_panels():
    return {"seen": draw((670519, 1), 1728, 24, FIT),
            "crossed": draw((670519, 2), 1728, 24, CROSSED),
            "shifted": draw((670519, 3), 1728, 48, SHIFT, SHIFT_HAZARDS, SHIFT_PROFILES)}


def edit_report(a, b, t, sign):
    sites = np.asarray(t)[:, None] + np.arange(5)[None, :]
    ix = np.arange(len(sites))[:, None]
    diff = (b[ix, sites] - a[ix, sites]) * sign[:, None]
    return {"mean_response_by_lag": diff.mean(0).tolist(),
            "opposite_fraction_at_edit": float((diff[:, 0] < 0).mean()),
            "by_history_at_edit": diff[:, 0].tolist()}


def geometry(model, device):
    # Same past report repeated at several confidence levels, then one contrary report.
    hazard = np.repeat([.04, .10, .16], 33 * 19)
    prior_r = np.tile(np.repeat(np.linspace(.5, .98, 33), 19), 3)
    new_r = np.tile(np.linspace(.5, .98, 19), 3 * 33)
    r = np.tile(prior_r[:, None], (1, 9))
    r[:, -1] = new_r
    y = np.ones_like(r)
    y[:, -1] = 0
    p = {"h": hazard, "r": r, "y": y}
    exact = predict_oracle(p)
    pred = model(pack(p, device)).cpu().numpy()
    return {"prior_oracle": exact[:, -2].reshape(3, 33, 19)[:, :, 0].tolist(),
            "new_reliability": np.linspace(.5, .98, 19).tolist(),
            "next_oracle": exact[:, -1].reshape(3, 33, 19).tolist(),
            "next_fitted": pred[:, -1].reshape(3, 33, 19).tolist()}


@torch.inference_mode()
def held(seed, root, device):
    home = root / str(seed)
    fit_receipt = home / "fit.safe.json"
    pins = json.loads(fit_receipt.read_text())
    assert pins["seed"] == seed and pins["targets"] == AGES[-1] * BATCH * 24
    tests = test_panels()
    exact = {k: predict_oracle(v) for k, v in tests.items()}
    group = {k: pack(v, device) for k, v in tests.items()}
    neutral, strong, site, sign = select_contradictions()
    pair = pack(neutral, device), pack(strong, device)
    edit_oracle = edit_report(predict_oracle(neutral), predict_oracle(strong), site, sign)
    dev = draw((670519, 10), 1728, 24, FIT)
    dev_oracle = predict_oracle(dev)
    options = (0., .15, .3, .45, .6, .75, .9, .97)
    chosen = min(options, key=lambda w: expected(dev_oracle, forget(dev, w)).mean())
    control = {str(w): {k: metric(exact[k], forget(v, w), v["z"], v["cell"]) for k, v in tests.items()}
               for w in sorted({0., chosen})}
    result = {}
    for name, entry in pins["arms"].items():
        model = make(name, seed, device)
        stages = {}
        for stage in entry["trajectory"]:
            z = stage["step"]
            saved = home / f"{name}-{z}.pt"
            assert sha256(saved.read_bytes()).hexdigest() == stage["sha256"]
            weights = torch.load(saved, weights_only=True, map_location=device)
            assert weights["step"] == z
            model.load_state_dict(weights["state"])
            row = {}
            modes = ("native",) if name == "gru" else ("native", "drop", "only")
            for key in modes:
                def apply(x):
                    return (model(x) if name == "gru" else model(x, key)).cpu().numpy()
                values = {k: metric(exact[k], apply(group[k]), tests[k]["z"], tests[k]["cell"]) for k in tests
                          if key == "native" or k == "crossed"}
                row[key] = {"panels": values, "edit": edit_report(apply(pair[0]), apply(pair[1]), site, sign)}
            if z in (0, 64, AGES[-1]):
                row["geometry"] = geometry(model, device)
            stages[z] = row
        result[name] = stages
    digests = {k: sha256(b"".join(v[a].tobytes() for a in ("h", "r", "y", "z", "cell"))).hexdigest()
               for k, v in tests.items()}
    public = {"seed": seed, "fit_sha256": sha256(fit_receipt.read_bytes()).hexdigest(),
              "panel_sha256": digests, "results": result, "control": control, "selected_forgetting": chosen, "oracle_edit": edit_oracle}
    (home / "held.safe.json").write_text(json.dumps(public, sort_keys=True, allow_nan=False) + "\n")


def smoke(device):
    fixture()
    panel = draw((601315, 7), 18, 24, FIT)
    q = predict_oracle(panel)
    m = make("product", SEEDS[0], device)
    x = pack(panel, device)
    with torch.no_grad():
        for name in ARMS:
            np.testing.assert_array_equal(make(name, SEEDS[0], device)(x).cpu().numpy(), np.full_like(q, .5))
        m.hazard.copy_(m.hazard.new_tensor([0., 1.]))
        m.emission[2] = 1
        np.testing.assert_allclose(m(x).cpu().numpy(), q, rtol=0, atol=6e-7)
        assert len(list(m.parameters())) == len(list(make("additive", SEEDS[0], device).parameters()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("fixture", "fit", "held"))
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cpu" if args.cpu else "cuda")
    if args.role == "fixture":
        smoke(device)
    elif args.role == "fit":
        fit(args.seed, args.root, device)
    else:
        held(args.seed, args.root, device)
