"""Fit and audit two independent readers on the same revision histories."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import ARMS, make, pack, revise
from source import AGES, FIT, SEEDS, cohort, draw, edits, fixture, masks, oracle


BATCH = 80


def digest(values):
    return sha256(b"".join(np.ascontiguousarray(v).tobytes() for v in values)).hexdigest()


def model_digest(model):
    return digest([v.detach().cpu().numpy() for v in model.state_dict().values()])


def serial(path, data):
    path.write_text(json.dumps(data, sort_keys=True, allow_nan=False) + "\n")


def fit(seed, root, device):
    home = root / str(seed)
    home.mkdir(exist_ok=False)
    data = draw((912831, seed), BATCH * AGES[-1], 24, FIT)
    x = pack(data, device)
    y = torch.as_tensor(data["target"], dtype=torch.float32, device=device)
    results = {}
    for arm in ARMS:
        model = make(arm, seed, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.006, weight_decay=.003)
        initial = model_digest(model)
        stamps = {}
        latest = None
        for step in range(AGES[-1] + 1):
            if step in AGES:
                file = home / f"{arm}-{step}.pt"
                torch.save({"step": step, "weights": model.state_dict()}, file)
                stamps[step] = {"checkpoint_sha256": sha256(file.read_bytes()).hexdigest(), "latest_loss": latest}
            if step == AGES[-1]:
                break
            batch = slice(step * BATCH, (step + 1) * BATCH)
            forecast = model(tuple(v[batch] for v in x))
            risk = F.binary_cross_entropy(forecast, y[batch])
            optimizer.zero_grad(set_to_none=True)
            risk.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if step + 1 in AGES:
                latest = float(risk.detach().cpu())
        assert latest is not None and np.isfinite(latest)
        results[arm] = {"initial": initial, "params": sum(v.numel() for v in model.parameters()), "ages": stamps}
    assert results["signed"]["initial"] == results["gru"]["initial"]
    serial(home / "fit.safe.json",
           {"seed": seed, "targets": y.numel(), "history_sha256": digest(data.values()), "arms": results})


def expected(y, p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def controls(p, levels):
    h = p["hazard"]
    src = p["source"]
    badge = np.take_along_axis(p["badges"], src, axis=1)
    lo, hi = levels
    pri = lo + (hi - lo) * (.5 + .3 * badge)
    fixed = np.full_like(pri, .5 * (lo + hi))
    out = {}
    for mode, certainty in (("badge_only", pri), ("fixed_trust", fixed)):
        carry = np.full(len(h), .5)
        seq = []
        for r, y in zip(certainty.T, p["report"].T, strict=True):
            f = np.where(y, r, 1 - r)
            good = carry * f
            carry = h + (1 - 2 * h) * good / (good + (1 - carry) * (1 - f))
            seq.append(carry)
        out[mode] = np.stack(seq, 1)
    return out


def scores(q, prediction, data, selectors, trust=None, oracle_trust=None):
    oracle_loss = expected(q, q)
    gap = expected(q, prediction) - oracle_loss
    sample = expected(data["target"], prediction)
    roles = {}
    for key, mask in selectors.items():
        totals = mask.sum(1)
        loss = np.where(mask, gap, 0).sum(1)
        record = {"n": int(totals.sum()), "regret": float(loss.sum() / totals.sum()),
                  "sampled_nll": float(sample[mask].mean()), "oracle_nll": float(oracle_loss[mask].mean())}
        if key == "all":
            record["row_gap"] = loss.tolist()
            record["row_n"] = totals.tolist()
        if trust is not None:
            s = data["source"][..., None]
            learned = np.take_along_axis(trust, s, 2)[..., 0][mask]
            exact = np.take_along_axis(oracle_trust, s, 2)[..., 0][mask]
            record["trust_mae_to_marginal"] = float(np.abs(learned - exact).mean())
        roles[key] = record
    return roles


def summarize_edit(m, p, t, sign):
    delta = (p[:, t:t+5] - m[:, t:t+5]) * sign[:, None]
    return {"response": delta.mean(0).tolist(), "wrong_sign": float((delta[:, 0] < 0).mean())}


def trace_examples(t, sign, oracle_view, model_view, indices):
    rows = []
    for ii in indices:
        rows.append({"case": int(ii), "report_direction": int(sign[ii]),
                     "oracle_forecast": [v[0][ii, t-4:t+5].tolist() for v in oracle_view],
                     "model_forecast": [v[ii, t-4:t+5].tolist() for v in model_view]})
    return rows


@torch.inference_mode()
def held(seed, root, device):
    home = root / str(seed)
    f = home / "fit.safe.json"
    pin = json.loads(f.read_bytes())
    assert pin["seed"] == seed and pin["targets"] == 1474560
    parts = {}
    refs = {}
    for name in ("seen", "crossed", "shifted"):
        data, levels = cohort(name)
        q, t_ref = oracle(data, levels)
        select = masks(data, levels)
        assert min(int(x.sum()) for x in select.values()) >= 256
        parts[name] = (data, pack(data, device), q, t_ref, select)
        comparisons = {**controls(data, levels), "privileged": oracle(data, levels, privileged=True)[0]}
        # A privileged reference can have lower sampled loss. The observable-oracle expected score is
        # computed under a different conditional law, so report only its sampled loss here.
        refs[name] = {k: scores(q, v, data, select) for k, v in comparisons.items() if k != "privileged"}
        refs[name]["privileged_sampled"] = {k: float(expected(data["target"], comparisons["privileged"])[m].mean())
                                              for k,m in select.items()}
    low, high, when, sign = edits()
    oracle_views = (oracle(low), oracle(high))
    old_x = pack(low, device)
    new_x = pack(high, device)
    example_ix = (0, int(np.flatnonzero((low["badges"][np.arange(len(sign)), low["source"][:, when]]) == 1)[0]))
    inds = torch.arange(len(sign), device=device)
    s = old_x[2][:, when]
    actual_report = old_x[3][:, when]
    current_h = old_x[-1]
    output = {}
    for arm, record in pin["arms"].items():
        model = make(arm, seed, device)
        model.eval()
        checkpoints = {}
        for z_str, stamp in record["ages"].items():
            age = int(z_str)
            path = home / f"{arm}-{age}.pt"
            assert sha256(path.read_bytes()).hexdigest() == stamp["checkpoint_sha256"]
            weights = torch.load(path, map_location=device, weights_only=True)
            assert weights["step"] == age
            model.load_state_dict(weights["weights"])
            results = {}
            for name, (original, data, q, t_ref, selector) in parts.items():
                if arm == "signed":
                    pred, coeff, _ = model(data, trace=True)
                    trust = torch.sigmoid(coeff).cpu().numpy()
                else:
                    pred, trust = model(data), None
                results[name] = scores(q, pred.cpu().numpy(), original, selector, trust, t_ref)
            e = {}
            if arm == "signed":
                old, a, old_prior = model(old_x, trace=True)
                new, b, new_prior = model(new_x, trace=True)
                torch.testing.assert_close(old_prior[:, when], new_prior[:, when], rtol=0, atol=3e-7)
                prior = old_prior[:, when]
                odds_low, odds_high = a[inds, when, s], b[inds, when, s]
                undo = revise(prior, odds_low * actual_report, current_h)
                restore = revise(prior, odds_high * actual_report, current_h)
                torch.testing.assert_close(undo, old[:, when], rtol=0, atol=3e-7)
                torch.testing.assert_close(restore, new[:, when], rtol=0, atol=3e-7)
                sham = a[:, when].clone()
                sham[inds, 1 - s] = b[inds, when, 1 - s]
                substitute_other = revise(prior, sham[inds, s] * actual_report, current_h)
                assert torch.equal(substitute_other, undo)
                e = {"audit_trust_change": float((odds_high.sigmoid() - odds_low.sigmoid()).mean().cpu()),
                     "audit_trust_sham": float((torch.sigmoid(b[inds, when, 1 - s]) - torch.sigmoid(a[inds, when, 1 - s])).mean().cpu()),
                     "route_restore": float(((restore - undo).cpu().numpy() * sign).mean()),
                     "route_remove": float(((undo - restore).cpu().numpy() * sign).mean()),
                     "route_wrong_source": 0.}
                e["examples_trust"] = [[torch.sigmoid(w[ex, when-4:when+5, s[ex]]).cpu().tolist()
                                        for w in (a, b)] for ex in example_ix]
            else:
                old, new = model(old_x), model(new_x)
            pair = (old.cpu().numpy(), new.cpu().numpy())
            e.update(summarize_edit(*pair, when, sign))
            e["trace_examples"] = trace_examples(when, sign, oracle_views, pair, example_ix)
            checkpoints[age] = {"held": results, "edit": e}
        output[arm] = checkpoints
    exact_o = summarize_edit(oracle_views[0][0], oracle_views[1][0], when, sign)
    ix = np.arange(len(sign))
    exact_o["audit_trust_change"] = float((oracle_views[1][1][ix, when, low["source"][:, when]] -
                                           oracle_views[0][1][ix, when, low["source"][:, when]]).mean())
    exact_o["trace_trust"] = [[r[1][ex, when-4:when+5, low["source"][ex, when]].tolist()
                                for r in oracle_views] for ex in example_ix]
    serial(home / "held.safe.json",
           {"seed": seed, "fit_sha256": sha256(f.read_bytes()).hexdigest(), "results": output, "controls": refs,
            "panel_sha256": {k: digest(v[0].values()) for k, v in parts.items()}, "edit_oracle": exact_o})


def check(device):
    fixture()
    p, _ = cohort("crossed")
    x = pack(p, device)
    with torch.inference_mode():
        a, b = [make(k, SEEDS[0], device) for k in ARMS]
        assert model_digest(a) == model_digest(b)
        assert torch.equal(a(x), b(x)) and (a(x) == .5).all()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fixture", "fit", "held"))
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", choices=SEEDS, type=int)
    parser.add_argument("--cpu", action="store_true")
    a = parser.parse_args()
    device = torch.device("cpu" if a.cpu else "cuda")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.mode == "fixture":
        check(device)
    else:
        (fit if a.mode == "fit" else held)(a.seed, a.root, device)
