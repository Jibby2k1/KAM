"""Summarize matched inputs, full-pool address credit and causal consumption."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

NAMES = ("dot", "positive", "sham")
SEEDS = (220517, 220531, 220549)
ROLES = ("validation", "test", "book", "fr")


def read(path):
    return json.loads(path.read_text())


def contrasts(data, seed=623101):
    groups = data["positive"].shape[1]
    rng = np.random.default_rng(seed)
    sample = rng.multinomial(groups, np.full(groups, 1/groups), size=12000)
    runs = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1/len(SEEDS)), size=len(sample))
    one = data["positive"]
    out = {}
    for name in ("dot", "sham"):
        other = data[name]
        row = {}
        for endpoint, delta, denominator in (
            ("nll_gain", other[..., 1]-one[..., 1], one[..., 0]),
            ("recovery_gain", one[..., 7]-other[..., 7], one[..., 6]),
            ("miss_nll_gain", other[..., 8]-one[..., 8], one[..., 6]),
        ):
            assert np.all(denominator.sum(1) > 0)
            numerator, count = sample @ delta.T, sample @ denominator.T
            assert np.all(count > 0)
            row[endpoint] = dict(mean=float(delta.sum()/denominator.sum()),
                seeds=(delta.sum(1)/denominator.sum(1)).tolist(),
                group_ci=np.quantile(numerator.sum(1)/count.sum(1), [.025, .975]).tolist(),
                group_seed_ci=np.quantile((numerator*runs).sum(1)/(count*runs).sum(1), [.025,.975]).tolist())
        out[name] = row
    return out


def summarize(root):
    seal = root / "SEALED.json"
    stamp = hashlib.sha256(seal.read_bytes()).hexdigest()
    records = {}
    for name in NAMES:
        records[name] = []
        for seed in SEEDS:
            row = read(root / "opened" / f"{seed}-{name}.json")
            assert row["seed"] == seed and row["arm"] == name and row["seal"] == stamp
            assert row["age"] == "1024" and set(row["roles"]) == set(ROLES)
            records[name].append(row["roles"])
    output = {}
    for role in ROLES:
        groups = sorted(records["dot"][0][role])
        for items in records.values():
            assert all(set(a[role]) == set(groups) for a in items)
        data = {name: np.array([[row[role][g] for g in groups] for row in items])
                for name, items in records.items()}
        ref = data["dot"]
        assert all(np.array_equal(a[..., [0,6]], ref[..., [0,6]]) for a in data.values())
        total = {}
        for name, a in data.items():
            n, loss, body, lex, gate, hit, eligible, recovered, mloss, mlex, dose, effect = a.sum((0,1))
            assert 0 <= recovered <= eligible <= n and 0 <= dose <= n and effect >= 0
            total[name] = dict(nll=loss/n, ppl=np.exp(loss/n), cropped=body/n, lexical=lex/n,
                              gate=gate/n, cover=hit/n, recover=recovered/eligible,
                              miss_nll=mloss/eligible, miss_lexical_nll=mlex/eligible,
                              edited_targets=dose/len(SEEDS), edited_loss=(effect/dose if dose else None))
        output[role] = dict(groups=len(groups), targets=int(ref[0,:,0].sum()),
                            eligible=int(ref[0,:,6].sum()), arms=total, contrast=contrasts(data))
    dev = output["validation"]["contrast"]
    development_gate = all(r["recovery_gain"]["mean"] >= .02 and
                           r["recovery_gain"]["group_ci"][0] > 0 and
                           sum(v > 0 for v in r["recovery_gain"]["seeds"]) >= 2
                           for r in dev.values())
    diagnostic = [[r["nll_gain"]["mean"] for r in output[role]["contrast"].values()]
                  for role in ("book", "fr")]
    opened_guard = any(all(x > 0 for x in row) for row in diagnostic) and min(map(min, diagnostic)) >= -.002
    return dict(seal=stamp, panels=output, development_gate=development_gate,
                opened_guard=opened_guard, advance=development_gate and opened_guard)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps(summarize(a.root), sort_keys=True, indent=2, allow_nan=False)+"\n")
