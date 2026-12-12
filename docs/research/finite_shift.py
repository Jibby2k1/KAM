"""A post hoc sensitivity analysis of the frozen reader. No model fitting."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
PANEL = ROOT / "ARTICLE_CELLS.json"
TEST = ROOT / "MEMBERSHIP_CONFIRM_RESULTS.json"
SEEDS = (1101, 1102, 1103)
CONTROLS = ("combined", "spline14")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def extract(folder):
    """Build anonymous counts and paired loss differences from private GPU totals."""
    test = json.loads(TEST.read_text())
    runs = []
    for seed in SEEDS:
        f = folder / f"FRESH_{seed}.json"
        assert digest(f) == test["ids"][str(seed)]["result"]
        runs.append(json.loads(f.read_text())["scores"])
    counts = runs[0]["counts"]
    assert all(x["counts"] == counts for x in runs)
    fields = ("hit", "miss")
    cells = [counts[k] for k in fields]
    delta = {}
    for k in CONTROLS:
        delta[k] = [[[a-b for a, b in zip(r["losses"][j][k], r["losses"][j]["geometry"])]
                     for j in fields] for r in runs]
    # Sorting by counts makes the order independent of publication chronology.
    order = np.lexsort((cells[1], cells[0]))
    result = dict(parent=digest(TEST), seeds=SEEDS, axes=["seed", "hit or miss", "article"],
                  counts=np.array(cells)[:, order].tolist(),
                  total_gain_nats={k:np.array(v)[:, :, order].tolist() for k,v in delta.items()})
    PANEL.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def tilt(p, g, t):
    a = np.log(p) - t * g
    q = np.exp(a - a.max())
    return q / q.sum()


def kl(q, p):
    return float(q @ np.log(q / p))


def radius(p, g, split=None):
    """Minimum KL needed to reach zero, for positive means and mixed signs."""
    assert min(p) > 0 and abs(sum(p)-1) < 1e-12 and p @ g > 0
    if g.min() > 0:
        return dict(reachable=False, floor=float(g.min()))
    assert g.min() < 0
    lo, hi = 0., 1.
    while tilt(p, g, hi) @ g > 0:
        hi *= 2
    for _ in range(90):
        t = (lo+hi)*.5
        if tilt(p, g, t) @ g > 0:
            lo = t
        else:
            hi = t
    q = tilt(p, g, hi)
    assert abs(q @ g) < 1e-12 and q.min() > 0
    cost = kl(q, p)
    assert abs(cost + np.log(p @ np.exp(-hi*g))) < 1e-12
    # Verify the variational identity separately on two alternative laws.
    for r in (p, tilt(p, g, hi*1.75)):
        assert abs(kl(r, p)-kl(r, q)+hi*(r@g)-cost) < 1e-12
    result = dict(reachable=True, tilt=float(hi), kl_nats=cost, floor=float(g.min()))
    if split is not None:
        result["hit_rate"] = float(q[:split].sum())
    return result


def summarize(n, gains):
    hist = n / n.sum()
    by_article = gains.sum(axis=0) / n.sum(axis=0)
    by_outcome = gains.sum(axis=1) / n.sum(axis=1)
    mixed = radius(hist.sum(axis=0), by_article)
    assert not mixed["reachable"]
    by_hit = radius(hist.sum(axis=1), by_outcome, split=1)
    cut = -by_outcome[1] / (by_outcome[0]-by_outcome[1])
    assert abs(cut-by_hit["hit_rate"]) < 1e-12
    joint = radius(hist.ravel(), (gains/n).ravel(), split=n.shape[1])
    assert joint["kl_nats"] <= by_hit["kl_nats"]+1e-12
    return dict(mean=float(gains.sum()/n.sum()), article=mixed, hit_mix=by_hit, joint=joint,
                conditional_gain=by_outcome.tolist())


def analyze():
    table = json.loads(PANEL.read_text())
    test = json.loads(TEST.read_text())
    assert table["parent"] == digest(TEST) and tuple(table["seeds"]) == SEEDS
    n = np.array(table["counts"])
    assert n.shape == (2, 63) and n.min() > 0
    assert n.sum() == 86961 and n[0].sum() == 62941
    summary = dict(parent=digest(PANEL), hit_rate=float(n[0].sum()/n.sum()), results={})
    for k in CONTROLS:
        g = np.array(table["total_gain_nats"][k])
        assert g.shape == (3, 2, 63)
        s = {"pooled":summarize(n, g.mean(axis=0))}
        ref = test["primary"]["geometry_over"][k]
        assert abs(s["pooled"]["mean"] - ref["mean"]) < 1e-12
        for i, a in enumerate(SEEDS):
            s[str(a)] = summarize(n, g[i])
            assert abs(s[str(a)]["mean"]-ref["by_seed"][str(a)]) < 1e-12
        summary["results"][k] = s
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path, help="Optional private directory of original GPU totals")
    args = parser.parse_args()
    if args.extract is not None:
        extract(args.extract)
    print(json.dumps(analyze(), indent=2, allow_nan=False))
