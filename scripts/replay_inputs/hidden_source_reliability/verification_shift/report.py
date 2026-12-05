"""Check paired condition receipts and quantify the cost of corrupted audits."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev
import gzip
import json
import numpy as np


SEEDS = (661337, 661343, 661361, 661373, 661387)
ROLES = ("0.0", "0.15", "0.3", "0.5", "none")


def summarize(arr, rng):
    x = np.asarray(arr)
    by_seed = x.mean(1).tolist()
    m = mean(by_seed)
    half = 2.7764451052 * stdev(by_seed) / len(by_seed)**.5
    u = x.mean(0)
    draws = rng.integers(len(u), size=(10000, len(u)))
    return {"mean": m, "seed_95_interval": [m - half, m + half], "by_seed": by_seed,
            "fixed_seed_history_95_interval": np.quantile(u[draws].mean(1), [.025,.975]).tolist()}


def aggregate(data):
    values = data["results"]
    assert list(SEEDS) == [v["seed"] for v in values]
    assert len(set(v["panel_sha256"] for v in values)) == 1
    assert all(v["fit_sha256"] == k for v,k in zip(values, data["fit_sha256"], strict=True))
    assert all(set(v["results"]) == set(ROLES) for v in values)
    out = {}
    rng = np.random.default_rng(991941)
    for role in ROLES:
        r = [v["results"][role] for v in values]
        controls = {k:r[0][k] for k in ("oracle_misspecified_regret", "oracle_sampled", "oracle_expected")}
        assert all(all(v[k] == q for k,q in controls.items()) for v in r)
        actual = {}
        for arm in ("signed","gru"):
            x = np.asarray([v["arms"][arm]["history_regret"] for v in r])
            y = np.asarray([v["results"]["none"]["arms"][arm]["history_regret"] for v in values])
            assert x.shape == y.shape == (5,3072)
            actual[arm] = x
            controls[arm] = {"regret": summarize(x, rng), "difference_to_no_audit": summarize(x-y, rng),
                             "sampled_nll_by_seed": [v["arms"][arm]["sampled_nll"] for v in r]}
        controls["gru_minus_signed"] = summarize(actual["gru"] - actual["signed"], rng)
        out[role] = controls
    assert out["0.0"]["oracle_misspecified_regret"] < 1e-14
    assert abs(out["0.5"]["oracle_expected"] - out["none"]["oracle_expected"]) < 1e-12
    return {"roles": out, "panel_sha256": values[0]["panel_sha256"]}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("receipts", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--fit", type=Path)
    cli.add_argument("--archive", type=Path)
    q = cli.parse_args()
    if q.receipts.is_file():
        result = json.loads(gzip.decompress(q.receipts.read_bytes()))
    else:
        result = {"results": [json.loads((q.receipts / f"{s}.safe.json").read_bytes()) for s in SEEDS],
                  "fit_sha256": [sha256((q.fit / str(s) / "fit.safe.json").read_bytes()).hexdigest() for s in SEEDS]}
    q.output.write_text(json.dumps(aggregate(result), sort_keys=True, allow_nan=False) + "\n")
    if q.archive:
        q.archive.write_bytes(gzip.compress((json.dumps(result, sort_keys=True, allow_nan=False) + "\n").encode(), mtime=0))
