"""Verify sealed paired results and report seed and held-history uncertainty."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev
import gzip
import json
import numpy as np

from source import AGES, SEEDS


ARMS = ("signed", "gru")
PANELS = ("seen", "crossed", "shifted")
STRATA = ("all", "hidden", "disputed", "revision")


def read(path):
    return json.loads(path.read_bytes())


def load(path):
    if path.is_file():
        return json.loads(gzip.decompress(path.read_bytes()))
    return [{"fit": read(path / str(s) / "fit.safe.json"), "held": read(path / str(s) / "held.safe.json"),
             "sealed_sha256": sha256((path / str(s) / "fit.safe.json").read_bytes()).hexdigest()} for s in SEEDS]


def verify(items):
    assert [x["fit"]["seed"] for x in items] == [x["held"]["seed"] for x in items] == list(SEEDS)
    assert len({x["fit"]["history_sha256"] for x in items}) == len(SEEDS)
    common = items[0]["held"]["panel_sha256"]
    assert set(common) == set(PANELS) and len(set(common.values())) == len(PANELS)
    assert not {x["fit"]["history_sha256"] for x in items} & set(common.values())
    for x in items:
        f, h = x["fit"], x["held"]
        assert x["sealed_sha256"] == h["fit_sha256"] and h["panel_sha256"] == common
        assert h["controls"] == items[0]["held"]["controls"]
        assert h["edit_oracle"] == items[0]["held"]["edit_oracle"]
        assert f["targets"] == 1474560 and set(f["arms"]) == set(h["results"]) == set(ARMS)
        assert f["arms"]["signed"]["initial"] == f["arms"]["gru"]["initial"]
        for a in ARMS:
            assert f["arms"][a]["params"] == 474
            assert set(f["arms"][a]["ages"]) == set(h["results"][a]) == set(map(str, AGES))
            for z, v in h["results"][a].items():
                for p, y in v["held"].items():
                    assert set(y) == set(STRATA) and set(v["held"]) == set(PANELS)
                    exact = items[0]["held"]["controls"][p]["badge_only"]
                    assert all(y[k]["n"] == exact[k]["n"] for k in STRATA)
                    assert len(y["all"]["row_gap"]) == len(y["all"]["row_n"]) == 2592
                    assert abs(sum(y["all"]["row_gap"]) / y["all"]["n"] - y["all"]["regret"]) < 1e-12
                    if z == "0":
                        assert y["all"]["regret"] == h["results"]["gru"]["0"]["held"][p]["all"]["regret"]
                e = v["edit"]
                if a == "signed":
                    assert e["route_wrong_source"] == 0
                    assert abs(e["response"][0] - e["route_restore"]) < 5e-7
                    assert abs(e["response"][0] + e["route_remove"]) < 5e-7


def pair(x):
    v = list(x)
    m = mean(v)
    t = 2.7764451052 * stdev(v) / len(v)**.5
    return {"mean": m, "seed_95_interval": [m - t, m + t], "by_seed": v}


def aggregate(items):
    tracks = {}
    held = [x["held"] for x in items]
    for a in ARMS:
        ages = {}
        for z in map(str, AGES):
            fits = [h["results"][a][z] for h in held]
            forecast = {}
            for p in PANELS:
                forecast[p] = {}
                for s in STRATA:
                    raw = [r["held"][p][s] for r in fits]
                    cols = ("regret", "sampled_nll", "trust_mae_to_marginal") if a == "signed" else ("regret", "sampled_nll")
                    forecast[p][s] = {"n": raw[0]["n"], **{k: pair(v[k] for v in raw) for k in cols}}
            r = [f["edit"] for f in fits]
            e = {"response": [pair(v["response"][t] for v in r) for t in range(5)], "wrong_sign": pair(v["wrong_sign"] for v in r)}
            if a == "signed":
                for name in ("audit_trust_change", "audit_trust_sham", "route_restore", "route_remove", "route_wrong_source"):
                    e[name] = pair(v[name] for v in r)
                e["examples_trust"] = np.asarray([v["examples_trust"] for v in r]).mean(0).tolist()
            e["example_forecast"] = np.asarray([[x["model_forecast"] for x in v["trace_examples"]] for v in r]).mean(0).tolist()
            ages[z] = {"held": forecast, "edit": e}
        tracks[a] = ages
    final = {}
    rng = np.random.default_rng(96417)
    for p in PANELS:
        cases = {}
        for s in STRATA:
            a, b = ([h["results"][k]["768"]["held"][p][s] for h in held] for k in ("signed", "gru"))
            rec = pair(y["regret"] - x["regret"] for x,y in zip(a,b, strict=True))
            if s == "all":
                deltas = np.asarray([np.asarray(y["row_gap"]) - x["row_gap"] for x,y in zip(a,b, strict=True)]).mean(0)
                n = np.asarray(a[0]["row_n"])
                ix = rng.integers(len(n), size=(10000, len(n)))
                rec["fixed_seed_history_95_interval"] = np.quantile(deltas[ix].sum(1) / n[ix].sum(1), [.025, .975]).tolist()
            cases[s] = rec
        final[p] = cases
    primary = final["crossed"]["all"]
    passes = primary["mean"] >= .005 and primary["seed_95_interval"][0] > 0 and min(primary["by_seed"]) > 0
    controls = {p:{k: ({s: v[s]["regret"] for s in STRATA} if k != "privileged_sampled" else v)
                   for k,v in rs.items()} for p,rs in held[0]["controls"].items()}
    return {"tracks": tracks, "paired_gru_minus_signed": final, "primary_pass": passes,
            "controls": controls, "exact_edit": held[0]["edit_oracle"], "panel_sha256": held[0]["panel_sha256"]}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--archive", type=Path)
    a = cli.parse_args()
    r = load(a.input)
    verify(r)
    a.output.write_text(json.dumps(aggregate(r), sort_keys=True, allow_nan=False) + "\n")
    if a.archive:
        a.archive.write_bytes(gzip.compress((json.dumps(r, sort_keys=True, allow_nan=False) + "\n").encode(), mtime=0))
