"""Reduce opened fixed-receiver diagnostics with paired group-and-seed uncertainty."""
import argparse
from pathlib import Path

import numpy as np

from fit_address import SEEDS, read, sha, write

EVENTS = ("both_miss", "gained", "lost", "common_hit")
PAIRS = ("dot-correct vs dot-nll", "product-correct vs product-nll",
         "product-correct vs dot-correct")
STATISTICS = ("n", "actual", "archived_gain", "receiver", "mass_t", "mass_c",
              "treat_over_copy", "control_over_copy", "profitable_treatment", "profitable_control",
              "support_0.1", "support_0.25", "support_0.5", "vote_0.1", "vote_0.25", "vote_0.5")
BOOTSTRAP = 10000


def summarize(data, archived):
    source = data["comparisons"]
    rng = np.random.default_rng(183171)
    aggregate = {}
    for pair in PAIRS:
        samples = [source[f"{pair}/{s}"] for s in SEEDS]
        groups = sorted(samples[0])
        assert len(groups) == data["groups"] and all(set(x) == set(groups) for x in samples)
        treat, control = pair.split(" vs ")
        tensor = np.zeros((len(groups), len(SEEDS), 2, 4, 4, len(STATISTICS)))
        for seed_index, seed in enumerate(SEEDS):
            t = archived["rows"][f"{treat}-{seed}"]
            c = archived["rows"][f"{control}-{seed}"]
            for group_index, group in enumerate(groups):
                for name, raw in samples[seed_index][group].items():
                    subset, event, band = name.split("/")
                    assert subset in ("other", "eligible")
                    tensor[group_index, seed_index, int(subset == "eligible"),
                           EVENTS.index(event), int(band)] = [raw[k] for k in STATISTICS]
                totals = tensor[group_index, seed_index].sum((0,1,2))
                assert totals[0] == t[group]["targets"] == c[group]["targets"]
                assert abs(totals[2] - (c[group]["nll"]-t[group]["nll"])) < 2e-6 * totals[0] + 1e-12
        p_window = tensor[:,:,:,:,:,0].sum((2,3,4))
        assert np.all(p_window == p_window[:, :1]) and np.all(p_window.sum(0) == data["targets"])
        group_draw = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)), BOOTSTRAP).astype(float)
        seed_draw = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1/len(SEEDS)), BOOTSTRAP).astype(float)
        count = group_draw @ p_window[:, 0] * len(SEEDS)

        def reduce(values):
            draws = (seed_draw * (group_draw @ values)).sum(-1) / count
            return dict(point=float(np.sum(values) / p_window.sum()),
                        interval=np.quantile(draws,[.025,.975]).tolist())

        def cell(values):
            sums = values.sum((0,1))
            n = sums[0]
            d = {name: reduce(values[:,:,index]) for index,name in enumerate(STATISTICS)
                 if name in ("actual","support_0.25","vote_0.25")}
            for name in STATISTICS:
                if name not in d:
                    point = float(sums[STATISTICS.index(name)] / p_window.sum())
                    d[name] = point
            d["counts_by_seed"] = values[:,:,0].sum(0).astype(int).tolist()
            d["conditional"] = {name: float(sums[STATISTICS.index(name)] / n) if n else None
                                for name in ("receiver","mass_t","mass_c","actual","profitable_treatment",
                                             "profitable_control")}
            return d

        np.testing.assert_allclose(tensor[...,STATISTICS.index("actual")],
                                   tensor[...,STATISTICS.index("support_0.25")] +
                                   tensor[...,STATISTICS.index("vote_0.25")],rtol=0,atol=1e-10)
        assert np.max(np.abs(tensor[:,:,:,0,:,STATISTICS.index("actual")])) == 0
        overall = cell(tensor.sum((2,3,4)))
        events = {event: cell(tensor[:,:,:,i,:,:].sum((2,3))) for i,event in enumerate(EVENTS)}
        slices = {subset:{event:{str(b): cell(tensor[:,:,s,i,b,:]) for b in range(4)}
                          for i,event in enumerate(EVENTS)} for s,subset in enumerate(("other","eligible"))}
        assert abs(overall["actual"]["point"] - sum(v["actual"]["point"] for v in events.values())) < 1e-12
        aggregate[pair] = dict(overall=overall,events=events,slices=slices)
    return aggregate


def run(root):
    seal = sha(root / "FIT_SEAL.json")
    out = {}
    for role in ("web", "policy"):
        source = root / "vote_replay" / f"{role}.json"
        original = root / "held_scores" / f"{role}.json"
        detail, archive = read(source), read(original)
        assert detail["seal"] == archive["seal"] == seal and detail["archived"] == sha(original)
        assert detail["role"] == archive["role"] == role
        assert detail["code"] == sha(root / "vote_replay.py")
        assert [detail[k] for k in ("targets","groups")] == [archive[k] for k in ("targets","groups")]
        out[role] = dict(replay=sha(source), prior=sha(original), targets=detail["targets"], groups=detail["groups"],
                         comparisons=summarize(detail,archive))
    write(root / "REPLAY_RESULTS.json",dict(seal=seal, code=sha(Path(__file__)), roles=out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
