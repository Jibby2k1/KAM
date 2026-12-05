"""Check receipts and aggregate the local binding experiment without model weights."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
from statistics import mean, stdev

SEEDS = (881431, 881449, 881461)
MODEL = ("dot", "kam", "live_qk")
TAPS = ("local", "delayed")
LOSS = ("answer", "pointer")
AGES = ("0", "64", "256", "1024", "4096")
PANELS = ("replay", "fresh_fit_role", "64", "fresh_64", "96", "unbalanced", "9x128")
MEASURES = ("accuracy", "both", "both_wrong", "pointer_top1", "gold_mass")


def load(path):
    if path.is_file():
        return json.loads(gzip.decompress(path.read_bytes()))
    return {str(s): {t: {k: json.loads((path / str(s) / t / f"{k}.safe.json").read_text())
                        for k in ("fit", "held")} for t in TAPS} for s in SEEDS}


def validate(data, baseline):
    for seed in map(str, SEEDS):
        arms = data[seed]
        previous = baseline[seed]["iid_full"]
        f1, f2 = [arms[t]["fit"] for t in TAPS]
        assert f1["train_sha256"] == f2["train_sha256"] == previous["fit"]["train_sha256"]
        assert f1["layout_sha256"] == f2["layout_sha256"] == previous["fit"]["layout_sha256"]
        assert f1["targets"] == f2["targets"] == 262144
        assert f1["audit"] == f2["audit"] == previous["fit"]["audit"]
        for tap in TAPS:
            held = arms[tap]["held"]
            assert set(held["panels"]) == set(PANELS)
            for k in ("64", "96", "unbalanced", "9x128"):
                assert held["panels"][k] == previous["held"]["panels"][k]
                assert held["pairs"][k] == previous["held"]["pairs"][k]
            for k in ("fresh_fit_role", "fresh_64", "replay"):
                assert held["pairs"][k] == 2048
            assert held["movement_panels"]["fixed"] == previous["orbit"]["sha256"]
            assert held["movement_panels"]["fresh"] != held["movement_panels"]["fixed"]
            for arm in MODEL:
                assert {f1["arms"][arm][l]["init_sha256"] for l in LOSS} == {
                    f2["arms"][arm][l]["init_sha256"] for l in LOSS}
                for l in LOSS:
                    expected = previous["fit"]["arms"][arm][l]["parameters"] + 2048
                    assert f1["arms"][arm][l]["parameters"] == f2["arms"][arm][l]["parameters"] == expected
                    trace = held["arms"][arm][l]
                    assert set(trace) == set(AGES)
                    for age in AGES:
                        for p in PANELS:
                            value = trace[age][p]
                            assert abs(2 * value["accuracy"] - 1 - value["both"] + value["both_wrong"]) < 1e-9
                        if age in ("0", "4096"):
                            for entry in trace[age]["movement"].values():
                                for layer in entry["slot_matrix"]:
                                    assert all(abs(sum(row) - 1) < 2e-6 for row in layer)
                    assert set(trace[AGES[-1]]["remove_mixer"]) == {"query", "query_sham", "gold", "sham"}
    for panel in PANELS[1:]:
        assert len({data[str(s)][t]["held"]["panels"][panel] for s in SEEDS for t in TAPS}) == 1
    assert len({data[str(s)][t]["held"]["movement_panels"]["fresh"] for s in SEEDS for t in TAPS}) == 1


def ci(vals):
    center = mean(vals)
    width = 4.302652729911275 * stdev(vals) / len(SEEDS)**.5
    return {"mean": center, "low": center - width, "high": center + width, "by_seed": vals}


def summary(data):
    detail = {f"{tap}/{arm}/{loss}": {
        panel: {key: ci([data[str(s)][tap]["held"]["arms"][arm][loss]["4096"][panel][key] for s in SEEDS])
                for key in MEASURES}
        for panel in PANELS
    } for tap in TAPS for arm in MODEL for loss in LOSS}
    contrasts = {f"{arm}/{loss}": {panel: {key: ci([
        data[str(s)]["local"]["held"]["arms"][arm][loss]["4096"][panel][key]
        - data[str(s)]["delayed"]["held"]["arms"][arm][loss]["4096"][panel][key] for s in SEEDS])
        for key in MEASURES} for panel in PANELS} for arm in MODEL for loss in LOSS}
    return {"endpoint": detail, "local_minus_delayed": contrasts, "seed_order": SEEDS}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("raw_baseline", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--archive", type=Path)
    a = parser.parse_args()
    data = load(a.receipts)
    validate(data, load(a.raw_baseline))
    a.summary.write_text(json.dumps(summary(data), sort_keys=True, allow_nan=False) + "\n")
    if a.archive:
        a.archive.write_bytes(gzip.compress((json.dumps(data, sort_keys=True, allow_nan=False) + "\n").encode(), mtime=0))
