"""Verify aggregate-only experiment receipts and summarize paired outcomes."""
from argparse import ArgumentParser
import gzip
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

SEEDS = (881431, 881449, 881461)
REGIMES = ("historical", "anchor", "iid_full")
ARCH = ("dot", "kam", "live_qk")
OBJECTIVES = ("answer", "pointer")
AGES = ("0", "64", "256", "1024", "4096")
PANELS = {
    "64": ("fdaea9f198d8c7068c5ee1ffab2c1500c4501640bbb6fd49c6484227f10f262e", 2048),
    "96": ("b3e09b743dd1a5057a707e1307387c240dcf86ad97de4f91c5c8e573c7dd4778", 2048),
    "9x128": ("4ef7c85cda76aca03ad1ae9b4c1f4c066988a67aaf87213602d85bf7de4d395c", 4608),
    "unbalanced": ("dee4aeab34cde3bd91276895c04100bd1297f961675181d937ca5306c04a7a64", 2560),
}
BASE = ("accuracy", "both", "both_wrong", "pointer_top1", "slot_top1", "answer_loss",
        "gold_mass", "sham_mass", "pointer_nll", "literal_answer")
CAUSAL = ("edit_margin", "edit_pointer_mass", "forced_gold_acc", "forced_sham_acc",
          "forced_gold_both", "forced_sham_both", "forced_margin")


def open_receipts(root):
    if root.is_file():
        return json.loads(gzip.decompress(root.read_bytes()))
    return {
        str(s): {r: {k: json.loads((root / str(s) / r / f"{k}.safe.json").read_text())
                     for k in ("fit", "held", "orbit")} for r in REGIMES}
        for s in SEEDS
    }


def validate(data):
    assert set(data) == set(map(str, SEEDS))
    all_orbits = set()
    layouts = set()
    for s in SEEDS:
        design = data[str(s)]
        assert set(design) == set(REGIMES)
        fits = [cell["fit"] for cell in design.values()]
        assert len({fit["layout_sha256"] for fit in fits}) == 1
        layouts.add(fits[0]["layout_sha256"])
        assert len({fit["original_sha256"] for fit in fits}) == 1
        assert len({fit["dev_sha256"] for fit in fits}) == 1
        assert len({fit["train_sha256"] for fit in fits}) == 3
        assert design["historical"]["fit"]["original_sha256"] == design["historical"]["fit"]["train_sha256"]
        for arm in ARCH:
            assert len({fit["arms"][arm][mode]["init_sha256"] for fit in fits for mode in OBJECTIVES}) == 1
        for r, cell in design.items():
            fit, held, orbit = (cell[k] for k in ("fit", "held", "orbit"))
            assert len({fit["arms"][a][m]["init_sha256"] for a in ARCH[1:] for m in OBJECTIVES}) == 1
            assert (fit["steps"], fit["targets"]) == (4096, 262144)
            census = fit["audit"]
            assert census["payload_label_totals"] == [131072, 131072]
            assert census["scheduled_layouts"] == {"historical": 0, "anchor": 16384, "iid_full": 131072}[r]
            assert sum(census["assignment_counts"]) == 131072
            if r == "iid_full":
                assert census["assignment_counts"] == [8192] * 16
            assert held["panels"] == {k: v[0] for k, v in PANELS.items()}
            assert held["pairs"] == {k: v[1] for k, v in PANELS.items()}
            all_orbits.add(orbit["sha256"])
            assert orbit["pairs"] == 2048
            for name, blob in cell.items():
                assert set(blob["arms"]) == set(ARCH)
                for arm, axes in blob["arms"].items():
                    assert set(axes) == set(OBJECTIVES)
                    for mode, row in axes.items():
                        if name == "fit":
                            assert row["parameters"] > 0 and row["optimizer_seconds"] > 0
                            row = row["dev"]
                        assert set(row) == set(AGES)
                        if name == "held":
                            for age, views in row.items():
                                assert set(views) == set(PANELS)
                                for panel, scores in views.items():
                                    assert set(BASE) <= set(scores)
                                    causal = age in ("256", "4096") and panel in ("64", "unbalanced")
                                    assert causal == (set(CAUSAL) <= set(scores))
                                    assert all(isfinite(scores[k]) for k in BASE + (CAUSAL if causal else ()))
                                    assert len(scores["head_gold_mass"]) == 4
                                    assert abs(2 * scores["accuracy"] - 1 - scores["both"] + scores["both_wrong"]) < 1e-9
                        if name == "orbit":
                            for measures in row.values():
                                for layer in measures["slot_matrix"]:
                                    assert len(layer) == 4
                                    assert all(len(q) == 4 and abs(sum(q) - 1) < 2e-6 for q in layer)
                                for layer, record in zip(measures["head_role_mass"], measures["head_record_mass"], strict=True):
                                    assert len(layer) == len(record) == 4
                                    assert all(abs(sum(x) - y) < 2e-6 for x, y in zip(layer, record, strict=True))
    assert len(all_orbits) == 1 and len(layouts) == 3


def interval(vals):
    center = mean(vals)
    span = 4.302652729911275 * stdev(vals) / len(vals)**0.5
    return {"mean": center, "low": center - span, "high": center + span, "paired_seeds": vals}


def held_metric(data, arm, regime, objective, field, panel, age="4096"):
    return [data[str(s)][regime]["held"]["arms"][arm][objective][age][panel][field] for s in SEEDS]


def summarize(data):
    rows = {}
    for a in ARCH:
        for r in REGIMES:
            for m in OBJECTIVES:
                prefix = f"{a}/{r}/{m}"
                rows[prefix] = {}
                for p in PANELS:
                    keys = BASE + (CAUSAL if p in ("64", "unbalanced") else ())
                    rows[prefix][p] = {k: interval(held_metric(data, a, r, m, k, p)) for k in keys}
    tests = {
        "dot_iid_minus_historical_answer": (("dot", "iid_full", "answer"), ("dot", "historical", "answer")),
        "dot_anchor_minus_historical_answer": (("dot", "anchor", "answer"), ("dot", "historical", "answer")),
    }
    for r in REGIMES:
        for a in ARCH:
            tests[f"{a}_{r}_pointer_minus_answer"] = ((a, r, "pointer"), (a, r, "answer"))
        for m in OBJECTIVES:
            tests[f"{r}_{m}_silu_minus_identity"] = (("live_qk", r, m), ("kam", r, m))
    contrasts = {
        label: {p: {key: interval([a - b for a, b in zip(
            held_metric(data, *after, key, p), held_metric(data, *before, key, p), strict=True)])
                    for key in ("accuracy", "both", "both_wrong", "answer_loss", "pointer_top1", "slot_top1",
                                "gold_mass", "literal_answer")}
                for p in PANELS}
        for label, (after, before) in tests.items()
    }
    return {"seed_order": SEEDS, "held_panels": PANELS, "endpoints": rows, "paired_contrasts": contrasts}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("summary", type=Path)
    p.add_argument("--archive", type=Path)
    a = p.parse_args()
    data = open_receipts(a.input)
    validate(data)
    if a.archive:
        a.archive.write_bytes(gzip.compress((json.dumps(data, sort_keys=True, allow_nan=False) + "\n").encode(), mtime=0))
    a.summary.write_text(json.dumps(summarize(data), sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
