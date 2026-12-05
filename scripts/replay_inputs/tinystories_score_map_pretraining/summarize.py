"""Summarize paired TinyStories receipts. Figure uses only aggregate measures."""
from argparse import ArgumentParser
import json
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEEDS = ("741211", "741223", "741239")
ARMS = ("dot", "kam_identity", "kam_silu", "gru")
AGES = ("0", "32", "128", "512", "1024")
LABELS = {"dot": "Widened dot", "kam_identity": "Identity KAM",
          "kam_silu": "SiLU KAM", "gru": "GRU"}
COLORS = dict(zip(ARMS, ("#3d597a", "#c17018", "#af3052", "#168274"), strict=True))


def interval(values):
    avg = mean(values)
    radius = 4.3026527299 * stdev(values) / math.sqrt(len(SEEDS))
    return {"paired_values": values, "mean": avg, "seed_t95": [avg-radius, avg+radius]}


def summarize(fits, held):
    assert tuple(fits) == tuple(held) == SEEDS
    assert len({row["test_sha256"] for row in held.values()}) == 1
    assert len({row["validation_sha256"] for row in fits.values()}) == 1
    assert len({row["train_sha256"] for row in fits.values()}) == 3
    assert all(row["targets"] == 131072 for row in held.values())
    assert all(row["targets_per_fit"] == 4194304 for row in fits.values())
    for seed in SEEDS:
        for arm in ARMS:
            assert set(fits[seed]["arms"][arm]["validation"]) == set(AGES)
            conditions = held[seed]["arms"][arm]
            expected = {"nll", "bits_per_byte", "prefix_swap"}
            if arm.startswith("kam"):
                expected |= {"gate_off_delta_nll", "final_gate_scales"}
                assert len(conditions["final_gate_scales"]) == 2
            assert set(conditions) == expected
            assert [v["target_lags"] for v in conditions["prefix_swap"]] == [
                [0, 15], [16, 31], [32, 47], [48, 63]]
            assert all(v["predictive_kl"] >= -1e-12 for v in conditions["prefix_swap"])
    data = {arm: [held[seed]["arms"][arm]["nll"] for seed in SEEDS] for arm in ARMS}
    contrasts = {f"{a}_minus_{b}": interval([x-y for x, y in zip(data[a], data[b], strict=True)])
                 for a, b in (("kam_silu", "kam_identity"), ("kam_silu", "dot"),
                              ("kam_identity", "dot"), ("gru", "dot"))}
    return {"held_nll": {arm: mean(data[arm]) for arm in ARMS}, "contrasts": contrasts,
            "gate_off": {arm: interval([held[s]["arms"][arm]["gate_off_delta_nll"] for s in SEEDS])
                         for arm in ("kam_identity", "kam_silu")},
            "swap_mean": {arm: {stat: [mean(held[s]["arms"][arm]["prefix_swap"][i][stat]
                                            for s in SEEDS) for i in range(4)]
                               for stat in ("delta_nll","predictive_kl")} for arm in ARMS}}


def draw(fits, summary, destination):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.1), facecolor="white", layout="constrained")
    loss, dims, drift, context = axes.flat
    for arm in ARMS:
        matrix = {key: np.array([[fits[s]["arms"][arm]["validation"][step][key]
                                   for step in AGES] for s in SEEDS])
                  for key in ("nll", "participation_ratio", "cka_to_final")}
        for ax, values in zip((loss, dims, drift), matrix.values(), strict=True):
            ax.fill_between(range(len(AGES)), values.min(0), values.max(0),
                            color=COLORS[arm], alpha=.12, linewidth=0)
            ax.plot(range(len(AGES)), values.mean(0), color=COLORS[arm], label=LABELS[arm],
                    marker="o", markersize=3.5, linewidth=1.7, alpha=.88)
        context.plot(range(4), summary["swap_mean"][arm]["predictive_kl"], label=LABELS[arm],
                     color=COLORS[arm], marker="o", markersize=3.5, linewidth=1.7, alpha=.88)
    for ax in (loss, dims, drift):
        ax.set_xticks(range(len(AGES)), AGES)
        ax.set_xlabel("Training updates", color="#42566d")
    loss.set(title="Next-byte prediction", ylabel="Validation NLL (nats/byte)")
    dims.set(title="Representational dimensionality", ylabel="Participation ratio")
    drift.set(title="Similarity to the final representation", ylabel="Linear CKA")
    context.set(title="Effect of replacing an earlier prefix", ylabel="Predictive KL (nats)",
                xlabel="Query offsets from the first shared input byte", yscale="log")
    context.set_xticks(range(4), ["0–15", "16–31", "32–47", "48–63"])
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.19)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#aec1d4")
        ax.title.set(color="#172a44", fontweight="bold")
    loss.legend(frameon=False, ncols=2, loc="lower left")
    fig.suptitle("What four small language models learn from the same stories",
                 fontsize=19, fontweight="bold", color="#172a44", x=.03, ha="left")
    fig.savefig(destination, dpi=180)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("fits", type=Path)
    p.add_argument("held", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    fits, held = (json.loads(path.read_text()) for path in (a.fits, a.held))
    summary = summarize(fits, held)
    draw(fits, summary, a.out)
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
