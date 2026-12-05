"""Verify HPG aggregates and render the local-context experiment figure."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean, stdev
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS = ("741211", "741223", "741239")
ORDERS = (0, 1, 2, 3, 4, 5, 7)
HORIZONS = (1, 2, 4, 8, 16, 32, 64)
AGES = ("32", "128", "512", "1024")
ARMS = ("dot", "kam_identity", "kam_silu", "gru")
COLORS = dict(zip(ARMS, ("#3d597a", "#c17018", "#af3052", "#168274"), strict=True))
NAMES = dict(zip(ARMS, ("Widened dot", "Identity KAM", "SiLU KAM", "GRU"), strict=True))


def subtract(followup, baseline):
    return [y-x for y,x in zip(followup,baseline,strict=True)]


def summary(values):
    assert len(values) == 3 and all(math.isfinite(value) for value in values)
    average = mean(values)
    radius = 4.30265273 * stdev(values) / math.sqrt(3)
    return {"mean": average, "paired": values, "t95": [average-radius, average+radius]}


def collect(path):
    count = json.loads((path/"ngram.safe.json").read_text())
    frozen = {s: json.loads((path/f"truncate-{s}.safe.json").read_text()) for s in SEEDS}
    links = {r["test_sha256"] for r in list(count.values())+list(frozen.values())}
    assert len(links) == 1
    assert len({r["validation_sha256"] for r in list(count.values())+list(frozen.values())}) == 1
    assert all(count[s]["targets"] == 131072 and frozen[s]["test_stories"] == 1024
               and frozen[s]["validation_stories"] == 256 for s in SEEDS)
    by_order = {str(o): summary([count[s]["orders"][str(o)]["held_nll"] for s in SEEDS])
                for o in ORDERS}
    chosen = [count[s]["orders"][str(count[s]["selected"])]["held_nll"] for s in SEEDS]
    originals = {arm: [frozen[s]["arms"][arm]["held"]["full_all"] for s in SEEDS]
                 for arm in ARMS}
    for arm in ("dot", "gru"):
        assert max(abs(v) for v in subtract(originals[arm], [count[s][f"{arm}_nll"]
                                                              for s in SEEDS])) < 1e-5
    horizons, minimum, gates, gate_trajectory, trajectory = {}, {}, {}, {}, {}
    for arm in ARMS:
        held = [frozen[s]["arms"][arm]["held"] for s in SEEDS]
        base = [r["full_common"] for r in held]
        horizons[arm] = {str(k): summary(subtract([r[str(k)] for r in held], base)) for k in HORIZONS}
        minimum[arm] = next((k for k in HORIZONS if
                             max(map(abs, horizons[arm][str(k)]["paired"])) <= .01), None)
        if arm.startswith("kam"):
            gates[arm] = summary(subtract([r["gate_off_common"] for r in held], base))
            gate_trajectory[arm] = {}
        trajectory[arm] = {}
        for age in AGES:
            results = [frozen[s]["arms"][arm]["trajectory"][age] for s in SEEDS]
            original = [r["full_common"] for r in results]
            trajectory[arm][age] = summary(subtract([r["8"] for r in results], original))
            if arm.startswith("kam"):
                gate_trajectory[arm][age] = summary(subtract([r["gate_off_common"] for r in results],
                                                            original))
    return {"count_by_order": by_order, "selected_count_vs_gru": summary(subtract(chosen, originals["gru"])),
            "selected_count_vs_dot": summary(subtract(chosen, originals["dot"])),
            "selected_orders": [count[s]["selected"] for s in SEEDS],
            "originals": {arm: summary(loss) for arm,loss in originals.items()},
            "horizon_excess": horizons, "horizon_within_margin": minimum,
            "horizon_8_over_training": trajectory,
            "gate_off_excess": gates, "gate_off_over_training": gate_trajectory}


def draw(result, path):
    fig, panels = plt.subplots(1, 3, figsize=(13.4, 4.7), layout="constrained")
    count_axis, horizon_axis, age_axis = panels
    x = list(range(len(ORDERS)))
    models = result["originals"]
    count_axis.plot(x, [result["count_by_order"][str(k)]["mean"] for k in ORDERS],
                    color="#6e448c", marker="o", label="Byte-count model")
    for arm in ("gru", "dot"):
        count_axis.axhline(models[arm]["mean"], color=COLORS[arm], ls="--", label=NAMES[arm])
    count_axis.set(title="What byte counts can predict", ylabel="Held loss (nats/byte)",
                   xlabel="Maximum context in bytes", xticks=x, xticklabels=ORDERS)
    count_axis.legend(frameon=False, fontsize=9)
    for arm in ARMS:
        horizon_axis.plot(range(len(HORIZONS)),
                          [result["horizon_excess"][arm][str(k)]["mean"] for k in HORIZONS],
                          color=COLORS[arm], marker="o", markersize=3, label=NAMES[arm])
        age_axis.plot(range(len(AGES)),
                      [result["horizon_8_over_training"][arm][age]["mean"] for age in AGES],
                      color=COLORS[arm], marker="o", markersize=3, label=NAMES[arm])
    horizon_axis.axhspan(-.01, .01, color="#dce8e4")
    horizon_axis.set(title="What happens when history is cut", ylabel="Loss change (nats/byte)",
                     xlabel="Retained history in bytes", xticks=range(len(HORIZONS)),xticklabels=HORIZONS)
    horizon_axis.legend(frameon=False, fontsize=9)
    age_axis.set(title="Cost of keeping eight bytes", ylabel="Validation loss change (nats/byte)",
                 xlabel="Training updates", xticks=range(len(AGES)), xticklabels=AGES)
    age_axis.axhline(0, color="#acb7bd", lw=.8)
    for ax in panels:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.title.set(fontweight="bold", color="#182842")
    fig.suptitle("How much history did the models need?", fontsize=20, fontweight="bold", color="#182842")
    fig.savefig(path, dpi=170, facecolor="white")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("receipts", type=Path)
    p.add_argument("figure", type=Path)
    a = p.parse_args()
    value = collect(a.receipts)
    draw(value, a.figure)
    print(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))
