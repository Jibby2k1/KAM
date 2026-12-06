"""Visualize how well each receiver correction transfers between trained decoders."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STEPS = (0, 128, 512, 1024, 2048)
SEEDS = (220517, 220531, 220549)
WIDTHS = (192, 288)
ARMS = ("factorized", "mixture")
KEYS = (
    "factorized_advantage_on_factorized",
    "factorized_advantage_on_mixture",
    "interaction",
)
BG = "#f7f8f4"
INK = "#243a4b"


def summarize(rows):
    cases = {(r["width"], r["seed"]): r for r in rows}
    assert len(cases) == len(rows) == len(WIDTHS) * len(SEEDS)
    assert len({(r["seal"], r["code"]) for r in rows}) == 1
    assert all(r["source"] == "archival-validation" and r["targets"] == 32768 for r in rows)
    widths = {}
    for width in WIDTHS:
        traces = []
        for seed in SEEDS:
            checkpoints = cases[width, seed]["checkpoints"]
            assert set(checkpoints) == set(map(str, STEPS))
            traces.append([[checkpoints[str(step)][k] for k in KEYS] for step in STEPS])
        values = np.array(traces)
        assert np.isfinite(values).all()
        np.testing.assert_allclose(values[:, :, 0]-values[:, :, 1], values[:, :, 2],
                                   atol=1e-12, rtol=0)
        np.testing.assert_allclose(values[:, 0, :], 0, atol=3e-6, rtol=0)
        widths[str(width)] = {key: values[:, :, j].tolist() for j, key in enumerate(KEYS)}
    return dict(steps=STEPS, seeds=SEEDS, validation_targets=32768, widths=widths,
                seal=rows[0]["seal"], replay=rows[0]["code"])


def plot(data, out):
    series = (
        ("Factorized-trained decoder and selector", "#177c70"),
        ("Mixture-trained decoder and selector", "#9f5438"),
        ("Interaction", "#586681"),
    )
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11.8, 5.3), facecolor=BG)
    fig.subplots_adjust(left=.12, right=.964, top=.75, bottom=.23, wspace=.16)
    fig.text(.065, .926, "Does the learned readout transfer across trained states?",
             fontsize=18, color=INK, weight="bold")
    fig.text(.065, .857, "Receiver swap on archived validation · mean and range across three seeds",
             fontsize=10.5, color=INK)
    for ax, (width, panel) in zip(axes, data["widths"].items(), strict=True):
        ax.set_facecolor(BG)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(0, color="#8aa2a2", lw=.8)
        ax.grid(axis="y", color="#dce8e3", lw=.8)
        ax.set_axisbelow(True)
        for key, (label, color) in zip(KEYS, series, strict=True):
            values = 1000 * np.asarray(panel[key])
            ax.fill_between(STEPS, values.min(0), values.max(0), color=color, alpha=.12)
            ax.plot(STEPS, values.mean(0), color=color, marker="o", ms=3.5, lw=2,
                    ls="--" if key == "interaction" else "-", label=label)
        ax.set_title(f"Width {width}", loc="left", color=INK, weight="bold")
        ax.set_xticks((0, 512, 1024, 2048))
        ax.set_xlabel("Optimizer steps", color=INK)
    axes[0].set_ylabel("Factorized readout gain (millinats/token)", color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .036),
               ncols=2, frameon=False, fontsize=9)
    fig.savefig(out, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts", type=Path)
    p.add_argument("summary", type=Path)
    p.add_argument("figure", type=Path)
    a = p.parse_args()
    data = summarize(json.loads(a.receipts.read_text()))
    a.summary.write_text(json.dumps(data, indent=2) + "\n")
    plot(data, a.figure)
