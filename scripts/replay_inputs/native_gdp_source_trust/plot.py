"""Visualize where GDP revision trust moves held-out forecasts."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

PAPER = "#fcfbf7"
INK = "#182738"
TEAL = "#00736d"
BLUE = "#42688d"


def main(summary, empirical, output):
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK,
                         "axes.labelcolor": INK, "figure.facecolor": PAPER, "axes.facecolor": PAPER,
                         "savefig.facecolor": PAPER, "axes.spines.top": False, "axes.spines.right": False})
    fig, grid = plt.subplots(2, 2, figsize=(12.6, 8.25))
    fig.subplots_adjust(top=.79, bottom=.11, left=.089, right=.974, wspace=.31, hspace=.51)
    fig.text(.065, .958, "What source history changes in real revisions", va="top", fontsize=22, weight="bold")
    fig.text(.065, .896, "Revised GDP forecasts from 63 held-out survey IDs across 28 target quarters",
             va="top", fontsize=11, color="#496370")
    a, b, c, d = grid.flat
    for arm, color, label in (("gru", BLUE, "Matched GRU"), ("signed", TEAL, "Signed gate")):
        for kind, style in (("audit", "-"), ("blind", "--")):
            series = summary["curves"][f"{arm}_{kind}"]
            x = np.arange(len(series))
            ages = sorted(series, key=int)
            a.plot(x, [series[age]["nll"] for age in ages], style, color=color, marker="o", ms=3.8,
                   label=label + (" · audit errors" if kind == "audit" else " · masked errors"))
    a.set_xticks(x, ages)
    a.axhline(empirical["held"]["blind"]["nll"], color="#556671", lw=1.0, ls=":",
              label="Historical distribution · masked")
    a.set_ylabel("Held log loss (nats per pair)")
    a.set_xlabel("Saved checkpoint (optimizer update)")
    a.legend(loc="upper left", frameon=False, fontsize=7.4)
    a.set_title("Learning curves on held IDs and quarters", loc="left", pad=9, weight="bold", fontsize=11)

    gains = summary["signed_gain_full"]["quarter_gain"]
    q = np.array(list(map(int, gains)))
    y = np.array(list(gains.values()))
    b.bar(q, y, width=.74, color=np.where(y > 0, TEAL, BLUE), zorder=3)
    b.axhline(0, color="#788993", lw=.8)
    ticks = np.arange(2018, 2027, 2)
    b.set_xticks(ticks * 4, ticks)
    b.set_ylabel("Signed advantage over GRU (nats)")
    b.set_xlabel("Target quarter")
    for label, t, dx in (("2020 Q2", 8081, -2.0), ("2020 Q3", 8082, 1.8)):
        value = gains[str(t)]
        b.annotate(label, (t, value + .060), (t + dx, value - .018), ha="center", fontsize=8.2,
                   arrowprops={"arrowstyle": "-", "color": "#788993", "lw": .75})
    b.set_ylim(min(y) - .17, max(y) + .15)
    b.set_title("Where the signed gate lost ground", loc="left", pad=9, weight="bold", fontsize=11)

    curve = list(summary["reliability_response"].values())
    for arm, color, label in (("gru", BLUE, "Matched GRU"), ("signed", TEAL, "Signed gate")):
        c.plot([v["advantage"] for v in curve], [v[arm] * 100 for v in curve], "o-", lw=1.4, ms=4,
               color=color, label=label)
    c.axhline(0, color="#788993", lw=.8)
    c.axvline(0, color="#788993", lw=.6)
    c.set_xlabel("Source A’s past error advantage (growth-rate points)")
    c.set_ylabel("Change in support for A (percentage points)")
    c.set_title("Give each source its own audit record", loc="left", pad=9, weight="bold", fontsize=11)
    c.legend(loc="upper left", frameon=False, fontsize=8.3)

    x = np.arange(2)
    for i, (arm, color, label) in enumerate((("gru", BLUE, "Matched GRU"), ("signed", TEAL, "Signed gate"))):
        diag = summary["diagnostics"][f"{arm}_audit"]
        vals = [diag[f"{tag}_mean_abs_probability_move"] * 100 for tag in ("history_swap", "insert_coefficient")]
        d.bar(x + (i - .5) * .27, vals, width=.25, color=color, label=label, zorder=3)
        for at, val in zip(x + (i - .5) * .27, vals, strict=True):
            d.text(at, val + .085, f"{val:.1f}", ha="center", va="bottom", fontsize=8.4)
    d.set_title("Which readout channels carry the effect?", loc="left", pad=9, weight="bold", fontsize=11)
    d.set_xticks(x, ["Swap whole audit records", "Swap only coefficient"])
    d.set_ylabel("Absolute forecast move (percentage points)")
    d.set_ylim(0, 6.65)
    d.legend(loc="upper right", frameon=False, fontsize=8.3)
    for ax in grid.flat:
        ax.grid(axis="y", alpha=.24)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for arg in ("summary", "empirical", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    main(json.loads(a.summary.read_bytes()), json.loads(a.empirical.read_bytes()), a.output)
