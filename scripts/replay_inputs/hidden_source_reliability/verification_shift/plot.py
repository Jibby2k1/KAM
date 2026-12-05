"""Plot the held change in regret as audit evidence loses reliability."""
from argparse import ArgumentParser
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np


def figure(data, out):
    p = data["roles"]
    roles = ("0.0", "0.15", "0.3", "0.5")
    x = np.arange(4)
    paper, ink = "#fcfbf7", "#182738"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5,
                         "text.color": ink, "axes.labelcolor": ink,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.facecolor": paper, "figure.facecolor": paper, "savefig.facecolor": paper})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.05, 5.05))
    fig.subplots_adjust(top=.745, bottom=.16, left=.086, right=.969, wspace=.36)
    fig.text(.071, .951, "When the audit is wrong, trusting it can backfire", va="top",
             fontsize=21, fontweight="bold")
    fig.text(.071, .866, "Same held histories and frozen models across all error rates.", va="top",
             fontsize=10.5, color="#496370")
    for arm, label, color in (("signed","Signed gate","#00736d"),("gru","Matched GRU","#42688d")):
        rows = [p[r][arm]["regret"] for r in roles]
        center = np.array([q["mean"] for q in rows]) * 1000
        lower, upper = np.array([q["seed_95_interval"] for q in rows]).T * 1000
        a.plot(x, center, "o-", c=color, lw=1.85, ms=4, label=label)
        a.fill_between(x, lower, upper, alpha=.14, color=color)
    miss = [1000*p[r]["oracle_misspecified_regret"] for r in roles]
    a.plot(x, miss, ls="--", c="#a86436", label="Oracle that assumes clean audits")
    r = [p[k]["gru_minus_signed"] for k in roles]
    center = np.array([q["mean"] for q in r])*1000
    lower, upper = np.array([q["seed_95_interval"] for q in r]).T*1000
    b.axhline(0, c="#9ba7ae", lw=.8)
    b.errorbar(x, center, yerr=(center-lower, upper-center), fmt="o-", capsize=4, c="#674f7c")
    for xi, row in zip(x, r, strict=True):
        b.scatter(np.repeat(xi, 5) + np.linspace(-.06, .06, 5), np.array(row["by_seed"])*1000,
                  s=10, color=ink, alpha=.35, zorder=2)
    for ax in (a,b):
        ax.set_xticks(x, ("0%", "15%", "30%", "50%"))
        ax.set_xlabel("Probability that an audit sign is flipped")
        ax.grid(axis="y", alpha=.22)
    a.set_ylabel("Excess next-state loss (millinats)")
    b.set_ylabel("GRU loss minus signed loss (millinats)")
    a.set_title("Forecasting cost relative to the exact oracle", loc="left", pad=10, fontsize=11, fontweight="bold")
    b.set_title("The model ranking reverses", loc="left", pad=10, fontsize=11, fontweight="bold")
    a.legend(frameon=False, fontsize=8.6, loc="upper left")
    fig.savefig(out, dpi=184)
    plt.close(fig)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("summary", type=Path)
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    figure(json.loads(a.summary.read_bytes()), a.output)
