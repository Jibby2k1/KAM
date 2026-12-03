"""Plot matched block-16 interventions from the public aggregate."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

from verify_receipts import read, verify


def draw(output):
    verify()
    estimates = read("assessment-grade")["descriptive_paired_estimates"]
    rows = (
        ("A      Question / menu lead", "no-cut:A:active:M", "#a3b3c8"),
        ("B      Visible code menu", "no-cut:B:active:M", "#175cb1"),
        ("C      Header / prefill", "no-cut:C:active:M", "#a3b3c8"),
        ("AC    All except menu band", "no-cut:AC:active:M", "#7188a6"),
        ("ABC  All post-query rows", "no-cut:ABC:active:M", "#175cb1"),
        ("ABC  After cutting direct cues", "direct-cue-cut:ABC:active:M", "#a35725"),
    )
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "figure.facecolor": "white",
        "axes.facecolor": "#f8fafd",
        "text.color": "#192842",
        "axes.labelcolor": "#192842",
        "xtick.color": "#344765",
        "ytick.color": "#344765",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#cad6e8",
    }
    with mpl.rc_context(style):
        fig, ax = plt.subplots(figsize=(8.7, 4.1))
        fig.subplots_adjust(left=.35, right=.96, top=.79, bottom=.20)
        for index, (_, key, color) in enumerate(rows):
            stat = estimates[key]
            mean = stat["mean_logits"]
            lower, upper = stat["descriptive_95_logits"]
            ax.barh(index, mean, color=color, height=.54)
            ax.errorbar(mean, index, xerr=[[mean - lower], [upper - mean]], color="#253b5a",
                        linewidth=1, capsize=2.5)
            ax.annotate(f"{mean:.2f}", (upper, index), xytext=(6, 0),
                        textcoords="offset points", va="center", fontweight="bold")
        ax.axvline(0, color="#a1b0c4", linewidth=1)
        ax.set_xlim(-.42, 13.65)
        ax.set_yticks(range(len(rows)), [label for label, _, _ in rows])
        ax.invert_yaxis()
        ax.grid(axis="x", color="#dfe7f2", linewidth=.75)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.set_xlabel("Two-code margin shift toward the donor (logits)")
        fig.text(.06, .91, "The visible-menu band localizes the relay effect", fontsize=17,
                 fontweight="bold")
        fig.text(.06, .04, "128 fresh families. Error bars are paired descriptive 95% intervals.",
                 fontsize=9.5, color="#344765")
        fig.savefig(output, dpi=220, metadata={"Title": "Block-16 localized relay"})
        plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    draw(parser.parse_args().output)
