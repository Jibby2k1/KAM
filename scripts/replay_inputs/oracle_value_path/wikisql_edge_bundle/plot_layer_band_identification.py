"""Draw the two exact mechanisms in LayerBandIdentification.lean."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


INK = "#172730"
FACT = "#175481"
BAND = "#145553"
LINE = "#d9e3e7"
ARMS = ("Stock", "Band\ncut", "Retain\nband", "All\ncut", "Rotated\ncut", "Rotated\nadd-back")
MARGINS = ("+1", "−1", "+1", "−1", "+0.5", "−0.5")


def card(ax, left, bottom, width, height, fill, border, lines):
    ax.add_patch(FancyBboxPatch((left, bottom), width, height,
                               boxstyle="round,pad=0.005,rounding_size=0.013",
                               facecolor=fill, edgecolor=border, linewidth=1.15))
    for fraction, text, size, weight, color in lines:
        ax.text(left + width / 2, bottom + fraction * height, text, ha="center",
                va="center", fontsize=size, fontweight=weight, color=color)


def arrow(ax, start, end, color=INK, solid=True):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12,
                                 shrinkA=0, shrinkB=0, color=color, linewidth=1.5,
                                 linestyle="-" if solid else (0, (3, 2))))


def fact(ax, bottom):
    card(ax, .012, bottom, .166, .063, "#edf4fa", "#6b96b3",
         ((.50, r"Fact $x=\pm 1$", 12.4, "regular", FACT),))


def band(ax, bottom, title, native, cut):
    card(ax, .255, bottom, .357, .132, "#edf6f3", "#7aa9a5", (
        (.782, title, 12.5, "bold", BAND),
        (.487, native, 12.1, "regular", INK),
        (.198, cut, 12.1, "regular", INK),
    ))


def readout(ax, bottom, equation):
    card(ax, .720, bottom, .265, .105, "#f3f1fa", "#a99ac4", (
        (.730, "Raw margin", 12.4, "regular", INK),
        (.304, equation, 14.4, "regular", INK),
    ))


def render(output):
    with plt.rc_context({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                         "pdf.fonttype": 42, "text.color": INK}):
        fig = plt.figure(figsize=(6.8, 6.0), facecolor="white")
        ax = fig.add_axes((.060, .035, .880, .930))
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set_axis_off()
        ax.text(.008, .985, "Two mechanisms, identical observations",
                va="top", fontsize=18, fontweight="bold")
        ax.text(.010, .920, r"Common gain $g(a,b)=a(1.5-b)$", va="center", fontsize=13)

        ax.text(.010, .843, "Fact takes a parallel route", va="center", fontsize=14.5, fontweight="bold")
        fact(ax, .745)
        band(ax, .605, r"Fixed band read $(u,v)$", r"Native $(+0.5,-0.5)$", r"Cut $(-0.5,-0.5)$")
        readout(ax, .617, r"$x\,u(1.5-v)$")
        ax.plot((.185, .850), (.7765, .7765), color=FACT, linewidth=1.5, linestyle=(0, (3, 2)))
        arrow(ax, (.850, .7765), (.850, .730), FACT, solid=False)
        arrow(ax, (.623, .671), (.708, .671))

        ax.plot((.008, .985), (.559, .559), color=LINE, linewidth=1)
        ax.text(.010, .512, "Fact changes the band read", va="center", fontsize=14.5, fontweight="bold")
        fact(ax, .383)
        band(ax, .349, r"Band read $(xu,v)$", r"Native $(+0.5x,-0.5)$", r"Cut $(-0.5x,-0.5)$")
        readout(ax, .362, r"$g(xu,v)$")
        arrow(ax, (.188, .4145), (.244, .4145), FACT, solid=False)
        arrow(ax, (.623, .4145), (.708, .4145))

        ax.text(.010, .292, "Same six gold-oriented margins", va="center", fontsize=14.5, fontweight="bold")
        left, width = .008, .977
        ax.add_patch(Rectangle((left, .064), width, .176, facecolor="#f4f7f8", edgecolor=LINE, lw=.85))
        for i, (label, value) in enumerate(zip(ARMS, MARGINS, strict=True)):
            center = left + width * (i + .5) / len(ARMS)
            if i:
                x = left + width * i / len(ARMS)
                ax.vlines(x, .064, .240, colors=LINE, linewidth=.75)
            ax.text(center, .193, label, ha="center", va="center", fontsize=11.8, linespacing=1.06)
            ax.text(center, .101, value, ha="center", va="center", fontsize=15.2, fontweight="bold")

        ax.text(.010, .012, "Within each fact, the local norms and distances agree.",
                va="bottom", fontsize=11.3)
        description = ("Parallel fact route and fact-carrying band yield the same six gold-oriented margins "
                       "and the same local norms and pairwise distances within each fact.")
        fig.savefig(output.with_suffix(".png"), dpi=240,
                    metadata={"Title": "Layer-band identification", "Description": description,
                              "Software": "KAM scientific figures"})
        fig.savefig(output.with_suffix(".pdf"),
                    metadata={"Title": "Layer-band identification", "Subject": description,
                              "Creator": "KAM scientific figures", "CreationDate": None})
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[4]
    parser.add_argument("--output", type=Path, default=root / "docs/demo/media/layer-band-identification")
    render(parser.parse_args().output)


if __name__ == "__main__":
    main()
