"""Draw the exact three-level worked example from CenteredLinearMassTilt.lean."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter


PROOF_SHA256 = "71e2bedf22c56cc15e0d071628e3a1c33b31a674a3a871905fbb01a25d013dc6"
P, G, BETA = (F(1, 4), F(1, 2), F(1, 4)), (F(0), F(1), F(3)), F(1, 2)
TITLE = "A centered tilt moves probability mass"
INK, MUTED, GRID = "#17263d", "#475871", "#e2e9f0"
STOCK, STOCK_EDGE = "#dae5ef", "#466782"
TILT, TILT_EDGE = "#237f83", "#1e6369"
LIMIT, SHADE = "#92602f", "#f2e8da"


def example():
    center = sum((p * g for p, g in zip(P, G, strict=True)), F(0))
    h = tuple(g - center for g in G)
    q = tuple(p * (1 + BETA * x) for p, x in zip(P, h, strict=True))
    slope = sum((p * x * g for p, x, g in zip(P, h, G, strict=True)), F(0))
    end = -1 / min(h)
    if (sum(P), sum(q), q, center, slope, end) != (
        1, 1, (F(3, 32), F(7, 16), F(15, 32)), F(5, 4), F(19, 16), F(4, 5)
    ):
        raise ValueError("the exact plotted inputs do not reproduce the checked Lean example")
    return q, center, slope, end


def figure(q, center, slope, end):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#9aabbd", "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
    fig, (bars, readout) = plt.subplots(1, 2, figsize=(10.85, 4.9),
                                       gridspec_kw={"width_ratios": (1., 1.16)})
    fig.subplots_adjust(left=.100, right=.968, top=.749, bottom=.262, wspace=.32)
    fig.text(.063, .954, TITLE, fontsize=19.4, fontweight="bold", va="top")
    fig.text(.063, .874, "Exact three-value example on a fixed selected bank",
             fontsize=10.5, color=MUTED, va="top")
    bars.set_title("A   Probability on each value", loc="left", fontsize=11.7, fontweight="bold", pad=10)
    readout.set_title("B   Mean value as dose changes", loc="left", fontsize=11.7, fontweight="bold", pad=10)

    bars.set_yticks((0, .15, .30, .45, .60))
    bars.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    bars.set_ylim(0, .652)
    bars.set_xlim(-.53, 2.53)
    bars.set_xticks((0, 1, 2), ("0", "1", "3"))
    bars.set_xlabel("Feature and value  g", labelpad=7)
    bars.set_ylabel("Probability")
    bars.set_axisbelow(True)
    bars.grid(axis="y", color=GRID, lw=.7)
    for shift, masses, fill, edge, hatch in ((-.168, P, STOCK, STOCK_EDGE, "//"),
                                                (.168, q, TILT, TILT_EDGE, "")):
        positions = [i + shift for i in range(len(G))]
        bars.bar(positions, [float(v) for v in masses], width=.296, color=fill,
                 edgecolor=edge, hatch=hatch, linewidth=.85, zorder=3)
        for position, v in zip(positions, masses, strict=True):
            bars.text(position, float(v) + .022, str(v), fontsize=8.8, color=edge,
                      ha="center", va="bottom")
    bars.legend(handles=[Patch(label="Stock", facecolor=STOCK, edgecolor=STOCK_EDGE, hatch="//"),
                         Patch(label="Tilted at β = ½", facecolor=TILT, edgecolor=TILT_EDGE)],
                loc="upper right", frameon=False, ncols=2, columnspacing=1.1, handlelength=1.1,
                handleheight=.95, fontsize=8.4, bbox_to_anchor=(1.01, 1.015))

    readout.set_xlim(0, 1.01)
    readout.set_ylim(1.16, 2.35)
    readout.set_xticks([0., .25, .5, float(end), 1.], ["0", "¼", "½", "⅘", "1"])
    readout.set_yticks([1.25, 1.50, 1.75, 2.00, 2.25])
    readout.set_xlabel("Dose  β", labelpad=7)
    readout.set_ylabel("Weighted mean of g")
    readout.set_axisbelow(True)
    readout.grid(axis="y", color=GRID, lw=.7)
    readout.axvspan(float(end), 1.01, color=SHADE, alpha=.55, zorder=0, linewidth=0)
    readout.axvline(float(end), color=LIMIT, dashes=(3, 3), lw=1.1, alpha=.9, zorder=1)
    readout.plot([0., float(end)], [float(center), float(center + slope * end)], color=TILT_EDGE, lw=2.55,
                 zorder=3, solid_capstyle="round")
    chosen = center + slope * BETA
    readout.vlines(float(BETA), 1.16, float(chosen), color=TILT_EDGE, ls=":", lw=1.0, alpha=.63)
    readout.plot(float(BETA), float(chosen), "o", color=TILT_EDGE, ms=6.8, mec="white", mew=1.15, zorder=6)
    readout.annotate(f"β = ½   Mean = {chosen}", xy=(float(BETA), float(chosen)),
                     xytext=(.216, 2.045), fontsize=9.1, color=TILT_EDGE,
                     arrowprops={"arrowstyle": "-", "color": TILT_EDGE, "lw": .95, "shrinkB": 6},
                     va="bottom", zorder=7)
    readout.plot(float(end), float(center + slope * end), "o", ms=6.65, mfc="white", mec=TILT_EDGE,
                 mew=1.35, zorder=6)
    readout.text(.906, 1.69, "At or beyond\nthe zero-mass\nboundary", color=LIMIT, ha="center",
                 va="center", fontsize=8.1, linespacing=1.35)

    fig.text(.063, .106, "Here the mean is  5/4 + (19/16)β. At β = ½, the mean rises by 19/32.",
             fontsize=9.4, va="bottom", color=INK)
    fig.text(.063, .054, "Feasibility requires β < ⅘. At ⅘, the probability on g = 0 reaches zero.",
             fontsize=9.1, va="bottom", color=MUTED)
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="output prefix for PNG and PDF")
    args = parser.parse_args()
    proof = Path(__file__).with_name("CenteredLinearMassTilt.lean")
    if sha256(proof.read_bytes()).hexdigest() != PROOF_SHA256:
        raise ValueError("the figure must use the frozen checked Lean fixture")
    outputs = [args.out.with_suffix(ext) for ext in (".png", ".pdf")]
    if any(path.exists() for path in outputs):
        raise FileExistsError("output already exists")
    fig = figure(*example())
    timestamp = datetime(2026, 12, 4, tzinfo=timezone.utc)
    fig.savefig(outputs[0], dpi=180, facecolor="white", metadata={"Software": "KAM reproducible mass-tilt example"})
    fig.savefig(outputs[1], facecolor="white", metadata={"Title": TITLE, "Creator": "KAM research",
                                                        "CreationDate": timestamp, "ModDate": timestamp})
    plt.close(fig)


if __name__ == "__main__":
    main()
