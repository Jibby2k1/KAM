"""Draw the exact 3–4–5 worked example of first-order reader capacity."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch
from matplotlib.ticker import MaxNLocator


PROOF_SHA256 = "2691ef0ddea900811f2b9bb1847eac68428df3f72247adcb8d3b3a217e9378b3"
G = (F(3), F(0), F(4))
P = (F(3), F(0), F(0))
U = (F(3, 5), F(4, 5), F(0))
TITLE = "Readout capacity and realized alignment"
INK, MUTED, GRID = "#17263d", "#465973", "#e2e9f0"
GRADIENT, PROJECTED, DONOR = "#596b87", "#216991", "#a94d23"


def validate_example():
    def dot(a, b):
        return sum(x * y for x, y in zip(a, b, strict=True))

    invariants = (dot(G, G), dot(P, P), dot(U, U), dot(G, U), dot(P, U))
    if invariants != (25, 9, 1, F(9, 5), F(9, 5)):
        raise ValueError("the worked example does not match the declared exact geometry")


def arrow(ax, xy, color):
    ax.add_patch(FancyArrowPatch((0, 0), xy, color=color, linewidth=2.3,
                                arrowstyle="-|>", mutation_scale=12, shrinkA=0, shrinkB=0, zorder=4))


def axis(ax, xlim, ylim, ylabel):
    ax.set(xlim=xlim, ylim=ylim, xlabel=r"Allowed direction $e_1$", ylabel=ylabel)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axisbelow(True)
    ax.grid(color=GRID, lw=.8)
    ax.tick_params(length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def build_figure():
    validate_example()
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#a0afbf",
                         "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "pdf.fonttype": 42}):
        fig, (plane, donor) = plt.subplots(1, 2, figsize=(10.4, 5.35))
        fig.subplots_adjust(left=.105, right=.962, top=.765, bottom=.284, wspace=.25)
        fig.text(.062, .945, TITLE, fontsize=19.5, weight="bold", va="top")
        fig.text(.062, .868, "Exact one-row example with an allowed write plane and a unit-norm donor",
                 fontsize=10.35, color=MUTED, va="top")
        plane.set_title("A   Project the reader gradient", fontsize=11.2, fontweight="bold", loc="left", pad=10)
        donor.set_title("B   Measure the donor within the plane", fontsize=11.2,
                        fontweight="bold", loc="left", pad=10)

        axis(plane, (-.26, 4.4), (-.31, 4.45), r"Excluded direction $e_3$")
        gx, gz = float(G[0]), float(G[2])
        px = float(P[0])
        plane.vlines(px, 0, gz, color=MUTED, linestyle=(0, (4, 3)), lw=1.15)
        arrow(plane, (gx, gz), GRADIENT)
        arrow(plane, (px, 0), PROJECTED)
        plane.text(3.00, 4.12, r"$g$, norm 5", color=GRADIENT, fontsize=9.7)
        plane.text(2.91, .19, r"$p$, norm 3", color=PROJECTED, fontsize=9.7, ha="right")
        plane.text(3.13, 2.00, "Excluded\ncomponent", color=MUTED, va="center", fontsize=8.9)
        plane.set_xticks((0, 1, 2, 3, 4))
        plane.set_yticks((0, 1, 2, 3, 4))

        axis(donor, (-.07, 1.18), (-.08, 1.10), r"Allowed direction $e_2$")
        donor.add_patch(Arc((0., 0.), 2., 2., theta1=0., theta2=90., edgecolor="#a0afbf",
                            linestyle=(0, (3, 3)), linewidth=1., zorder=2))
        ux, uy = float(U[0]), float(U[1])
        donor.vlines(ux, 0, uy, color=DONOR, linestyle=":", lw=1.1)
        arrow(donor, (1., 0.), PROJECTED)
        arrow(donor, (ux, uy), DONOR)
        donor.text(.66, .79, r"Donor $u$", color=DONOR, fontsize=9.6)
        donor.text(.99, .043, "Best write", color=PROJECTED, ha="right", fontsize=9.3)
        donor.set_xticks((0., .3, .6, 1.), ("0", "0.3", "0.6", "1"))
        donor.yaxis.set_major_locator(MaxNLocator(5))

        fig.text(.062, .145, "Accessible gradient fraction  3/5", color=PROJECTED, fontsize=10.2)
        fig.text(.51, .145, "Donor cosine within the plane  3/5", color=DONOR, fontsize=10.2)
        fig.text(.062, .061, "Normalized first-order gain is 9/25. The unit donor realizes slope 9/5, "
                 "and the best unit write in the plane realizes 3.", color=INK, fontsize=9.4)
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="output prefix for PNG and PDF")
    args = parser.parse_args()
    proof = Path(__file__).with_name("ReaderValueCapacity.lean")
    if sha256(proof.read_bytes()).hexdigest() != PROOF_SHA256:
        raise ValueError("the example figure requires the recorded Lean source")
    png, pdf = (args.out.with_suffix(extension) for extension in (".png", ".pdf"))
    if png.exists() or pdf.exists():
        raise FileExistsError("output already exists")
    fig = build_figure()
    timestamp = datetime(2026, 12, 4, tzinfo=timezone.utc)
    fig.savefig(png, dpi=180, facecolor="white", metadata={"Software": "KAM research"})
    fig.savefig(pdf, facecolor="white", metadata={"Title": TITLE, "Creator": "KAM research",
                                                  "CreationDate": timestamp, "ModDate": timestamp})
    plt.close(fig)


if __name__ == "__main__":
    main()
