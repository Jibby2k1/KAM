"""Draw two exact probability writes on a three-payload bank."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


PROOF_SHA256 = "2cb83f200fadcec4bbb99b98eefe8084971ec4c0fffb995f3db41b154684a3d1"
P = (F(3, 32), F(7, 16), F(15, 32))
Q = (F(5, 32), F(11, 32), F(1, 2))
TITLE = "Payload geometry can reveal a hidden write difference"
INK, MUTED, GRID = "#17263d", "#465973", "#e2e9f0"
BLUE, AMBER, PAYLOAD = "#216991", "#a94d23", "#657990"


def writes(height):
    """Evaluate the same two frozen mass rows on the given payload bank."""
    payloads = ((F(0), F(0)), (F(1), F(0)), (F(3), height))
    coordinates = tuple(zip(*payloads, strict=True))
    result = tuple(tuple(sum(w * v for w, v in zip(row, coordinate, strict=True))
                         for coordinate in coordinates) for row in (P, Q))
    if any(sum(row) != 1 or min(row) <= 0 for row in (P, Q)):
        raise ValueError("expected strictly positive normalized rows")
    if result != ((F(59, 32), F(15, 32) * height), (F(59, 32), height / 2)):
        raise ValueError("the exact example does not reproduce the anchored write coordinates")
    return payloads, result


def dot(ax, xy, *, color, marker, size, open_marker=False, zorder=5):
    ax.plot(*map(float, xy), marker=marker, ms=size, mec=color if open_marker else "white",
            mfc="white" if open_marker else color, mew=1.35 if open_marker else .8,
            linestyle="none", zorder=zorder)


def panel(ax, height):
    payloads, (p, q) = writes(height)
    x, y = zip(*((*payloads, payloads[0]) if height else payloads), strict=True)
    ax.plot(x, y, color=PAYLOAD, lw=1.2, ls=(0, (4, 3)) if height else "-", zorder=2)
    ax.set(xlim=(-.19, 3.19), ylim=(-.19, 1.15), xticks=(0, 1, 2, 3), yticks=(0, .5, 1),
           xlabel="Horizontal payload coordinate")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.tick_params(length=0)
    height_label = f"(3, {height})"
    for index, (xy, pair) in enumerate(zip(payloads, ("(0, 0)", "(1, 0)", height_label), strict=True)):
        dot(ax, xy, color=PAYLOAD, marker="^", size=7, zorder=4)
        label_offset = 12 if (index < 2) == (height == 0) else -14
        ax.annotate(rf"$V_{index}$ {pair}", xy, xytext=(0, label_offset),
                    textcoords="offset points", ha="center", va="center", color=MUTED, fontsize=9)
    if height == 0:
        dot(ax, q, color=AMBER, marker="s", size=12, open_marker=True)
        dot(ax, p, color=BLUE, marker="o", size=7)
        ax.annotate("Same write\n" r"$(59/32,\,0)$", p, xytext=(1.84, .29), ha="center", va="bottom",
                    fontsize=10.6, arrowprops={"arrowstyle": "-", "color": MUTED, "shrinkB": 8})
    else:
        dot(ax, p, color=BLUE, marker="o", size=6.5)
        dot(ax, q, color=AMBER, marker="s", size=6.3)
        magnify(ax, p, q)


def magnify(ax, p, q):
    """Make the 1/32 vertical difference visible without changing the main axes."""
    inset = ax.inset_axes((.026, .584, .426, .398))
    inset.set(xlim=(1.74, 2.02), ylim=(.45, .52), xticks=[], yticks=[])
    for spine in inset.spines.values():
        spine.set_visible(False)
    inset.patch.set_facecolor("#f0f4f7")
    px, py = map(float, p)
    qx, qy = map(float, q)
    inset.plot((px, qx), (py, qy), color=PAYLOAD, ls=":", lw=.75)
    dot(inset, p, color=BLUE, marker="o", size=7.4)
    dot(inset, q, color=AMBER, marker="s", size=7.1)
    inset.text(px - .027, py, r"$W(p)$", ha="right", va="center", color=BLUE, fontsize=9)
    inset.text(qx - .027, qy, r"$W(q)$", ha="right", va="center", color=AMBER, fontsize=9)
    inset.annotate("", xy=(1.906, qy), xytext=(1.906, py),
                   arrowprops={"arrowstyle": "<->", "color": MUTED, "lw": 1., "shrinkA": 0, "shrinkB": 0})
    inset.text(1.928, (py + qy) / 2, r"$1/32$", va="center", color=INK, fontsize=9.5)
    ax.annotate("", (float(p[0]) - .02, .515), xytext=(1.14, .61),
                arrowprops={"arrowstyle": "-", "color": MUTED, "linestyle": ":", "lw": .9})


def figure():
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#a0afbf", "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "pdf.fonttype": 42}):
        fig, (flat, lifted) = plt.subplots(1, 2, figsize=(10.85, 5.45))
        fig.subplots_adjust(left=.092, right=.963, top=.686, bottom=.210, wspace=.285)
        fig.text(.061, .945, TITLE, fontsize=19, fontweight="bold", va="top")
        fig.text(.061, .873, "Two valid probability rows applied to the same three payloads in each panel",
                 fontsize=10.35, color=MUTED, va="top")
        handles = [Line2D([], [], marker=marker, color=color, markerfacecolor=color, linestyle="none",
                          markersize=7, label=label)
                   for marker, color, label in (("o", BLUE, r"$p = (3/32,\ 7/16,\ 15/32)$"),
                                                ("s", AMBER, r"$q = (5/32,\ 11/32,\ 1/2)$"))]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.053, .826), frameon=False,
                   ncols=2, fontsize=10, columnspacing=2.45, handletextpad=.4)
        flat.set_title("A   Collinear payloads  ·  h = 0", loc="left", fontsize=11.3, fontweight="bold", pad=11)
        lifted.set_title("B   Lifted third payload  ·  h = 1", loc="left", fontsize=11.3, fontweight="bold", pad=11)
        flat.set_ylabel("Vertical payload coordinate")
        panel(flat, F(0))
        panel(lifted, F(1))
        fig.text(.061, .068, "Lifting the third payload by h keeps both horizontal coordinates at 59/32. "
                 "The vertical difference is h/32.", color=INK, fontsize=9.6, va="bottom")
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="output prefix for PNG and PDF")
    args = parser.parse_args()
    proof = Path(__file__).with_name("ThreeLevelReadoutBoundary.lean")
    if sha256(proof.read_bytes()).hexdigest() != PROOF_SHA256:
        raise ValueError("the plotted probability rows require the recorded Lean source")
    png, pdf = (args.out.with_suffix(extension) for extension in (".png", ".pdf"))
    if png.exists() or pdf.exists():
        raise FileExistsError("output already exists")
    fig = figure()
    timestamp = datetime(2026, 12, 4, tzinfo=timezone.utc)
    fig.savefig(png, dpi=180, facecolor="white", metadata={"Software": "KAM research"})
    fig.savefig(pdf, facecolor="white", metadata={"Title": TITLE, "Creator": "KAM research",
                                                  "CreationDate": timestamp, "ModDate": timestamp})
    plt.close(fig)


if __name__ == "__main__":
    main()
