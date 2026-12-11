"""Rebuild the self-contained research tree with Python 3 and Matplotlib.

The values below are fixed, rounded report inputs. The diagram can be
regenerated without unpublished data, a checkout of the models or network
access. Evidence and design details are in docs/research/BENCHMARKS.md.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch
from matplotlib.path import Path as Curve


# Each row is a separate comparison. Horizontal scales never cross rows.
# EvidenceBinding.lean, the additive four-view example with two fixed keys.
PRODUCT, AFFINE = 4, 3
# SportSett 2017. Three endpoints averaged within each of four
# attention-mode × column-order cells. Endpoints below are cell means.
SWAP = (0.81635409456, 0.84902227726, 0.83089236220, 0.86566602861)
SHAM = (0.02665312485, 0.01816190931, 0.03031389659, 0.01794233653)
# FineWeb-Edu development, three seeds, 64 web hosts, 53,999 tokens.
# Diagonal loss minus full Fisher loss after 128 steps, in millinats/token.
FISHER = (-0.10950569140, 0.06511471851, 0.25624252113)
# Matched hidden source reliability study. Excess loss over the exact oracle
# in nats per prediction. GDP transfer uses a separate task and model fit.
SIGNED, GRU = 0.00955, 0.01523

WIDTH, HEIGHT = 1450, 872
BG, PANEL, LINE = "#0c1d30", "#142b42", "#38536b"
INK, DIM = "#f4f8fc", "#bdcede"
MINT, BLUE, GOLD, CORAL = "#64e3be", "#92c9ff", "#ffd17e", "#ffab96"
SANS, SERIF = "DejaVu Sans", "DejaVu Serif"
fig = plt.figure(figsize=(WIDTH/72, HEIGHT/72), dpi=108, facecolor=BG)
ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(HEIGHT, 0))
ax.axis("off")
labels = []


def text(x, y, phrase, size=23, color=INK, *, bold=False, serif=False,
         anchor="left", limit=None):
    label = ax.text(x, y, phrase, fontsize=size, color=color, ha=anchor,
                    va="center", fontfamily=SERIF if serif else SANS,
                    fontweight="bold" if bold else "normal", zorder=6)
    labels.append((label, limit))


def line(x, y, xx, yy, color=LINE, width=2, **kwargs):
    ax.plot([x, xx], [y, yy], color=color, linewidth=width,
            solid_capstyle="round", zorder=3, **kwargs)


def dot(x, y, r, color, *, outline="none", weight=1):
    ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor=outline,
                        linewidth=weight, zorder=4))


def row(y, color, title, details):
    stem = Curve([(54, y-49), (54, y-10), (64, y), (100, y)],
                 [Curve.MOVETO, Curve.CURVE4, Curve.CURVE4, Curve.CURVE4])
    ax.add_patch(PathPatch(stem, edgecolor=LINE, facecolor="none",
                           linewidth=3, zorder=1))
    ax.add_patch(FancyBboxPatch((99, y-74), WIDTH-139, 148,
                 boxstyle="round,pad=0,rounding_size=17",
                 facecolor=PANEL, edgecolor="none", zorder=2))
    dot(100, y, 13, BG, outline=color, weight=3)
    dot(100, y, 5, color)
    text(137, y-34, title, 28, color, bold=True, limit=450)
    for j, phrase in enumerate(details):
        text(137, y+7+31*j, phrase, 22, DIM, limit=445)
    line(965, y-50, 965, y+50, LINE, 1.5)


def inference(y, phrases):
    for j, phrase in enumerate(phrases):
        text(995, y+(j-(len(phrases)-1)/2)*32, phrase, 22.5, INK, limit=1394)


def range_bar(y, title, values, color):
    text(467, y, title, 22.5, INK, limit=596)
    # Scale runs from zero to one bit. Only the observed range is colored.
    x = lambda v: 604 + 140*v
    line(x(0), y, x(1), y, LINE, 9)
    line(x(min(values)), y, x(max(values)), y, color, 9)
    text(934, y, f"{min(values):.3f}–{max(values):.3f}", 22.5,
         color, bold=True, anchor="right")


def loss_bar(y, name, nats, color):
    text(467, y, name, 22.5, INK, limit=596)
    line(605, y, 785, y, LINE, 10)
    line(605, y, 605+180*nats/.016, y, color, 10)
    text(934, y, f"{nats:.5f}", 22.5, color, bold=True, anchor="right")


def render():
    text(43, 42, "KAM    /    LEARNING THE GEOMETRY OF RETRIEVAL", 20, MINT, bold=True)
    text(42, 105, "When does memory improve a prediction?", 52, serif=True)
    for x, label in [(137, "Research branch"), (467, "Finding and control"), (995, "What this tells us")]:
        text(x, 174, label, 22, DIM, bold=True)
    dots = [286, 449, 612, 775]
    line(54, 148, 54, dots[-1]-49, LINE, 3)
    dot(54, 148, 7, INK)

    y = dots[0]
    row(y, MINT, "Representation", ["Four inputs", "Two fixed keys"])
    text(467, y-43, "Correct rankings", 21, DIM)
    for level, name, hits, score, color in [
        (y, "Product", PRODUCT, "4 of 4", MINT),
        (y+42, "Affine", AFFINE, "At most 3", DIM),
    ]:
        text(467, level, name, 22.5)
        for j in range(4):
            dot(619+40*j, level, 10, color if j < hits else PANEL,
                outline=color, weight=2.5)
        text(934, level, score, 22.5, color, bold=True, anchor="right")
    inference(y, ["A product fits all four rankings.", "The proof assumes additive",
                  "inputs and fixed keys."])

    y = dots[1]
    row(y, BLUE, "Evidence use", ["Current vs. past points", "48 SportSett games"])
    text(467, y-43, "Information about the swap, in bits", 21, DIM)
    range_bar(y, "Target", SWAP, BLUE)
    range_bar(y+42, "Sham", SHAM, DIM)
    inference(y, ["Both readers tracked the swap", "in either column order. Only two", "candidate values competed."])

    y = dots[2]
    row(y, GOLD, "Learning", ["Full vs. diagonal Fisher", "Reused FineWeb-Edu text"])
    text(467, y-43, "Full Fisher gain, millinats per token", 21, DIM)
    lower, mean, upper = FISHER
    x = lambda v: 504 + (v-lower)/(upper-lower)*374
    line(x(0), y-16, x(0), y+17, DIM, 2, linestyle=(0, (3, 2)))
    line(x(lower), y, x(upper), y, GOLD, 4)
    for v in (lower, upper):
        line(x(v), y-8, x(v), y+8, GOLD, 3)
    dot(x(mean), y, 9, GOLD, outline=PANEL, weight=2)
    for v, color in [(lower, DIM), (mean, GOLD), (upper, DIM)]:
        text(x(v), y+41, f"{v:+.3f}".replace("-", "−"), 21.5, color,
             bold=(v==mean), anchor="center")
    text(x(0), y+41, "0", 20, DIM, anchor="center")
    inference(y, ["The 95% interval crosses zero.", "A benefit over diagonal Fisher", "remains unresolved."])

    y = dots[3]
    row(y, CORAL, "Changing facts", ["Hidden source reliability", "Simulated audits"])
    text(467, y-43, "Extra loss over the oracle, in nats", 21, DIM)
    loss_bar(y, "Signed", SIGNED, CORAL)
    loss_bar(y+42, "GRU", GRU, DIM)
    inference(y, ["The signed gate led in simulation.", "A matched GRU led on 3,342", "real GDP revision pairs."])

    fig.canvas.draw()
    for obj, limit in labels:
        box = obj.get_window_extent().transformed(ax.transData.inverted())
        assert box.xmin > 0 and box.xmax < (limit or WIDTH), (obj.get_text(), box, limit)
    fig.savefig(Path(__file__).with_name("research-tree.png"), dpi=108,
                metadata={"Title": "KAM research tree", "Author": "KAM research"})
    plt.close(fig)


if __name__ == "__main__":
    render()
