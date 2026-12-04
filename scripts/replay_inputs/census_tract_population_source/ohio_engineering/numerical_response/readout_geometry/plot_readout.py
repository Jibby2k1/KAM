"""Plot exact conditional rankings and native probability for both letter inventories."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np


PIN = "789ecc4065f0a615cbe9691ae54011dd04c07b41e5ce06145ff543d95fce7f7c"
INK, SUBTLE = "#1e2a3a", "#536479"
CELLS = (("empty_bare", "empty_space"), ("prefill_bare", "prefill_space"))
PALETTE = LinearSegmentedColormap.from_list("readout", ("#edf4f7", "#a3d1cd", "#00766c"))


def cells(axis, title, inputs, numbers, first_label, second_label, limits, *, row_labels):
    axis.imshow(numbers, vmin=limits[0], vmax=limits[1], cmap=PALETTE, aspect="auto", interpolation="nearest")
    axis.set_title(title, loc="left", fontsize=15, color=INK, fontweight="bold", pad=15)
    axis.set_xticks(range(2), ("Bare letters", "Space-prefixed letters"))
    axis.set_yticks(range(2), ("Empty reply", "Starts with “Answer:”") if row_labels else ("", ""))
    axis.tick_params(length=0, pad=8, labelcolor=INK, labelsize=11)
    axis.axvline(.5, color="white", linewidth=2.4)
    axis.axhline(.5, color="white", linewidth=2.4)
    normalize = Normalize(*limits, clip=True)
    for row in range(2):
        for col in range(2):
            point = inputs[row][col]
            color = "white" if normalize(numbers[row, col]) > .91 else INK
            axis.text(col, row-0.08, first_label(point), ha="center", va="center", fontsize=21,
                      fontweight="bold", color=color)
            axis.text(col, row+0.18, second_label(point), ha="center", va="center", fontsize=9.5, color=color)
    for spine in axis.spines.values():
        spine.set_visible(False)


def display_natural_probability(point):
    value = point["inventory_mass"]
    if value >= 0.999:
        return f"{100*value:.4f}%"
    if value >= .001:
        return f"{100*value:.2f}%"
    mantissa, exponent = f"{value:.2e}".split("e")
    return "$" + mantissa + r"\times 10^{" + str(int(exponent)) + "}$"


def plot(result, output):
    values = [[result["cells"][name] for name in row] for row in CELLS]
    strict = np.array([[cell["strict"]/cell["views"] for cell in row] for row in values])
    mass = np.log10([[cell["inventory_mass"] for cell in row] for row in values])
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.8, 4.65), facecolor="white")
    figure.subplots_adjust(left=.192, right=.974, bottom=.23, top=.70, wspace=.22)
    figure.text(.046, .928, "Ranking an option and actually producing it",
                fontsize=21, color=INK, fontweight="bold")
    figure.text(.046, .851, "Untouched Llama on the same 864 Ohio views · both inventories read from the same vocabulary logits",
                fontsize=11, color=SUBTLE)
    cells(left, "A  Correct among the three letters", values, strict,
          lambda point: f"{100*point['strict']/point['views']:.1f}%",
          lambda point: f"{point['strict']}/{point['views']} strictly correct", (.48, 1), row_labels=True)
    cells(right, "B  Probability on those letters", values, mass, display_natural_probability,
          lambda point: f"{point['unrestricted_gold']}/{point['views']} unrestricted correct",
          (-11.0, 0.0), row_labels=False)
    figure.text(.046, .068, "Panel B color uses a log scale. A prefix can increase the winning margin even "
                "for letters the model rarely produces.", fontsize=9.3, color=SUBTLE)
    figure.savefig(output.with_suffix(".png"), dpi=174, metadata={"Software": "KAM figure replay"})
    figure.savefig(output.with_suffix(".pdf"), metadata={"Title": "Ohio score ranking and inventory mass",
                                                        "CreationDate": None, "ModDate": None})
    plt.close(figure)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("grade", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    raw = args.grade.read_bytes()
    if sha256(raw).hexdigest() != PIN:
        raise ValueError("expected the exact independent Ohio aggregate")
    plot(json.loads(raw), args.output)


if __name__ == "__main__":
    main()
