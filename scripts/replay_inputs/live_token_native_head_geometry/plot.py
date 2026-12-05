"""Draw fixed-age native evidence score geometry using only approved aggregates."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, GRAY, TEAL, ORANGE = "#182e43", "#626f81", "#007f88", "#cb531e"


def base(figure, x, y, title, subtitle):
    figure.text(x, y, title, color=INK, fontsize=17, weight="bold", va="top")
    figure.text(x, y - .049, subtitle, color=GRAY, fontsize=9.5, va="top")


def plot(data, cohort, output):
    results = data["cohorts"][cohort]
    fits = list(results["trajectories"].values())
    arms = data["arms"]
    early, late = map(str, (data["ages"][0], data["ages"][-1]))
    layers = data["layers"]
    first = fits[0]["arms"]["top4-silu"]
    maps = [np.asarray(first[age]["density_counts_min_five"], dtype=float).T for age in (early, late)]
    vmax = max(np.nanmax(panel) for panel in maps)
    changes = [np.mean([np.subtract(fit["arms"][arm][late]["site_mean"],
                                    fit["arms"][arm][early]["site_mean"]) for fit in fits], axis=0)
               for arm in arms]
    paired = np.asarray(results["endpoint_pair_change"]["mean"])
    np.testing.assert_allclose(paired, changes[1] - changes[0], atol=1e-13, rtol=0)

    fig, panels = plt.subplots(2, 3, figsize=(12, 8.35))
    fig.subplots_adjust(left=.08, right=.94, top=.82, bottom=.14, wspace=.43, hspace=.54)
    base(fig, .07, .97, "Where does Llama rank the evidence during training?",
         f"{results['families']} held {cohort} 2Wiki families, with both answer orders.")
    for ax, matrix, age in zip(panels[0, :2], maps, (early, late), strict=True):
        image = ax.imshow(matrix, extent=[0, 1, 0, 1], origin="lower", vmin=0, vmax=vmax,
                          cmap="PuBu", interpolation="nearest")
        ax.plot((0, 1), (0, 1), ls=":", color=GRAY, lw=1)
        ax.set(title=f"SiLU rank map · update {age}", xlabel="Mean in layers 7 and 15",
               ylabel="Mean in layers 23 and 31", xticks=[0, .5, 1], yticks=[0, .5, 1])
    fig.colorbar(image, ax=list(panels[0, :2]), shrink=.78, fraction=.04, pad=.02, label="Families per bin")

    ax = panels[0, 2]
    radii = data["radii"]
    for arm, color in zip(arms, (TEAL, ORANGE), strict=True):
        for age, linestyle in ((early, "--"), (late, "-")):
            curves = [fit["arms"][arm][age]["connectivity"]["components_per_family"] for fit in fits]
            label = f"{'Linear' if arm.endswith('linear') else 'SiLU'} · {age}"
            ax.plot(radii, np.mean(curves, axis=0), label=label, color=color, ls=linestyle, lw=1.7)
    ax.set(title="Connectivity in all 16 head coordinates",
           xlabel="Distance / initial linear RMS", ylabel="Components per family")
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    limit = max(np.abs(matrix).max() for matrix in (*changes, paired)) * 100
    names = ("Linear · shift from update 64", "SiLU · shift from update 64", "Paired shift · SiLU minus linear")
    for ax, matrix, title in zip(panels[1], (*changes, paired), names, strict=True):
        out = ax.imshow(matrix * 100, vmin=-limit, vmax=limit, cmap="RdBu", interpolation="nearest")
        ax.set(title=title, xlabel="Head slot", ylabel="Adapter layer",
               xticks=range(4), yticks=range(4), yticklabels=layers)
        for (i, j), value in np.ndenumerate(matrix * 100):
            label = "0.0" if abs(value) < .05 else f"{value:+.1f}"
            ax.text(j, i, label, ha="center", va="center", fontsize=8,
                    color="white" if abs(value) > .60 * limit else INK)
    fig.colorbar(out, ax=list(panels[1]), shrink=.78, fraction=.04, pad=.02, label="Rank change (pp)")
    fig.text(.07, .062,
             "Density shows the first paired fit, with fewer than five families per bin suppressed. Rank maps and connectivity curves average the three fixed fits.",
             color=GRAY, fontsize=8.6)
    for extension in ("png", "pdf"):
        fig.savefig(output.with_suffix("." + extension), dpi=165,
                    metadata={"CreationDate": None} if extension == "pdf" else None)
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cohort", choices=("unlinked", "linked"), default="unlinked")
    args = parser.parse_args()
    plot(json.loads(args.source.read_bytes()), args.cohort, args.output)
