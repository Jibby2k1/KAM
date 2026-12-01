"""Plot the fixed-read retention tradeoffs from the signed generated result files."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(output):
    work = Path(__file__).resolve().parent
    root = work.parents[2]
    receipts = root / "results/general_benchmarks_evidence_loss"
    ranks = json.loads((receipts / "ld-generated-fixed-read-projection-generalization.json").read_bytes())
    optimum = json.loads(gzip.decompress((receipts / "ld-generated-fixed-read-minimum-norm-budget.json.gz").read_bytes()))
    floor = json.loads((work / "lower-bound-audit.json").read_bytes())
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#23344e",
                         "axes.edgecolor": "#a9b4c3", "xtick.color": "#23344e", "ytick.color": "#23344e",
                         "axes.titleweight": "bold", "figure.facecolor": "white"}):
        fig, (before, after) = plt.subplots(1, 2, figsize=(10.3, 3.8), layout="constrained")
        fig.suptitle("Retaining more old reads reduces the speedup",
                     fontsize=15, fontweight="bold", color="#172741")
        rank_grid = [4, 8, 16, 24, 32]
        rms = [ranks["median_by_scope"][str(r)]["projected_old_outputs"]["fresh_old_same_union_rms_delta"] for r in rank_grid]
        before.plot(rank_grid, rms, "o-", color="#236f9a", lw=2, label="Projection")
        before.axhline(0, color="#64748b", linestyle="--", lw=1.5, label="Address freeze")
        before.legend(loc="lower left", bbox_to_anchor=(0, .06), frameon=False, fontsize=8)
        before.set(title="Fresh reads on the same old addresses", xlabel="Rank of protected old-read span",
                   ylabel="Median old-output drift (RMS)", xticks=rank_grid, ylim=(-.015, .26))

        chosen_caps = [0, .01, .05, .1, .25]
        selected = [row for row in optimum["groups"] if row["count"] == 16 and row["cap"] in chosen_caps]
        after.axhline(44, color="#64748b", linestyle="--", lw=1.5, label="Address freeze")
        after.plot(chosen_caps, [row[3] for row in floor["one_novel_of_eight"][:-1]], "--", color="#5c387c",
                   lw=1.5, label="Best possible in relaxed problem")
        after.plot(chosen_caps, [row["blend"] for row in selected], "o-", color="#236f9a", lw=1.8, label="Blend")
        after.scatter(chosen_caps, [row["minimum"] for row in selected], color="#138573", s=37, marker="x",
                      lw=1.8, zorder=3, label="Certified minimum norm")
        after.set(title="Guarantee on every uniform old read", xlabel="Maximum allowed old-output drift",
                  ylabel="Steps to 1% new residual", ylim=(21.5, 46.0),
                  xticks=[0, .05, .10, .15, .20, .25])
        after.legend(loc="lower left", frameon=False, fontsize=8)
        for axis in (before, after):
            axis.grid(axis="y", color="#e5eaf1", linewidth=.8)
            axis.set_axisbelow(True)
        fig.savefig(output, dpi=165)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
