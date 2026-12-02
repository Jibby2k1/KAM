"""Draw the frozen primary MASH-QA midpoint diagnostic from its public aggregate."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
INK = "#213447"
LIGHT_GRID = "#d7e1ea"
COLORS = {
    "original": "#275b80",
    "midpoint": "#168777",
    "imbalance": "#76c4a9",
    "wrong": "#d28160",
    "tie": "#a493b3",
}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, nargs="?", default=HERE / "mashqa-shared-bias.png")
    args = cli.parse_args()
    receipt = json.loads((HERE / "receipts/grade-official-test.safe.json").read_text())
    report = receipt["source_stratum_results"]["all_components"]["scores"]
    assert receipt["primary_role"] and report["components"] == 411
    methods = [("hybrid", "Tuned hybrid"), ("permuted", "Permuted labels"), ("true", "Rank 16")]
    position = range(len(methods))

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.labelcolor": INK,
                         "axes.titlecolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK}):
        fig, (strict, failure) = plt.subplots(1, 2, figsize=(10.9, 4.9), dpi=180)
        fig.suptitle("What a shared key bias can repair", fontsize=20, fontweight="bold", x=0.06,
                     y=0.97, ha="left")
        fig.text(0.06, 0.884, "MASH-QA · 411 held document components", fontsize=11)
        fig.subplots_adjust(left=0.07, right=0.975, bottom=0.23, top=0.745, wspace=0.26)
        for key, offset, color, label in [
            ("original_macro_metrics", -0.17, COLORS["original"], "Original scores"),
            ("midpoint_macro_metrics", 0.17, COLORS["midpoint"], "Both queries available"),
        ]:
            values = [100 * report["method_metrics"][m][key]["strict_exclusive"] for m, _ in methods]
            bars = strict.bar([i + offset for i in position], values, 0.31, color=color, label=label)
            strict.bar_label(bars, labels=[f"{x:.1f}%" for x in values], padding=3, fontsize=10)
        strict.set_title("Both evidence rankings correct", loc="left", pad=11, fontweight="bold")
        strict.set_ylim(0, 66)
        strict.set_yticks([0, 20, 40, 60], ["0%", "20%", "40%", "60%"])
        strict.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2, frameon=False, fontsize=9.0,
                      columnspacing=1.25)

        left = [0.0] * len(methods)
        failure_categories = [
            ("Original strict pass", COLORS["original"], ("original_strict",), "white"),
            ("Shared bias can repair", COLORS["imbalance"], ("imbalance_original_negative", "imbalance_original_zero"), INK),
            ("Wrong direction", COLORS["wrong"], ("direction_wrong",), "#172d3d"),
            ("Exact zero gap", COLORS["tie"], ("direction_tied",), INK),
        ]
        for label, color, keys, font_color in failure_categories:
            fields = [report["method_metrics"][m]["case_fraction_of_all_trials"] for m, _ in methods]
            values = [100 * sum(f[k] for k in keys) for f in fields]
            failure.bar(position, values, width=0.64, bottom=left, color=color, label=label)
            for i, (current, value) in enumerate(zip(left, values, strict=True)):
                if value >= 7:
                    failure.text(i, current + value / 2, f"{value:.1f}%", ha="center", va="center",
                                 fontsize=10, color=font_color)
            left = [old + value for old, value in zip(left, values, strict=True)]
        failure.set_title("Strict outcomes and failure modes", loc="left", pad=11, fontweight="bold")
        failure.set_ylim(0, 105)
        failure.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        failure.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2, frameon=False, fontsize=9.0,
                       columnspacing=1.25)

        for ax in (strict, failure):
            ax.set_xticks(position, [label for _, label in methods])
            ax.set_axisbelow(True)
            ax.grid(axis="y", lw=0.7, color=LIGHT_GRID)
            ax.tick_params(length=0, pad=7)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(LIGHT_GRID)
        fig.text(0.06, 0.025, "Fitted results average five seeds. The diagnostic uses both queries to form the same key offset.",
                 fontsize=9, color="#496078")
        fig.savefig(args.output, facecolor="white", metadata={"Title": "What a shared key bias can repair"})
        plt.close(fig)


if __name__ == "__main__":
    main()
