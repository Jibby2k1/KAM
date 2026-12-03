"""Plot only the scope-checked aggregate of the crossed menu comparison."""
from argparse import ArgumentParser
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate", type=Path, default=Path(__file__).with_name("assessment.safe.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads(args.aggregate.read_text())
    assert receipt["families"] == 128 and receipt["decision"]["classification"] == "marginal-dominant"
    rows = receipt["estimates"]
    fig, axis = plt.subplots(figsize=(10.4, 4.7), layout="constrained")
    metrics = [
        ("gap", "Total midpoint deficit"),
        ("marginal_sum", "Two marginal effects"),
        ("marginal_a", "Displayed code rows"),
        ("marginal_b", "Other menu rows"),
        ("coupling", "Endpoint interaction"),
    ]
    for precision, label, color, marker, offset in (
        ("bf16", "BF16 physical write", "#284d98", "o", .12),
        ("fp32", "FP32 replay", "#a95b23", "D", -.12),
    ):
        for index, (metric, _) in enumerate(metrics):
            item = rows[f"{precision}:menu:{metric}"]
            point = item["point"]["logits"]
            lo, hi = (item["logits"] for item in item["paired_95"])
            axis.errorbar(point, len(metrics) - 1 - index + offset, xerr=[[point - lo], [hi - point]],
                          color=color, marker=marker, linestyle="none", capsize=3, markersize=5,
                          label=label if index == 0 else None)
    axis.axvline(0, color="#5a6574", linewidth=1)
    axis.set_xlim(-.095, 1.63)
    axis.set_yticks(list(reversed(range(len(metrics)))), [name for _, name in metrics])
    axis.set_xlabel("Signed change in two-code margin (logits)")
    axis.set_title("The displayed-code rows account for the midpoint deficit", loc="left", weight="bold", pad=12)
    axis.legend(loc="center", bbox_to_anchor=(.53, .53), frameon=False)
    axis.grid(axis="x", linestyle=":", color="#99a2af", alpha=.55)
    axis.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        axis.spines[spine].set_visible(False)
    axis.tick_params(axis="y", length=0)
    fig.savefig(args.output, dpi=180, facecolor="white", metadata={"Software":"KAM crossed menu replay"})


if __name__ == "__main__":
    main()
