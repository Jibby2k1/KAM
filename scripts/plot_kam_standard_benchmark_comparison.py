"""Render the matched headline benchmark comparison from the public scorecard."""
from argparse import ArgumentParser
from pathlib import Path
import re

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


ENDPOINTS = (
    ("HumanEval", "Pass@1", 0), ("MBPP", "Pass@1", 0),
    ("GPQA Diamond", "Accuracy", 0), ("MMLU", "Accuracy", 0),
    ("GSM8K", "Marked exact match", 0), ("MATH-500", "Math equivalence", 0),
    ("DROP number-only fresh", "Number-only exact match", 0), ("SciFact", "Macro F1", 0),
    ("TabFact Test-small", "Pooled accuracy", 0),
    ("ANLI R3", "Pooled accuracy", 0), ("HellaSwag", "Normalized accuracy", 0),
    ("LongBench v2", "8K-capped accuracy", 0), ("RULER MultiKey-3, 8K", "Official UUID recall", 0),
    ("LAMBADA OpenAI", "Full-context word accuracy", 0),
)


def scorecard_rows(path):
    text = path.read_text().split("## Matched Llama 3 benchmark results", 1)[1].split("\n### ", 1)[0]
    rows = {}
    for match in re.finditer(r"^\| \[([^\]]+)\]\([^)]+\) \| ([^|]+) \| ([^|]+) \| ([^|]+) \| ([^|]+) \|", text, re.M):
        benchmark, registered, *scores = match.groups()
        if "↑" in registered:
            assert benchmark not in rows
            rows[benchmark] = [[float(value.strip().removesuffix("%")) for value in entry.split("/")] for entry in scores]
    return [(name, metric, *(row[choice] for row in rows[name])) for name, metric, choice in ENDPOINTS]


def render(source, output):
    rows = scorecard_rows(source)
    paper = "#fffdfa"
    fg, muted = "#20293c", "#526276"
    positive, negative = "#00685b", "#a34524"
    fig = plt.figure(figsize=(10.8, 6.45 + .35 * (len(rows) - 11)), facecolor=paper)
    grid = fig.add_gridspec(1, 2, width_ratios=(1.30, 1), left=.072, right=.952,
                            bottom=.16, top=.778, wspace=.06)
    table, graph = (fig.add_subplot(grid[0, col]) for col in (0, 1))
    fig.text(.072, .923, "Where the matched adapters differ", fontsize=25, weight="bold", color=fg)
    fig.text(.072, .868, "KAM and dot share a frozen Llama 3 8B, training data, parameter count and three fit seeds",
             fontsize=11.5, color=muted)
    table.set_xlim(0, 1)
    table.set_ylim(len(rows) - .43, -.72)
    table.axis("off")
    table.text(0, -.88, "Benchmark · metric", color=muted, fontsize=10, weight="bold")
    for label, x in (("Untouched", .70), ("KAM", .85), ("Dot", .98)):
        table.text(x, -.88, label, color=muted, fontsize=9.5, weight="bold", ha="right")

    width = 4.1
    graph.set_xlim(-width, width)
    graph.set_ylim(table.get_ylim())
    graph.set_facecolor(paper)
    graph.set_yticks([])
    graph.xaxis.set_major_locator(MultipleLocator(1))
    graph.grid(axis="x", color="#e0e7eb", linewidth=.7)
    graph.set_axisbelow(True)
    graph.axvline(0, color="#8797a7", linewidth=1.2, zorder=1)
    graph.text(0, -.88, "KAM − dot (score points)", color=muted, fontsize=10, weight="bold", ha="center")
    graph.tick_params(axis="x", length=0, labelcolor=muted, pad=8)
    for spine in graph.spines.values():
        spine.set_visible(False)

    for index, (name, metric, untouched, kam, dot) in enumerate(rows):
        if index % 2 == 0:
            for axis in (table, graph):
                axis.axhspan(index - .43, index + .43, facecolor="#edf1f5", alpha=.57, zorder=0)
        table.text(.012, index - .07, name, color=fg, fontsize=10.1, va="center", weight="bold")
        table.text(.012, index + .27, metric, color=muted, fontsize=7.9, va="center")
        for x, score in ((.70, untouched), (.85, kam), (.98, dot)):
            table.text(x, index, f"{score:.2f}", color=fg, fontsize=9.7, ha="right", va="center")
        delta = kam - dot
        color = positive if delta >= 0 else negative
        graph.hlines(index, min(0, delta), max(0, delta), linewidth=2.5, color=color, zorder=3)
        graph.scatter(delta, index, s=32, color=color, zorder=4)
        graph.text(delta + (.17 if delta >= 0 else -.17), index, f"{delta:+.2f}", color=color,
                   fontsize=8.9, ha="left" if delta >= 0 else "right", va="center")

    fig.text(.072, .078, "Differences use the displayed rounded scores. The scorecard links to paired intervals and perplexity.",
             fontsize=9, color=muted)
    fig.savefig(output, dpi=170, facecolor=paper, metadata={"Title": "Matched Llama 3 benchmark comparison"})
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("scorecard", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.scorecard, args.output)
