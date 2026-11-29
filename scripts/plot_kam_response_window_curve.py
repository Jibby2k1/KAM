#!/usr/bin/env python3
"""Plot paired query-window quality, device time and held-out perplexity."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


POLICIES = ("protected", "tail-32", "tail-256", "flash")
LABELS = ("Protected", "32-query Flash", "256-query Flash", "Full Flash")
COLORS = ("#526885", "#0b7778", "#87571d", "#3b4379")


def render(source, destination):
    report = json.loads(source.read_bytes())
    assert report["protocol"] == "kam-native-response-wide-tail-flash-v1"
    latency = report["timing"]["padded"]["latency_seconds_p50_p95"]
    quality = report["quality"]["all"]["metrics"]
    language = report["language"]["results"]["8192"]["1024"]["perplexity"]
    ink, muted = "#19283a", "#53657d"
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink, "xtick.color": muted,
                        "ytick.color": muted, "axes.labelcolor": muted})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.1, 5.25), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=.106, right=.94, bottom=.23, top=.72, wspace=.43)
    fig.text(.037, .936, "Selective Flash response windows", size=21, weight="bold")
    fig.text(.038, .875, "Same three balanced Llama-3 8B checkpoints  ·  RTX PRO 6000  ·  8K context", color=muted, size=10.5)
    x = [latency[p][0] for p in POLICIES]
    y = [100 * quality[p]["answer_em_present"]["mean"] for p in POLICIES]
    left.plot(x, y, color="#c5d0dc", linewidth=1.4, zorder=1)
    for i, (name, color) in enumerate(zip(LABELS, COLORS, strict=True)):
        left.scatter(x[i], y[i], s=52, color=color, zorder=2)
        left.annotate(f"{name}  {y[i]:.1f}%", (x[i], y[i]), xytext=((-6, 8) if i == 3 else (7, -7)),
                      textcoords="offset points", ha="right" if i == 3 else "left", color=color, fontsize=8.5,
                      weight="bold")
    left.set(xlabel="Median first-token prefill (seconds, batch of four)", ylabel="Intact exact match (%)",
             xlim=(1.59, 1.79), ylim=(8, 42))
    left.set_title("Native MuSiQue with the same visible evidence", loc="left", size=11.5, weight="bold", pad=12)
    left.set_xticks([1.60, 1.65, 1.70, 1.75])
    left.grid(color="#e2e8ef", linewidth=.75)

    for i, (p, color) in enumerate(zip(POLICIES, COLORS, strict=True)):
        value = language[p]
        right.scatter(value, i, s=52, color=color, zorder=2)
        right.annotate(f"{value:.3f}", (value, i), xytext=(8, 0), textcoords="offset points",
                       va="center", color=color, fontsize=9, weight="bold")
    right.set_yticks(list(range(4)), LABELS)
    right.invert_yaxis()
    right.set(xlabel="Perplexity over the final 1,024 targets", xlim=(10.25, 12.22))
    right.set_xticks([10.5, 11.0, 11.5, 12.0])
    right.set_title("Independent PG-19 book evaluation", loc="left", size=11.5, weight="bold", pad=12)
    right.grid(axis="x", color="#e2e8ef", linewidth=.75)
    for ax in (left, right):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_axisbelow(True)
    fig.text(.038, .07, "MuSiQue uses 116 paired questions. Perplexity uses 23 held-out books. Timing includes the vocabulary projection.",
             color=muted, size=8.7)
    fig.savefig(destination, dpi=185, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    p.add_argument("image", type=Path)
    a = p.parse_args()
    render(a.summary, a.image)
