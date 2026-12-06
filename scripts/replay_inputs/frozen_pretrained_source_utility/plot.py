"""Plot the prespecified likelihood endpoints and candidate-rank geometry."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROLES = ("test", "book", "fr")
TITLES = ("Web", "Books", "Federal Register")
COLORS = {"local": "#899394", "lexical": "#756980", "oracle": "#bc865e",
          "full": "#273d53", "query": "#684e85", "source": "#137785"}


def draw(panel, output):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12.5, 4), layout="constrained")
    for offset, arm in ((-.19, "lexical"), (0., "oracle"), (.19, "full")):
        delta = [panel[k]["metrics"]["local"]["mean"] - panel[k]["metrics"][arm]["mean"]
                 for k in ROLES]
        a.bar(np.arange(3) + offset, delta, width=.17, color=COLORS[arm], label=arm.capitalize())
    a.set(title="Headroom beyond the local model", ylabel="NLL saved (nats per token)",
          xticks=range(3), xticklabels=TITLES)
    a.axhline(0, color="#9a9ea0", linewidth=.8)
    a.legend(frameon=False)

    for j, role in enumerate(ROLES):
        for offset, arm in ((-0.13, "query"), (.13, "lexical")):
            m = panel[role]["metrics"][f"source_over_{arm}"]
            color = COLORS[arm]
            b.hlines(j+offset, *m["seed_and_group_ci"], color=color, alpha=.26, lw=5)
            b.hlines(j+offset, *m["ci"], color=color, lw=1.6)
            b.scatter(m["mean"], j+offset, color=color, s=19,
                      label=f"vs. {arm}" if j == 0 else None)
    b.axvline(0, color="#555f65", linewidth=.8)
    b.axvline(.002, color="#899394", linewidth=.8, linestyle="--", label="Advancement margin")
    b.set(title="Source-aware head’s gain", xlabel="NLL saved (nats per token)",
          yticks=range(3), yticklabels=TITLES, ylim=(2.5, -.5))
    b.legend(frameon=False, fontsize=8)

    for j, role in enumerate(ROLES):
        cosine = [row["score_cosine"] for row in panel[role]["geometry"]]
        c.scatter(np.full(3, j)+np.array([-.13, 0., .13]), cosine, color=COLORS["source"], s=28)
    c.set(title="Learned score similarity", ylabel="Centered cosine across candidates",
          xticks=range(3), xticklabels=TITLES, ylim=(-1.03, 1.03))
    c.axhline(0, color="#9a9ea0", linewidth=.8)
    for axis in (a, b, c):
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=180, facecolor="white")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(json.loads(args.result.read_text())["panels"], args.output)
