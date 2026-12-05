"""Replay held predictions and draw month-weighted ECB diagnostics."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qualify import intake
from reference import logloss, probability, tape, weights

root = Path(__file__).resolve().parent
data = intake(root / "raw")
fits = json.loads((root / "selection.json").read_text())["fits"]
report = json.loads((root / "held.json").read_text())
records = []
for fold, fit in enumerate(fits):
    x, _, _, y, months = tape(data, fold, "test")
    geometry = x[:, :-7] @ np.asarray(fit["geometry"]["coefficients"])
    full = x @ np.asarray(fit["full"]["coefficients"])
    records.append(np.column_stack((months, y, geometry, full)))
months, y, geometry, full = np.concatenate(records).T
weights_all = weights(months)
colors = ["#626a7b", "#196889", "#b65536"]
fig, axes = plt.subplots(1, 3, figsize=(12.5, 4), layout="constrained")
fig.suptitle("Can past forecasting errors help on new ECB inflation revisions?", weight="bold",
             x=.02, ha="left")
first = axes[0]
labels = ["50/50", "Forecast geometry", "Plus past errors"]
losses = [report["scores"][f"{model}_nll"] for model in ("constant", "geometry", "full")]
first.barh(labels, losses, color=colors)
for j, value in enumerate(losses):
    first.text(value + .012, j, f"{value:.3f}", va="center", fontsize=10)
first.set(xlim=(0, .92), title="Held log loss", xlabel="Nats per pair · lower is better")
first.invert_yaxis()

second = axes[1]
second.plot([.5, 1], [.5, 1], linestyle="--", color=colors[0], linewidth=1.)
edges = np.linspace(.5, 1, 6)
for z, label, color in zip((geometry, full), labels[1:], colors[1:]):
    conf = probability(np.abs(z))
    correct = np.where(z > 0, y, np.where(z < 0, 1 - y, .5))
    points = []
    for lo, hi in zip(edges, edges[1:]):
        inside = (lo <= conf) & (conf < hi)
        if inside.any():
            w = weights_all[inside]
            points.append([np.average(v[inside], weights=w) for v in (conf, correct)])
    second.plot(*np.asarray(points).T, marker="o", linewidth=1.4, label=label, color=color)
second.set(xlim=(.49, 1), ylim=(.44, 1), title="Held calibration", xlabel="Mean confidence",
           ylabel="Fraction correct")
second.legend(frameon=False, fontsize=8, loc="upper left")

third = axes[2]
delta = logloss(geometry, y) - logloss(full, y)
years = months.astype(int) // 100
yearly = {year: float(delta[years==year] @ weights(months[years==year])) for year in np.unique(years)}
third.bar(list(yearly), list(yearly.values()), color=[colors[2] if x < 0 else colors[1] for x in yearly.values()])
third.axhline(0, color=colors[0], linewidth=1.)
third.axhline(report["gain"]["gain"], color="#322a3f", linestyle="--", label="Pooled mean")
third.set(xticks=list(yearly), title="Value of past errors by year", xlabel="Target year", ylabel="Log-loss reduction")
third.legend(frameon=False, fontsize=8, loc="upper left")

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.17)
fig.savefig(root / "ecb-source-history.png", dpi=190, facecolor="white")
(root / "by-year.json").write_text(json.dumps({str(k):v for k,v in yearly.items()}, indent=2) + "\n")
