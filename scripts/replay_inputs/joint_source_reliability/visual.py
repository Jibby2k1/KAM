"""Plot predictive learning and the geometry of one frozen held trajectory."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
report = json.loads((root / "learning.json").read_text())["panels"]
ages = [0,32,64,128,256]
palette = {"joint":"#156a85", "factorized":"#a64f36", "gru":"#695582"}
fig, axes = plt.subplots(2, 3, figsize=(13, 7.1), layout="constrained")
fig.suptitle("Learning when the same error can affect two sources", x=.025, ha="left", weight="bold")
for i, (panel, label) in enumerate([("nominal", "Fresh episodes"),
                                    ("composition", "Unseen badge pair"),
                                    ("shifted", "Unseen pair and slower error shifts")]):
    ax = axes[0, i]
    for label_arm, arm in [("Joint", "joint"), ("Factorized", "factorized"), ("GRU", "gru")]:
        points = [report[panel][str(age)]["regret"][arm] for age in ages]
        ax.plot(ages, points, "o-", color=palette[arm], label=label_arm)
    ax.set(title=label, xlabel="Optimizer updates", xticks=ages)
    ax.axhline(0., color=".55", ls="--")
axes[0,0].set(ylabel="Expected regret (nats/step)")
axes[0,0].legend(frameon=False, fontsize=9)

trajectory = report["composition"]["256"]["models"]["joint"][0]["example"]
before = np.asarray(trajectory["before"])
state = np.asarray(trajectory["state"])
step = np.arange(1, len(state)+1)
audit = np.asarray(trajectory["orientation_audit"]) != 0
cov = state[:,2] - state[:,0]*state[:,1]
learned = (state[:,0] + 1) / 2
for ax in (axes[1,0], axes[1,1]):
    for x in step[audit]:
        ax.axvspan(x-.22, x+.22, color="#d1dde1", alpha=.6)
axes[1,0].plot(step, learned, color=palette["joint"], label="Joint")
axes[1,0].plot(step, trajectory["drop"], color=palette["factorized"], label="Cross moment removed")
axes[1,0].plot(step, trajectory["oracle"], color=".45", ls="--", label="Exact filter")
axes[1,0].set(title="Truth prediction on a held episode", xlabel="Observation packet", ylabel="P(truth is positive)")
axes[1,0].legend(frameon=False, fontsize=8)

ax = axes[1,1]
ax.plot(step, state[:,1], color="#453e62", label="Common orientation mean")
ax.plot(step, cov, color="#3c7d64", label="Truth–orientation covariance")
ax.set(title="State behind the same prediction", xlabel="Observation packet", ylabel="Signed state coordinate",
       ylim=(-1,1))
ax.legend(frameon=False, fontsize=8, loc="lower left")
ax.axhline(0., color=".55", lw=.7)

ax = axes[1,2]
prior_cov = before[:,2]-before[:,0]*before[:,1]
change = learned - np.asarray(trajectory["drop"])
for subset,label,color in [(np.asarray(trajectory["orientation_audit"])>0, "Positive audit", "#3c7d64"),
                           (np.asarray(trajectory["orientation_audit"])<0, "Negative audit", "#b46c47"),
                           (~audit, "No audit", "#696275")]:
    ax.scatter(prior_cov[subset],change[subset], label=label, color=color, s=25)
ax.axhline(0., color=".55", lw=.7)
ax.axvline(0., color=".55", lw=.7)
ax.set(title="What an audit does to truth belief", xlabel="Covariance before audit",
       ylabel="Joint minus projected probability")
ax.legend(frameon=False, fontsize=8)
for ax in axes.flat:
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(alpha=.17)
fig.savefig(root / "joint-reliability-learning.png", dpi=190, facecolor="white")
