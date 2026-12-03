"""Draw the equal-origin-curvature logistic construction from its sealed fit enclosures."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RECEIPT = ROOT / "scripts/replay_inputs/logistic_curvature_identification_lean/generated.safe.json"


def center(witness):
    return np.array([float(sum(map(Fraction, witness[axis]["rational_enclosure"])) / 2)
                     for axis in ("x", "y")])


def objective(x, y, kappa):
    z = kappa * (x + y)
    anchor = 2 / kappa**2 * (np.logaddexp(z, -z) - np.log(2))
    return (x*x + y*y)/2 + 16*np.logaddexp(0, -x/4) + 8*np.logaddexp(0, -y/4) + anchor


def draw(output):
    data = json.loads(RECEIPT.read_text())
    origin_curvature = [[float(Fraction(x)) for x in row] for row in data["same_initial_hessian"]]
    descent = np.array([float(Fraction(x)) for x in data["exact_positive_schedule_initial_descent"]])
    local = np.linalg.solve(origin_curvature, descent)
    x, y = np.meshgrid(np.linspace(-.18, 1.63, 320), np.linspace(-.52, 1.02, 280))
    background, ink, muted = "#fbfcfe", "#172334", "#52647a"
    plt.rcParams.update({"font.family":"DejaVu Sans", "text.color":ink, "axes.labelcolor":ink,
                         "xtick.color":muted,"ytick.color":muted})
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), facecolor=background, sharey=True)
    fig.subplots_adjust(left=.11,right=.96,bottom=.20,top=.75,wspace=.24)
    fig.text(.064, .91, "Same initial gradient and curvature, opposite fitted signs", fontsize=19, weight="bold")
    fig.text(.064, .85, "An exact two-coordinate ridge-logistic construction", fontsize=11.5, color=muted)
    for axis, kappa, color in zip(axes, (1, 4), ("#a94b36","#206e86"), strict=True):
        optimum = center(data["unique_fit_witnesses"][str(kappa)])
        level = objective(x,y,kappa) - objective(*optimum,kappa)
        axis.set_facecolor(background)
        axis.contour(x,y,level,levels=(.04,.12,.25,.48,.90),colors=(color,),alpha=.56,linewidths=1.15)
        axis.axhline(0,color="#8296ab",lw=1.05,ls="--")
        axis.annotate("",xy=(.33,.165),xytext=(0,0),
                      arrowprops={"arrowstyle":"->","color":"#52647a","lw":1.7})
        axis.scatter(*local, facecolor=background, edgecolor="#52647a",marker="D",s=40,zorder=4)
        axis.scatter(*optimum, color=color,s=52,zorder=5)
        side = 11 if kappa==1 else -72
        height = 12 if kappa==1 else 12
        axis.annotate(f"Fit {optimum[1]:+.3f}",xy=optimum,xytext=(side,height),
                      textcoords="offset points",fontsize=10,color=color,weight="bold")
        axis.set_title(f"Anchor scale κ = {kappa}",fontsize=13,fontweight="bold")
        axis.set_xlabel("First score weight x",fontsize=10)
        axis.set_aspect("equal")
        axis.grid(visible=True,color="#e9eef3",linewidth=.6,alpha=.8)
        axis.set(xlim=(-.18,1.63),ylim=(-.52,1.02))
        for spine in axis.spines.values():
            spine.set_color("#dce4ed")
    axes[0].set_ylabel("Held score weight y",fontsize=10)
    fig.text(.064,.078,"The outlined diamond marks the same local quadratic prediction in each panel.",
             color=muted,fontsize=9.5)
    fig.text(.064,.045,"The fitted dot uses the sealed rational enclosure. Contours show each exact objective up to a constant.",
             color=muted,fontsize=9.5)
    fig.savefig(output,dpi=180,facecolor=background)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    draw(parser.parse_args().output)
