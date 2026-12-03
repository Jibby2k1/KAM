"""Draw exact feasible region and nearest read for the registered antipodal witness."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--receipt", type=Path, default=Path(__file__).with_name("generated.safe.json"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    numbers = json.loads(args.receipt.read_text())["radial"]

    def center(key):
        a,b = map(float,numbers[key])
        return (a+b)/2

    b = np.linspace(-1,1,1000)
    ceiling=1-np.abs(b)
    lower=(1-b*b)/2
    fig, axis=plt.subplots(figsize=(7.8, 5.1),layout="constrained")
    axis.fill_between(b,0,lower,facecolor="#eee9f4",alpha=.95,label="Outside fixed-key dot region")
    axis.fill_between(b,lower,ceiling,facecolor="#d2e7ed",alpha=.95,label="Attainable with fixed dot keys")
    axis.plot(b,lower,color="#3c6780",linewidth=2)
    axis.plot(b,ceiling,color="#626171",linewidth=1,linestyle="dashed")
    input_xy=(center("radial_b"),center("radial_s"))
    nearest=(center("closest_l2_b"),center("closest_l2_s"))
    axis.plot([input_xy[0],nearest[0]],[input_xy[1],nearest[1]],color="#9e4257",linewidth=1)
    axis.scatter(*input_xy,color="#9e4257",label="Radial write",marker="o",zorder=4)
    axis.scatter(*nearest,color="#306476",label="Nearest dot write",marker="D",zorder=4)
    axis.set(xlim=(-1.025,1.025),ylim=(0,1.02), xlabel="Signed y mean, b",ylabel="Total x-axis mass, s")
    axis.set_aspect("equal",adjustable="box")
    axis.set_title("Fixed keys restrict the possible writes",loc="left",weight="bold",pad=12)
    axis.legend(loc="upper left",bbox_to_anchor=(1.0,.95),frameon=False,borderaxespad=.3)
    for spine in ("top","right"):
        axis.spines[spine].set_visible(False)
    fig.savefig(args.output,dpi=184,facecolor="white",bbox_inches="tight",pad_inches=.12,metadata={"Software":"KAM fixed-key functional replay"})


if __name__=="__main__":
    main()
