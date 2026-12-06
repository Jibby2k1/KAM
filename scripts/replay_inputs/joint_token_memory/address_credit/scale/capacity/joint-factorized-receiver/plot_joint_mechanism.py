"""Audit the shortlist exchange and plot where the readout interaction resides."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = ("factorized", "mixture")
WIDTHS = (192, 288)
SEEDS = (220517, 220531, 220549)
COLORS = ("#177c70", "#a45131", "#536b87")
INK = "#243a4b"
BG = "#f7f8f4"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(root, crossover):
    seal = digest(root/"JOINT_TRAIN_SEAL.json")
    assert crossover["seal"] == seal
    inputs = {k: digest(root/name) for k, name in (
        ("exchange", "replay_joint_shortlist_patch.py"), ("boundary", "trace_joint_boundary.py"))}
    loc, geometry = {}, {}
    f, m = ARMS
    for w in WIDTHS:
        table = []
        traces = []
        for i, seed in enumerate(SEEDS):
            patch = read(root/"joint_shortlist_patch"/f"{w}-{seed}.json")
            boundary = read(root/"joint_boundary"/f"{w}-{seed}.json")
            for receipt, kind in ((patch, "exchange"), (boundary, "boundary")):
                assert (receipt["width"], receipt["seed"], receipt["seal"], receipt["code"]) == (
                    w, seed, seal, inputs[kind])
                assert receipt["source"] == "archival-validation"
            assert patch["targets"] == 32768
            for stage in patch["stages"].values():
                for body in ARMS:
                    for receiver in ARMS:
                        data = np.asarray(stage["paired_windows"][body][receiver])
                        assert data.shape == (256, 8) and (data[:, :4].sum(1) == 128).all()
                        loss = stage["nll"][body][receiver]
                        np.testing.assert_allclose(data[:, 4:].sum()/32768, loss[m]-loss[f],
                                                   rtol=0, atol=1e-12)
            y = patch["stages"]["2048"]["nll"]
            readout = {b:{d:y[b][m][d]-y[b][f][d] for d in ARMS} for b in ARMS}
            ff,fm,mf,mm = (readout[b][d] for b,d in ((f,f),(f,m),(m,f),(m,m)))
            total = ff-mm
            package = ((ff-fm)+(mf-mm))/2
            recipient = ((ff-mf)+(fm-mm))/2
            np.testing.assert_allclose(total, package+recipient, rtol=0, atol=1e-12)
            np.testing.assert_allclose(total, crossover["widths"][str(w)]["interaction"][i][-1],
                                       rtol=0, atol=5e-6)
            table.append(dict(seed=seed, total=total, package=package, recipient=recipient,
                              readout=readout))
            assert boundary["windows"] == 64
            for results in boundary["results"].values():
                for step in results.values():
                    for band in step.values():
                        assert band["targets"] == 8192
                        assert 0 <= band["certified"] <= band["exact_retention"] <= band["mean_slot_overlap"] <= 1
                        assert 0 <= band["recovered"] <= band["eligible"] <= 8192
            traces.append(boundary["results"])
        loc[str(w)] = table
        geometry[str(w)] = traces
    return dict(seal=seal, seeds=SEEDS, code=inputs, interaction=loc, geometry=geometry)


def plot(data, dest):
    fig, (a,b) = plt.subplots(1,2,figsize=(11.9,5.1),facecolor=BG)
    fig.subplots_adjust(left=.094,right=.967,top=.735,bottom=.22,wspace=.35)
    fig.text(.065,.925,"Which part of the trained state matters for the readout?",
             weight="bold",fontsize=18,color=INK)
    fig.text(.065,.852,"Archived validation only · dots show the three matched seeds",
             fontsize=10,color=INK)
    for ax in (a,b):
        ax.set_facecolor(BG)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#dce8e3",lw=.8)
        ax.set_axisbelow(True)
    for i,(key,label,color) in enumerate(zip(("total","package","recipient"),
           ("Full interaction","Shortlist IDs and votes","Remaining recipient state"),COLORS)):
        for j,w in enumerate(WIDTHS):
            vals = np.array([row[key]*1000 for row in data["interaction"][str(w)]])
            x = j+(i-1)*.24
            a.bar(x,vals.mean(),width=.19,color=color,alpha=.68,label=label if j==0 else None)
            a.scatter(x+np.array([-.039,0,.039]),vals,c=color,s=15,zorder=3)
    a.set_title("Readout interaction after the swap",loc="left",weight="bold",color=INK)
    a.set_xticks((0,1),labels=("Width 192","Width 288"))
    a.set_ylabel("Interaction (millinats/token)")
    a.axhline(0,color="#8aa2a2",lw=.8)
    for i,(key,label) in enumerate((("exact_retention","All slots unchanged"),
                                    ("mean_slot_overlap","Share of slots unchanged"))):
        for j,band in enumerate(("near","far")):
            vals = [100*trace[arm]["2048"][band][key] for w in WIDTHS
                    for trace in data["geometry"][str(w)] for arm in ARMS]
            b.bar(j+(i-.5)*.30,np.mean(vals),width=.25,color=COLORS[i],alpha=.68,
                  label=label if j==0 else None)
            b.vlines(j+(i-.5)*.30,min(vals),max(vals),colors=COLORS[i],lw=1.5)
    b.set_title("How the actual shortlist changes",loc="left",weight="bold",color=INK)
    b.set_xticks((0,1),labels=("Nearby","Distant"))
    b.set_ylabel("Retention from initialization (%)")
    a.legend(loc="upper center",bbox_to_anchor=(.5,-.11),frameon=False,fontsize=8)
    b.legend(loc="upper center",bbox_to_anchor=(.5,-.11),frameon=False,fontsize=8)
    fig.savefig(dest,dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt_root", type=Path)
    p.add_argument("crossover", type=Path)
    p.add_argument("summary", type=Path)
    p.add_argument("image", type=Path)
    a = p.parse_args()
    data = analyze(a.receipt_root,read(a.crossover))
    a.summary.write_text(json.dumps(data,indent=2)+"\n")
    plot(data,a.image)
