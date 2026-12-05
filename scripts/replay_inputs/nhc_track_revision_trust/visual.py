"""Plot held calibration, provenance gains and matched-history interventions."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from reference import card, features, load, prob, swapped, weights, write


def predict(root, seal, row):
    models = json.loads(seal.read_bytes())
    tape = []
    for group in range(2):
        d = load(root, "test", group)
        rotations = dict(d)
        for k in ("quotes", "signed", "history"):
            rotations[k] = d[k][:, ::-1]
        m, matched = swapped(d)
        item = {"label": d["labels"], "storm": d["storm"], "matched": matched}
        for mode in ("audit", "blind"):
            _, _, scale, coefs = models[mode]
            seen = mode == "audit"
            x = features(d, seen)
            np.testing.assert_allclose(x, -features(rotations, seen), rtol=0, atol=1e-10)
            c = np.asarray(coefs[1-group])
            item[mode] = x @ c * scale
            if seen:
                item["delta"] = (prob(x @ c * scale) - prob(features(m, seen) @ c * scale))
        tape.append(item)
    v = {k: np.concatenate([t[k] for t in tape]) for k in tape[0]}
    y, storm = v["label"], v["storm"]
    stats = {}
    for mode in ("audit", "blind"):
        assert card(v[mode],y,storm) == row["all"]["scores"][mode]
        p = prob(v[mode])
        w = weights(storm)
        bins = []
        for low, high in zip(np.linspace(0., 1., 11)[:-1], np.linspace(0., 1., 11)[1:], strict=True):
            select = (p >= low) & (p < high)
            if select.any():
                local = w[select]
                bins.append({"mass":float(local.sum()), "confidence":float(np.average(p[select], weights=local)),
                             "frequency":float(np.average(y[select],weights=local)), "count":int(select.sum())})
        stats[mode] = bins
    swapped_moves = []
    for basin in ("al", "ep"):
        mask = np.char.startswith(storm,basin) & v["matched"]
        delta = abs(v["delta"])[mask]
        w = weights(storm[mask])
        swapped_moves.append((basin,[float(w @ (delta >= t)) for t in np.linspace(0,.15,31)]))
    return {"calibration":stats,"matched_swaps":dict(swapped_moves)}


def plot(report, aux, image):
    plt.rcParams.update({"font.family":"DejaVu Sans", "figure.facecolor":"#fcfbf7",
                         "axes.facecolor":"#fcfbf7", "axes.spines.top":False, "axes.spines.right":False})
    fig, (a, b, c) = plt.subplots(1,3,figsize=(13.6,4.55))
    fig.subplots_adjust(top=.73,bottom=.19,left=.065,right=.975,wspace=.39)
    fig.text(.064,.94,"Do past errors help choose the better revised storm forecast?",fontsize=19,weight="bold",va="top")
    fig.text(.064,.84,"1,378 forecast pairs from 28 held storms and six source families",fontsize=10.5,va="top")
    for ax in (a,b,c):
        ax.grid(alpha=.19)
    colors = {"audit":"#00736d","blind":"#456c92"}
    for key,label in (("blind","Errors masked"),("audit","Errors visible")):
        r = aux["calibration"][key]
        xx = [v["confidence"] for v in r]; yy = [v["frequency"] for v in r]
        a.plot(xx, yy, lw=1.05, c=colors[key],label=label)
        a.scatter(xx,yy,s=[8+110*v["mass"] for v in r],c=colors[key],zorder=4)
    a.plot([0,1],[0,1],ls=":",c="#787e7b",lw=.8)
    a.set(xlim=(0.,1.),ylim=(0.,1.),xlabel="Predicted probability",ylabel="Observed frequency")
    a.set_title("Calibration on later storms",loc="left",fontsize=11,weight="bold")
    a.legend(loc="upper left",frameon=False,fontsize=8)
    tags = ["all","al","ep","fold_0","fold_1"]
    labels = ["Pooled","Atlantic","East Pacific","Family group 0","Family group 1"]
    for idx,key in enumerate(tags):
        r = report[key]["audit_gain"]; v=r["gain"]
        b.errorbar(v,idx,xerr=[[v-r["storm_95"][0]],[r["storm_95"][1]-v]],fmt="o",
                   color="#00736d" if idx==0 else "#456c92",capsize=3)
    b.set_yticks(range(len(tags)), labels)
    b.invert_yaxis()
    b.axvline(0,c=".5",lw=.8)
    b.axvline(.01,c=".45",lw=.65,ls=":")
    b.set_xlabel("Log-loss gain with histories (nats)")
    b.set_title("Provenance gain by held group",loc="left",fontsize=11,weight="bold")
    for key,label,color in (("al","Atlantic","#00736d"),("ep","East Pacific","#456c92")):
        c.plot(np.linspace(0,15,31),aux["matched_swaps"][key],color=color,label=label)
    c.set(xlabel="Absolute change in forecast (points)",ylabel="Share at or above change",ylim=(0,1.04))
    c.set_title("Effect of exchanging histories",loc="left",fontsize=11,weight="bold")
    c.legend(loc="upper right",frameon=False,fontsize=8)
    fig.savefig(image,dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("tapes","seal","report","receipt","image"):
        p.add_argument(name,type=Path)
    q=p.parse_args()
    score=json.loads(q.report.read_bytes())
    outcome=predict(q.tapes,q.seal,score)
    write(q.receipt,outcome)
    plot(score,outcome,q.image)
