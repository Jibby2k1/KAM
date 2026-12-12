"""Regenerate the learning tree from the three public result files.

Run python3 learning_tree.py beside the aggregate JSON files, or specify
--data-dir. Uses only Matplotlib, its bundled fonts and the Python stdlib.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import math

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Circle, FancyBboxPatch
from matplotlib.path import Path as MPath

here = Path(__file__).resolve().parent


def measurements(root):
    def read(file):
        return json.loads((root / file).read_text(encoding="utf-8"))

    confirmation = read("MEMBERSHIP_CONFIRM_RESULTS.json")
    intervention = read("GAP_INTERVENTION_RESULTS.json")
    training = read("NATIVE_CREDIT_RESULTS.json")
    primary = confirmation["primary"]
    assert confirmation["source"]["role"] == "frbsf"
    assert confirmation["primary_pass"] and not confirmation["both_strata"]
    assert primary["groups"] == 63 and primary["targets"] == 86961
    assert sum(x.get("passes") is True for x in primary["geometry_over"].values()) == 9
    assert sorted(primary["geometry_over"]["combined"]["by_seed"]) == ["1101","1102","1103"]
    assert training["paired_seeds"] == intervention["seeds"] == [1101,1102,1103]
    assert not training["promote"] and not training["gates"]["native"]
    web = training["results"]["web"]["128"]
    assert web["groups"] == 64 and web["all"]["tokens"] == 53999
    arms = web["all"]["arms"]
    r = primary["levels"]
    ppl = (r["combined"]["ppl"], r["geometry"]["ppl"])
    native = (arms["native"]["ppl"]["native"], arms["shared"]["ppl"]["native"])
    assert math.isclose(math.log(ppl[0]/ppl[1]), primary["geometry_over"]["combined"]["mean"])
    gap = intervention["scores"]["datacite"]["gap_over"]["zero"]["all"]
    assert gap["gain"]["interval"][0] > 0 and intervention["consistent"]
    # Signed contributions. Restoring the real gap affects both terms.
    left = [1000*gap["alignment"]["mean"], -1000*gap["kl"]["mean"], 1000*gap["gain"]["mean"]]
    gain = arms["shared"]["gain"]
    right = [1000*gain[k]["mean"] for k in ("binary", "conditional", "native")]
    interval = [1000*x for x in gain["native"]["ci"]]
    assert interval[0] < 0 < interval[1] and math.isclose(math.log(native[0]/native[1]),right[2]/1000)
    for a,b,c in (left,right):
        assert a > 0 > b and math.isclose(a+b,c,abs_tol=1e-9)
    return ppl, native, left, right, interval


def render(data, destination):
    ppl, native, left, right, interval = data
    ink, muted, teal, blue, cost = "#122f46","#425e74","#007360","#315ba6","#a53f23"
    white, rule = "#ffffff","#ccdae2"
    plt.rcdefaults()
    plt.rcParams.update({"font.family":"DejaVu Sans","text.antialiased":True,
                         "text.hinting":"none","savefig.facecolor":white})
    W,H = 760,504
    # One coordinate unit corresponds to one pixel at a 760-pixel display width.
    fig = plt.figure(figsize=(W/72,H/72),dpi=216,facecolor=white)
    ax = fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
    ax.axis("off")
    labels=[]
    def text(x,y,s,n=12.5,c=ink,heavy=False,maxwidth=338):
        artist = ax.text(x,y,s,va="center",ha="center",color=c,fontsize=n,
                         weight="bold" if heavy else "normal")
        labels.append((artist,maxwidth))
    def line(x,y,xx,yy,c=rule,lw=1):
        ax.add_line(Line2D((x,xx),(y,yy),lw=lw,color=c,solid_capstyle="round"))
    def dot(x,y,c,r=3.25):
        ax.add_patch(Circle((x,y),r,color=c,linewidth=0))
    def stem(x,y,xx,yy,c,lw=1.65):
        bend=(y+yy)/2
        r=min(abs(xx-x)/4,(yy-y)/3,11)
        s=1 if xx>x else -1
        points=[(x,y),(x,bend-r),(x,bend),(x+s*r,bend),
                (xx-s*r,bend),(xx,bend),(xx,bend+r),(xx,yy)]
        path=MPath(points,[1,2,3,3,2,3,3,2])
        ax.add_patch(PathPatch(path,facecolor="none",edgecolor=c,linewidth=lw,capstyle="round"))
    def shade(x,y,width,height,color):
        ax.add_patch(FancyBboxPatch((x,y),width,height,boxstyle="round,pad=0,rounding_size=10",
                                   facecolor=color,linewidth=0,zorder=-1))
    def signed(x,digits):
        return f"{x:+.{digits}f}".replace("-","−")
    L,R=196,564
    text(380,27,"Can memory improve the next prediction?",22,ink,True,720)
    for x,c in [(L,teal),(R,blue)]:
        stem(380,55,x,87,c,2)
        dot(x,87,c)
    dot(380,55,ink,4.6)
    line(380,108,380,448)
    text(L,108,"A    /    FROZEN DECODER",11.5,teal,True)
    text(R,108,"B    /    CONTINUED TRAINING",11.5,blue,True)
    text(L,136,"Learn when to trust memory",16.2,ink,True)
    text(R,136,"Teach the decoder to predict hits",16.2,ink,True)
    text(L,159,"Earlier reader vs. 14-weight recalibration")
    text(R,159,"Ordinary training vs. an added hit loss")
    text(L,193,f"{ppl[0]:.3f}  →  {ppl[1]:.3f}",23,teal,True)
    text(R,193,f"{native[0]:.4f}  →  {native[1]:.4f}",23,blue,True)
    text(L,220,f"{100*(1-ppl[1]/ppl[0]):.2f}% lower perplexity",14,teal,True)
    text(R,220,"No reliable perplexity gain",14,blue,True)
    text(L,242,"63 new San Francisco Fed letters",12.3,muted)
    text(R,242,"64 FineWeb-Edu hosts  ·  probe removed",12.3,muted)
    for x,c,background in [(L,teal,"#edf7f4"),(R,blue,"#f0f4fb")]:
        shade(x-170,275,340,174,background)
        line(x,257,x,284,c,1.45)
        dot(x,284,c,2.75)
    text(L,304,"Entropy test  /  DataCite",14,ink,True)
    text(R,304,"Loss split  /  FineWeb-Edu",14,ink,True)
    text(L,325,"Replace the training mean with the actual gap",12,muted)
    text(R,325,"Measure the decoder after 128 updates",12,muted)
    for x,c,parts,terms,digits in [(L,teal,left,["Alignment","KL cost"],2),
                                    (R,blue,right,["Hit or miss","Token given class"],3)]:
        text(x,354,signed(parts[2],digits)+" net",18,c,True)
        for z,d,name in zip([x-81,x+81],parts[:2],terms):
            stem(x,370,z,394,c,1.35)
            dot(z,394,c,2.4)
            text(z,411,signed(d,digits),15,c if d>0 else cost,True,146)
            text(z,433,name,12,ink,False,146)
    text(L,465,"Earlier data  ·  9 weights held fixed",11.5,muted)
    text(R,465,f"95% interval   [{signed(interval[0],3)}, {signed(interval[1],3)}]",11.5,muted)
    text(380,490,"Three paired seeds   ·   Net gains in millinats per token   ·   Positive values improve prediction",
         11.5,muted,False,716)
    fig.canvas.draw()
    boxes=[]
    for t,width in labels:
        box=t.get_window_extent(fig.canvas.get_renderer())
        assert box.width <= width*fig.dpi/72, t.get_text()
        assert fig.bbox.contains(box.x0,box.y0) and fig.bbox.contains(box.x1,box.y1)
        assert all(not box.overlaps(other) for other in boxes), t.get_text()
        boxes.append(box)
    fig.savefig(destination,dpi=216,metadata={"Software":"KAM learning study"})
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=here)
    parser.add_argument("--out",type=Path,default=here.parent/"demo"/"learning-tree.png")
    args=parser.parse_args()
    render(measurements(args.data_dir), args.out)
