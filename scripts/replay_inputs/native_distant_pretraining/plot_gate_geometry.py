"""Plot empirical reliability surfaces at the final validation checkpoint."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main(files, out):
    reports=[json.loads(f.read_text()) for f in files]
    fig,axs=plt.subplots(2,2,figsize=(10.6,8.3),layout="constrained",sharex=True,sharey=True)
    confidence,depth=reports[0]["bins"]
    for k,mode in enumerate(("affine","product")):
        accum=defaultdict(lambda: np.zeros(3))
        for seed in reports:
            for x in seed["rows"][mode]["1024"]["cells"]:
                count=x["targets"]
                accum[x["confidence"],x["depth"]]+=np.array([1,x["gate"],x["oracle_wants_more"]])*count
        panel=np.full((len(confidence)-1,len(depth)-1,2),np.nan)
        for ii,(n,gate,up) in accum.items():
            if n>=40:
                panel[ii]=[gate/n,up/n]
        for j,name in enumerate(("Memory weight","Cache assigns more mass to the observed byte")):
            ax=axs[k,j]
            im=ax.imshow(panel[:,:,j],vmin=0,vmax=1,cmap="viridis",origin="lower",aspect="auto")
            ax.set_title(("Affine  ·  " if k==0 else "Product  ·  ")+name,fontsize=11)
            for i,d in accum:
                n=accum[i,d][0]
                if n>=40:
                    value=panel[i,d,j]
                    ax.text(d,i,f"{100*value:.0f}%\n{int(n)}",ha="center",va="center",
                            color="white" if value<=.48 else "#121b20",fontsize=8)
            ax.set_facecolor("#edeff1")
            if k==1:
                ax.set_xlabel("Cache-weighted match depth divided by 8")
            if j==0:
                ax.set_ylabel("Highest decoder byte probability")
            as_label=lambda a,b:f"{a:g}–{min(1,b):g}"
            ax.set_xticks(range(len(depth)-1),[as_label(a,b) for a,b in zip(depth,depth[1:])])
            ax.set_yticks(range(len(confidence)-1),[as_label(a,b) for a,b in zip(confidence,confidence[1:])])
    fig.colorbar(im,ax=axs,location="right",label="Fraction")
    fig.savefig(out,dpi=180)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("geometry",type=Path,nargs=3)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    main(a.geometry,a.out)
