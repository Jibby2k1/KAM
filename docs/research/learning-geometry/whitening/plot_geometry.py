"""Two-dimensional analytic example from MATH.md. No study outcomes."""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
INK,GRAY,TEAL,COPPER,LINE="#102e45","#496476","#007567","#b94913","#cddce5"


def make_figure():
    fig=plt.figure(figsize=(15.5,6.4),facecolor="white")
    def text(x,y,s,size=12.1,col=GRAY,bold=False,ha="left"):
        fig.text(x,y,s,fontsize=size,color=col,ha=ha,va="center",weight="bold" if bold else "normal")
    text(.036,.927,"Scaling each axis misses the long diagonal",21.8,INK,True)
    text(.037,.842,"A toy Gaussian cloud has one direction four times wider than the other. Rotate it by 45° before applying either correction.",12.6)
    C=np.array([[17.,15.],[15.,17.]])/32.
    lam,Q=np.linalg.eigh(C)
    P=(Q*lam**(-.5))@Q.T
    D=np.diag(np.diag(C)**(-.5))
    phase=np.linspace(0,2*np.pi,360)
    circle=np.stack([np.cos(phase),np.sin(phase)])
    for j,(label,A) in enumerate((("Original coordinates",np.eye(2)),
                                 ("Divide by axis scales",D),("Whiten with correlations",P))):
        a=A.T@C@A
        v,U=np.linalg.eigh(a)
        assert np.isclose(v[1]/v[0],[16,16,1][j])
        if j==2:U=np.eye(2)
        ax=fig.add_axes([.048+j*.312,.214,.281,.496])
        text(.188+j*.312,.755,label,13.2,INK,True,"center")
        ax.set(aspect="equal",xlim=(-1.49,1.49),ylim=(-1.49,1.49),xticks=[-1,0,1],yticks=[-1,0,1])
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.grid(color=LINE,lw=.84)
        ax.tick_params(colors=GRAY,labelsize=10.4,length=0,pad=3)
        ax.plot(*circle,color=GRAY,lw=1.4,ls=(0,(3,3)))
        ellipse=(U*v**.5)@circle
        col=TEAL if j==2 else COPPER
        ax.fill(*ellipse,color=col,alpha=.12)
        ax.plot(*ellipse,color=col,lw=2.3)
        for m in range(2):
            xy=U[:,m]*v[m]**.5
            ax.plot([-xy[0],xy[0]],[-xy[1],xy[1]],color=col,lw=1.2)
            ax.scatter(*xy,color=col,s=47,zorder=5,edgecolor="white")
        text(.188+j*.312,.138,f"Eigenvalue ratio   {v[1]/v[0]:.0f} : 1",12.3,col,True,"center")
    text(.037,.053,"Analytic illustration   ·   Solid ellipses trace one standard deviation along the principal axes. The dashed circle is the identity reference.",11.2)
    return fig


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir",type=Path,default=HERE)
    args=parser.parse_args()
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42})
    f=make_figure()
    args.outdir.mkdir(exist_ok=True,parents=True)
    f.savefig(args.outdir/"geometry.png",dpi=176)
    f.savefig(args.outdir/"geometry.pdf",metadata={"CreationDate":None,"ModDate":None})
