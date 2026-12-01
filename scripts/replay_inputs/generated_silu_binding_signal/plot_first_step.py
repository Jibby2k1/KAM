"""Plot how the aligned signed binding gain scales at a matched zero readout."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main(receipt, output):
    with gzip.open(receipt,'rt',encoding='utf-8') as stream:
        observations=json.load(stream)['cells']
    aligned=[row for row in observations if row['layout']=='paired_oracle']
    scales=sorted({row['scale'] for row in aligned})
    fig, ax=plt.subplots(figsize=(8.1,4.4))
    fig.patch.set_facecolor('#faf9f6')
    ax.set_facecolor('#faf9f6')
    for name, color, marker in [('SGD','#a45222','s'),('AdamW','#235f78','o')]:
        medians=[median(row['train_parity_gain'] for row in aligned
                        if row['optimizer']==name and row['scale']==scale) for scale in scales]
        ax.loglog(scales,medians,color=color,marker=marker,linewidth=2,markersize=5,label=name)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e0ded8',linewidth=.7)
    ax.legend(loc='upper left',frameon=False,labelcolor='#273441')
    ax.set_xlabel('Hidden weight initialization scale',color='#273441')
    ax.set_ylabel('First-step signed training gain',color='#273441')
    ax.tick_params(colors='#273441')
    for side in ('top','right'):
        ax.spines[side].set_visible(False)
    for side in ('left','bottom'):
        ax.spines[side].set_color('#adb0ae')
    fig.text(.13,.951,'A useful binding gradient shrinks near zero',fontsize=16,color='#192b38',weight='bold',va='top')
    fig.text(.13,.888,'Factor-aligned SiLU rows, identical zero readout, six generated seeds.',fontsize=10,color='#4c5359',va='top')
    fig.text(.13,.024,'The small-scale gain is fourth order. AdamW approaches second order above its epsilon regime.',
             fontsize=8.1,color='#4c5359',va='bottom')
    fig.subplots_adjust(left=.13,right=.957,bottom=.18,top=.822)
    fig.savefig(output,dpi=190,metadata={'Software':'KAM figure replay'},facecolor=fig.get_facecolor())


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('receipt','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    main(args.receipt,args.output)
