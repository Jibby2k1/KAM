"""Render paired graph update timing with the range across the three fixed seeds."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    record = json.loads(Path(__file__).with_name('aggregate.json').read_bytes())
    widths = ('48', '80')
    paths = ('stock', 'fixed', 'T1')
    labels = ('Stock K1', 'Fixed-order K1', 'Widened dot')
    colors = ('#b46641', '#177a73', '#5a718d')
    ink, muted = '#253142', '#5a687a'
    figure, axis = plt.subplots(figsize=(9.8, 4.8))
    figure.subplots_adjust(left=0.11, right=0.95, top=0.73, bottom=0.24)
    figure.text(0.055, 0.912, 'Training faster with the same gradient bits', color=ink, fontsize=17, weight='bold')
    figure.text(0.055, 0.85, '1,024 graph updates per run · NVIDIA L4 · same labeled tapes', color=muted, fontsize=10)
    for i, (arm, label, color) in enumerate(zip(paths, labels, colors, strict=True)):
        points, low, high = [], [], []
        for width in widths:
            timing = record['widths'][width]['clock_results']['wall_ms_per_update']
            values = [seed[arm][0] for seed in timing['per_seed_p50_p95_by_arm']]
            points.append(median(values))
            low.append(median(values)-min(values))
            high.append(max(values)-median(values))
        positions = [c + (i-1)*0.245 for c in (0,1)]
        bars = axis.bar(positions,points,yerr=[low,high],width=0.21,capsize=4,color=color,label=label,
                        error_kw={'ecolor':ink,'elinewidth':1.1})
        axis.bar_label(bars,labels=[f'{x:.2f}' for x in points],padding=5,fontsize=9,color=ink)
    axis.set_xticks([0,1],['48-token context','80-token context'])
    axis.set_ylim(0,5.5)
    axis.set_ylabel('Synchronized ms / update',color=ink)
    axis.spines[['left','top','right']].set_visible(False)
    axis.spines['bottom'].set_color('#bfc7d0')
    axis.tick_params(axis='both', length=0, pad=6, colors=ink)
    axis.grid(axis='y',color='#dde3e9',linewidth=0.75)
    axis.set_axisbelow(True)
    axis.legend(ncols=3,frameon=False,loc='upper center',bbox_to_anchor=(0.5,1.17),fontsize=9)
    figure.text(0.055,0.066,'Each bar is the median of three seed p50s. Whiskers span their full range.',color=muted,fontsize=9)
    figure.savefig(args.output,dpi=160,facecolor='white')


if __name__ == '__main__':
    main()
