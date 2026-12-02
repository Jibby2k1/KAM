"""Render the fixed-seed ROPES comparison from the verified public aggregate."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D


SEEDS = (731201, 731211, 731221)
PAPER = '#ffffff'
INK = '#162b3b'
MUTED = '#4c6171'
FAINT = '#dce4e9'
KAM = '#007467'
DOT = '#285c9e'
BASE = '#6b737a'


def plot(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.5), sharey=True)
    fig.patch.set_facecolor(PAPER)
    fig.subplots_adjust(left=.105, right=.98, bottom=.21, top=.70, wspace=.26)
    fig.text(.105, .955, 'Matched short-answer readers on ROPES', color=INK, fontsize=17, fontweight='bold', va='top')
    fig.text(.105, .835, '1,688 official development questions · each row pairs one training seed', color=MUTED, fontsize=10, va='top')
    titles = [('Exact match', 'exact_match_percent', (30, 68), (30, 40, 50, 60)),
              ('Word F1', 'word_f1_percent', (44, 78), (45, 55, 65, 75))]
    for ax, (title, field, limits, ticks) in zip(axes, titles, strict=True):
        ax.set_facecolor(PAPER)
        ax.set_title(title, loc='left', pad=9, color=INK, fontsize=12, fontweight='bold')
        untouched = rows['0-untouched-pretrained']['official_development'][field]
        ax.axvline(untouched, color=BASE, linestyle=(0, (2, 3)), linewidth=1.5, zorder=1)
        for y, seed in zip((3, 2, 1), SEEDS, strict=True):
            kam, dot = (rows[f'{seed}-lower_lr_kl05-{arm}']['official_development'][field] for arm in ('kam', 'dot'))
            ax.hlines(y, min(kam, dot), max(kam, dot), color='#81909a', linewidth=1.5, zorder=2)
            ax.scatter(dot, y, color=PAPER, edgecolor=DOT, s=45, marker='o', linewidth=1.75, zorder=3)
            ax.scatter(kam, y, color=KAM, edgecolor=PAPER, s=50, marker='D', linewidth=.85, zorder=4)
            offset_y = 9 if abs(kam-dot) < 2 else 0
            ax.annotate(f'{kam-dot:+.2f} pp', (max(dot, kam), y), xytext=(10, offset_y), textcoords='offset points',
                        fontsize=9.0, color=INK, va='center', zorder=6)
        ax.set(xlim=limits, ylim=(.55, 3.5), xticks=ticks, yticks=(3, 2, 1), yticklabels=tuple(map(str, SEEDS)))
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color(FAINT)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color=FAINT, linewidth=.7)
        ax.tick_params(axis='both', colors=MUTED, length=0, labelsize=9, pad=6)
        ax.set_xticklabels([f'{number}%' for number in ticks])
    keys = [Line2D([0], [0], color=KAM, marker='D', markersize=6, linewidth=0, label='KAM adapter'),
            Line2D([0], [0], color=DOT, marker='o', markerfacecolor=PAPER, markersize=6, linewidth=0, label='Dot adapter'),
            Line2D([0], [0], color=BASE, linestyle=(0, (2, 3)), linewidth=1.5, label='Untouched Llama')]
    fig.legend(handles=keys, loc='lower left', bbox_to_anchor=(.093, .031), ncol=3, frameon=False,
               labelcolor=MUTED, fontsize=9, columnspacing=2.2)
    fig.savefig(output, dpi=200, facecolor=PAPER)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    source = Path(__file__).with_name('aggregate.json').read_bytes()
    assert sha256(source).hexdigest() == '7d3e93e97cf8335504314278759df5eb2a1a1a02c6ccfda51fceb026f6ac4cef'
    plot(json.loads(source)['compared_models'], args.output)
