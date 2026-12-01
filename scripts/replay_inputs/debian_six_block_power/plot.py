"""Plot the simulated six-block design sensitivity from its published receipts."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main(receipt, limits, output):
    simulation = json.loads(receipt.read_bytes())
    bounds = json.loads(limits.read_bytes())
    n = simulation['replicates_per_cell']
    fig, ax = plt.subplots(figsize=(8.1, 4.4))
    fig.patch.set_facecolor('#faf9f6')
    ax.set_facecolor('#faf9f6')
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color='#e0ded8', linewidth=.7)
    for size, color, marker in ((43, '#a45222', 's'), (128, '#235f78', 'o')):
        rows = sorted((row for row in simulation['cells'] if row['role_pairs_per_block'] == size
                       and row['case_discordance'] == .4 and row['true_change'] == .1),
                      key=lambda row: row['within_source_correlation'])
        ax.plot([r['within_source_correlation'] for r in rows], [r['both_confirmations'] / n for r in rows],
                color=color, linewidth=2.3, marker=marker, markersize=6, label=f'{size} pairs per block')
    ax.plot([row['within_source_correlation'] for row in bounds['cells']],
            [row['designs']['6']['limit_positive_sign_decision'] for row in bounds['cells']],
            color='#606673', linestyle=(0, (4, 3)), linewidth=1.5,
            label='Infinite pairs, sign check alone')
    ax.annotate('44.6%', xy=(.01, .4455), xytext=(.0128, .52), color='#235f78', fontsize=10, weight='bold',
                arrowprops={'arrowstyle': '-', 'color': '#235f78', 'lw': 1})
    ax.set_xlim(-.0025, .052)
    ax.set_ylim(0, 1.06)
    ax.set_xticks((0, .01, .03, .05), labels=('0', '0.01', '0.03', '0.05'))
    ax.set_yticks((0, .2, .4, .6, .8, 1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel('Probability of confirmation', color='#273441')
    ax.set_xlabel('Within-block correlation of paired outcomes', color='#273441')
    ax.tick_params(axis='both', labelcolor='#273441', length=3)
    for name in ('top', 'right'):
        ax.spines[name].set_visible(False)
    for name in ('left', 'bottom'):
        ax.spines[name].set_color('#adb0ae')
    fig.text(.105, .955, 'Six source blocks limit confirmation', ha='left', va='top',
             fontsize=17, color='#192b38', weight='bold')
    fig.text(.105, .89, 'Simulated true gain 10 percentage points, with 40% paired discordance.',
             ha='left', va='top', fontsize=10, color='#4c5359')
    ax.legend(loc='upper right', frameon=False, fontsize=8.5, labelcolor='#273441')
    fig.text(.105, .021, 'Solid lines require both a positive 95% t lower bound and an exact block sign flip.',
             ha='left', va='bottom', fontsize=8, color='#4c5359')
    fig.subplots_adjust(left=.105, right=.957, bottom=.18, top=.82)
    fig.savefig(output, dpi=190, facecolor=fig.get_facecolor(), metadata={'Software': 'KAM figure replay'})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('receipt', 'limits', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    main(args.receipt, args.limits, args.output)
