"""Plot the generated matched initialization comparison from its sealed aggregate."""

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


PIN = 'ec60e4382285defeadcc56fea8f0be884bc0fd85af9413b2d254d65f07ab7d4f'
ARMS = (
    ('random', 'Random', '#62748b', 's', ':'),
    ('weak_placebo', 'Permuted bias', '#a56144', 'D', '--'),
    ('weak_aligned', 'Aligned bias', '#106983', 'o', '-'),
    ('full_chart', 'Full sign alignment', '#545089', '^', '-.'),
)


def plot(destination):
    data = (Path(__file__).resolve().parent / 'receipts/learning.safe.json').read_bytes()
    if sha256(data).hexdigest() != PIN:
        raise ValueError('Aggregate checksum mismatch')
    receipt = json.loads(data)
    ages = receipt['ages']
    connected = receipt['scores']['connected']
    optimum = float(Fraction(receipt['exact_train_optimum']))
    ticks = range(len(ages))
    fig, (growth, objective) = plt.subplots(1, 2, figsize=(10.5, 4.15), gridspec_kw={'width_ratios': [1.25, 1]})
    fig.patch.set_facecolor('#f7f8fb')
    fig.subplots_adjust(left=.09, right=.974, top=.69, bottom=.24, wspace=.40)
    fig.text(.09, .925, 'A sign-aligned start changes the fitted solution', fontsize=17, weight='bold', color='#172739')
    fig.text(.09, .85, 'Connected generated comparison graph · Same rank, loss and Adam updates', fontsize=10.5, color='#40536b')

    for arm, label, color, marker, style in ARMS:
        series = [connected[arm][str(age)]['cross']['strict_edge_accuracy'] for age in ages]
        growth.plot(ticks, series, label=label, color=color, marker=marker, linestyle=style, linewidth=2, markersize=5)
    growth.axhline(.5, color='#aab2bf', linewidth=.8, zorder=0)
    growth.set_xticks(ticks, [str(age) for age in ages])
    growth.set_ylim(.40, 1.05)
    growth.set_yticks([.5, .65, .80, .95])
    growth.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    growth.set_xlabel('Recorded optimizer update')
    growth.set_title('Held cross-group accuracy', loc='left', fontsize=11, weight='bold', color='#172739')
    growth.legend(ncol=2, loc='upper left', bbox_to_anchor=(-.045, -.22), frameon=False, fontsize=8.3)

    for number, (arm, label, color, _, _) in enumerate(ARMS):
        stats = connected[arm]['2000']['train_loss']
        mean, (lo, hi) = stats['mean'], stats['paired_seed_CI95']
        objective.bar(number, mean, color=color, width=.59, zorder=2)
        objective.errorbar(number, mean, yerr=[[mean - lo], [hi - mean]], linestyle='none',
                           color='#23334a', capsize=3, linewidth=1, zorder=3)
    objective.axhline(optimum, color='#172739', linestyle='--', linewidth=.9, zorder=4)
    objective.text(3.45, optimum + .003, 'Exact optimum', ha='right', color='#172739', size=8.3)
    objective.set_xticks(range(len(ARMS)), ['Random', 'Permuted', 'Aligned', 'Full sign'])
    objective.set_ylim(0, .137)
    objective.set_yticks([0, .04, .08, .12])
    objective.set_title('Final training objective', loc='left', fontsize=11, weight='bold', color='#172739')

    for axis in (growth, objective):
        axis.set_facecolor('white')
        axis.grid(axis='y', color='#e4eaf1', linewidth=.7)
        axis.set_axisbelow(True)
        axis.tick_params(colors='#40536b', labelsize=8.5, length=0, pad=6)
        axis.spines[['top', 'right', 'left']].set_visible(False)
        axis.spines['bottom'].set_color('#b5c2d0')
    fig.savefig(destination, dpi=200, metadata={'Description': 'Generated matched initialization and exact training objective'})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    plot(parser.parse_args().output)
