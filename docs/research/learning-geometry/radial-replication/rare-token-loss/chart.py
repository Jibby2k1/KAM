"""Plot signed loss contributions and a separately fitted intervention from gaps.csv."""
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

SOURCES = {'wire': 'Reuters', 'reviews': 'Reviews', 'xsum': 'XSum', 'arxiv': 'arXiv', 'c4': 'C4'}
PAIRS = [(s, m) for s in SOURCES for m in ('dot', 'radial')]
INK, SUBTLE = '#112d44', '#42566a'
COLORS = ['#12675d', '#ab5319', INK, '#67448b']


def read_values(path):
    selected = {}
    with path.open(newline='') as f:
        for r in csv.DictReader(f):
            if (r['step'], r['first'], r['second']) != ('2048', 'C', 'U') or r['mode'] not in ('cal', 'bias'):
                continue
            key = r['source'], r['model'], r['mode']
            if key in selected:
                raise ValueError(f'Duplicate comparison {key}')
            numbers = [1000 * float(r[k]) for k in ('rare', 'common', 'total')]
            if not all(map(math.isfinite, numbers)) or not math.isclose(sum(numbers[:2]), numbers[2], abs_tol=1e-5):
                raise ValueError(f'Contributions fail to sum for {key}')
            selected[key] = numbers
    if set(selected) != {(s, m, k) for s, m in PAIRS for k in ('cal', 'bias')}:
        raise ValueError('Expected two comparisons per source and model')
    return [selected[s, m, 'cal'] + [selected[s, m, 'bias'][2]] for s, m in PAIRS]


def draw(rows, output):
    fig, axes = plt.subplots(1, 4, figsize=(14, 7.2), sharey=True)
    fig.subplots_adjust(left=.145, right=.976, top=.735, bottom=.19, wspace=.154)
    fig.text(.024, .926, 'Where does the loss gap come from?', size=23, weight='bold', color=INK)
    fig.text(.024, .862, 'One-token teacher loss minus uniform smoothing loss, in millinats per target',
             size=13, color=SUBTLE)
    fig.text(.975, .862, '←  Lower with teacher      0      Lower with uniform  →', ha='right', size=12, color=INK)
    headings = ['Rare targets', 'Other targets', 'Calibrated gap', 'Gap after bias']
    lo, hi = min(0, min(map(min, rows))), max(0, max(map(max, rows)))
    span = max(hi - lo, 1)
    for j, (ax, values) in enumerate(zip(axes, zip(*rows))):
        for i in (0, 2, 4):
            ax.axhspan(i*2-.5, i*2+1.5, color='#edf4f7', zorder=-1)
        ax.set_xlim(lo-.38*span, hi+.38*span)
        ax.set_ylim(9.5, -.5)
        ax.set_title(headings[j], fontsize=13, weight='bold', color=COLORS[j], pad=13)
        ax.axvline(0, color='#82949f', lw=1)
        ax.barh(range(10), values, height=.46, color=COLORS[j])
        for i, x in enumerate(values):
            rounded = round(x, 1)
            sign = 1 if rounded >= 0 else -1
            label = f'{rounded:+.1f}'.replace('-', '−') if rounded else '0.0'
            ax.annotate(label, (x, i), xytext=(4 * sign, 0), textcoords='offset points',
                        ha='left' if sign > 0 else 'right', va='center', fontsize=10.5, color=INK)
        ax.spines[['left', 'top', 'right']].set_visible(False)
        ax.spines['bottom'].set_color('#94a6b4')
        ax.tick_params(axis='both', length=0, pad=7, colors=SUBTLE)
        ax.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
        if j in [0, 1]:
            ax.text(1.077, 1.058, ['+', '='][j], transform=ax.transAxes,
                    fontsize=16, ha='center', va='center', color=INK, weight='bold')
    axes[0].set_yticks(range(10), [f'{SOURCES[s]}    {m}' for s, m in PAIRS], fontsize=11)
    fig.text(.024, .091, 'Rare tokens appeared fewer than ten times as training targets. Both contributions use all targets as the denominator.',
             size=11.5, color=INK)
    fig.text(.024, .044, 'The last panel adds one development-fitted offset to all rare token scores per model. Means over nine paired starts at update 2,048.',
             size=11, color=SUBTLE)
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    draw(read_values(Path('gaps.csv')), 'frequency.png')
