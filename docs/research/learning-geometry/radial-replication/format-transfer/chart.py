"""Plot the preregistered format and control comparisons, from aggregate CSVs."""
import csv
from math import isclose, isfinite
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

SOURCES = {'books': 'Books', 'manuals': 'Manuals', 'reports': 'Reports'}
PAIRS = [(s, m) for s in SOURCES for m in ('dot', 'radial')]
CONTROLS = {'CB': 'No shift', 'CS': 'Random group', 'CF': 'Frequency slope',
            'LR': 'Hard + shift', 'UR': 'Uniform + shift'}
INK, GRAY, GREEN, PURPLE, ORANGE = '#112d44', '#42566a', '#12675d', '#71478f', '#a74715'


def read(path, names, control=False):
    data = {}
    with Path(path).open(newline='') as f:
        for row in csv.DictReader(f):
            key = (row['source'], row['model'])
            if control:
                key += (row['control'],)
            vals = [float(row[n]) * 1000 for n in names]
            if key in data or not all(map(isfinite, vals)):
                raise ValueError(f'Invalid or duplicate result {key}')
            data[key] = vals
    return data


def tables():
    views = read('format.csv', ['native', 'normalized_on_native', 'interaction'])
    tests = read('tests.csv', ['estimate', 'lo', 'hi'], True)
    expected = {(s, m, k) for s, m in PAIRS for k in CONTROLS}
    expected |= {(s, m, 'interaction') for s, m in PAIRS if s != 'books'}
    assert set(views) == set(PAIRS) and set(tests) == expected
    for key, (x, y, d) in views.items():
        assert isclose(x - y, d, abs_tol=1e-7)
        assert isclose(x, tests[key + ('CB',)][0], abs_tol=1e-7)
        if key[0] == 'books':
            assert x == y and d == 0
        else:
            assert isclose(d, tests[key + ('interaction',)][0], abs_tol=1e-7)
    assert all(lo <= hi for est, lo, hi in tests.values())
    return views, tests


def style(ax, title, limits, left=False, ticks=4):
    ax.set_title(title, weight='bold', fontsize=12, color=INK, pad=11)
    ax.set_ylim(5.5, -.5)
    lo, hi = min(0, min(limits)), max(0, max(limits))
    span = max(hi - lo, .01)
    ax.set_xlim(lo - .09 * span, hi + .09 * span)
    ax.axvspan(lo - span, 0, color='#fdf4ec', zorder=-3)
    for i in (0, 4):
        ax.axhspan(i-.5, i+1.5, color='#cce3ec', alpha=.37, zorder=-2)
    ax.axvline(0, color='#748999', lw=1, zorder=-1)
    ax.spines[['left', 'top', 'right']].set_visible(False)
    ax.spines['bottom'].set_color('#94a6b4')
    ax.tick_params(length=0, pad=6, colors=GRAY, labelsize=10)
    ax.set_yticks(range(6), [f'{SOURCES[s]}    {m}' for s, m in PAIRS] if left else [])
    ax.xaxis.set_major_locator(MaxNLocator(ticks, steps=[1, 2, 2.5, 5, 10]))


def interval(ax, i, values):
    x, lo, hi = values
    color = GREEN if lo > 0 else ORANGE if hi < 0 else GRAY
    ax.plot([lo, hi], [i, i], lw=2, color=color, solid_capstyle='round')
    ax.scatter(x, i, s=39, edgecolors=color, linewidths=1.6,
               facecolors='white' if lo <= 0 <= hi else color, zorder=5)


def draw(views, tests):
    fig = plt.figure(figsize=(15.6, 9.5))
    upper = fig.add_gridspec(1, 2, left=.13, right=.972, bottom=.58, top=.807, wspace=.14)
    lower = fig.add_gridspec(1, 5, left=.13, right=.972, bottom=.164, top=.39, wspace=.13)
    def text(y, label, size=12, color=GRAY, bold=False, x=.023):
        fig.text(x, y, label, fontsize=size, color=color, weight='bold' if bold else 'normal')
    text(.942, 'Does a rare-token correction travel across writing styles?', 23, INK, True)
    text(.899, 'Savings in bits per 1,000 native bytes. Positive savings mean lower loss for the one-token teacher with a rare-token shift.', 13)
    a, b = (fig.add_subplot(upper[0, j]) for j in range(2))
    style(a, 'Savings over the same teacher without a shift',
          [x for row in views.values() for x in row[:2]], True, 6)
    style(b, 'How much more does the shift save on native text?',
          [x for key, row in tests.items() if key[2] == 'interaction' for x in row], False, 6)
    for i, key in enumerate(PAIRS):
        native, norm, _ = views[key]
        a.plot([native, norm], [i-.13, i+.13], color='#98aeb8', lw=1.5)
        a.scatter(native, i-.13, color=GREEN, s=41, zorder=3, label='Native' if i == 0 else None)
        a.scatter(norm, i+.13, color=PURPLE, marker='D', s=27, zorder=3,
                  label='Collapsed whitespace' if i == 0 else None)
        if key[0] == 'books':
            b.text(.5, i, 'Identical text', ha='center', va='center', color=GRAY,
                   transform=b.get_yaxis_transform(), size=10)
        else:
            interval(b, i, tests[key + ('interaction',)])
    a.legend(loc='lower left', bbox_to_anchor=(-.01, -.39), frameon=False, ncol=2,
             handletextpad=.25, columnspacing=1.4, fontsize=11, labelcolor=INK)
    text(.506, 'Right panel subtracts normalized savings from native savings.', 11, x=.58)
    text(.444, 'Native text   /   Savings against five controls', 16, INK, True)
    text(.444, 'The last two controls change training and retain the rare-token shift.', 11, x=.53)
    for j, (code, title) in enumerate(CONTROLS.items()):
        ax = fig.add_subplot(lower[0, j])
        rows = [tests[key + (code,)] for key in PAIRS]
        style(ax, title, [x for row in rows for x in row], j == 0, 3)
        for i, row in enumerate(rows):
            interval(ax, i, row)
    text(.079, 'Each panel has its own scale. Horizontal bars show intervals adjusted across 34 tests. Open circles mark intervals spanning zero.', 11.5, INK)
    text(.037, 'Nine paired starts and 1,024 document families per source. All comparisons use development-fitted temperature scaling.', 11)
    fig.savefig('transfer.png', dpi=155)
    plt.close(fig)


if __name__ == '__main__':
    draw(*tables())
