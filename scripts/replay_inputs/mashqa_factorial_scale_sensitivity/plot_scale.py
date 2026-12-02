"""Draw exact score-scale sensitivity ranges from the two frozen safe receipts."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent
COLORS = {'center': '#1f6b88', 'direction': '#9a4c21'}


def document(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f'Unexpected aggregate hash for {path.name}')
    return json.loads(raw)


def plot(output):
    scale = document(ROOT / 'receipts/scale.safe.json', '6292479e5bb53940176dc3d588aa1fd3b973dc0110425221cf28564d48d5dda5')
    factorial = document(ROOT.parent / 'mashqa_center_direction_factorial/receipts/factorial.safe.json',
                         '1c87051d21e3b598a2734359f2e3003085e18a94db77b847264f991ce8f6e092')
    envelopes = scale['strata']['all_components']['arms']
    effects = factorial['strata']['all_components']['arms']
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9), sharey=True)
    fig.patch.set_facecolor('#f7f8fb')
    fig.subplots_adjust(left=.19, right=.97, bottom=.22, top=.72, wspace=.24)
    fig.text(.19, .92, 'The same ranks can give different apparent mechanisms', size=16, weight='bold', color='#16273a')
    fig.text(.19, .85, 'Strict ranking effects on 772 MASH-QA pairs, across five matched fits', size=10, color='#415267')

    for ax, key, title, limit in zip(axes, ('near_native', 'wide'), ('Relative scale 0.9 to 1.1', 'Relative scale 0.5 to 2.0'),
                                     (2.3, 12.3), strict=True):
        ax.set_facecolor('#ffffff')
        ax.set_title(title, loc='left', pad=11, weight='bold', fontsize=11, color='#16273a')
        ax.axvline(0, color='#8290a1', linewidth=1, zorder=1)
        ax.axhline(1.5, color='#e4e9f0', linewidth=1, zorder=1)
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-.55, 3.55)
        ax.set_yticks((.5, 2.5), ('Swapped\nshared mass', 'Equal\nshared mass'))
        ax.tick_params(axis='both', colors='#415267', labelsize=9, length=0)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.spines['bottom'].set_color('#c6cfda')
        ax.set_xlabel('Strict ranking effect (percentage points)', fontsize=9, color='#415267', labelpad=8)
        for arm, y in (('balanced', 2.5), ('swap', .5)):
            for field, offset in (('center', .24), ('direction', -.24)):
                e = envelopes[arm][key][field]
                lo, hi = (e[which]['percentage_points'] for which in ('minimum', 'maximum'))
                original = effects[arm]['effects_points'][field]['strict_exclusive']['point']
                assert lo <= original <= hi
                ax.hlines(y + offset, lo, hi, color=COLORS[field], linewidth=3, zorder=2)
                ax.scatter([lo, hi], [y + offset] * 2, marker='|', color=COLORS[field], s=70, zorder=3)
                ax.scatter([original], [y + offset], color=COLORS[field], edgecolor='white', linewidth=.7, s=39, zorder=4)

    fig.legend([Line2D([], [], color=color, linewidth=3) for color in COLORS.values()]
               + [Line2D([], [], color='#47566a', marker='o', linestyle='None')],
               ['Center range', 'Direction range', 'Original scale'], loc='lower center', ncol=3,
               bbox_to_anchor=(.55, .025), frameon=False, fontsize=9)
    fig.savefig(output, dpi=200, metadata={'Description': 'Fixed-cohort exact scale ranges from signed aggregate data'})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    plot(parser.parse_args().output)


if __name__ == '__main__':
    main()
