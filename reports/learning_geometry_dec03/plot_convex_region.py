"""Draw the E534 paired fits alongside exact E544 region membership."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


REPLAY = Path(__file__).resolve().parents[2] / 'scripts' / 'replay_inputs'
LEARNING = REPLAY / 'paired_connectivity_equal_displacement/receipts/learning.safe.json'
REGION = REPLAY / 'half_product_membership/generated-e544-v1.safe.json'
ARMS = (
    ('full_chart', 'Full sign alignment', '#183b62', 'o', '-'),
    ('weak_aligned', 'Weak observed-sign turn', '#087774', 's', '-'),
    ('weak_placebo', 'Weak permuted turn', '#a44733', '^', '--'),
    ('random', 'Unchanged random start', '#647389', 'D', ':'),
)


def observations():
    learning_bytes = LEARNING.read_bytes()
    learning, region = json.loads(learning_bytes), json.loads(REGION.read_bytes())
    if sha256(learning_bytes).hexdigest() != region['e534_aggregate_sha256']:
        raise ValueError('Region replay refers to a different paired study')
    if len(learning['seeds']) != 24 or learning['worlds_per_seed'] != 2:
        raise ValueError('Unexpected seed or world denominator')
    ages = learning['ages']
    recorded = {}
    for arm, *_ in ARMS:
        fit = learning['absolute']['connected'][arm]
        counts = region['results']['connected'][arm]['by_age']
        if any(state['pooled_fit_worlds']['worlds'] != 48 for state in counts.values()):
            raise ValueError('Unexpected region count denominator')
        accuracy = [100 * fit[str(age)]['cross']['strict_edge_accuracy'] for age in ages]
        inside = [counts[str(age)]['pooled_fit_worlds']['exact_half_product_regions'] for age in ages]
        recorded[arm] = accuracy, inside
    return ages, recorded


def draw(output):
    ink, muted, grid, background = '#192a3e', '#526579', '#dbe5ec', '#fbfdff'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': ink, 'axes.labelcolor': ink,
                         'xtick.color': muted, 'ytick.color': muted})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 5.35), facecolor=background)
    fig.subplots_adjust(left=.075, right=.975, top=.66, bottom=.225, wspace=.31)
    fig.text(.075, .91, 'Correct signs can come before convexity', fontsize=22, weight='bold')
    fig.text(.076, .843, 'Weak turns move the same distance · 24 paired seeds on the connected observation graph',
             fontsize=10.5, color=muted)
    ages, recorded = observations()
    steps = list(range(len(ages)))
    handles = []
    for arm, label, color, point, style in ARMS:
        accuracy, inside = recorded[arm]
        line, = left.plot(steps, accuracy, label=label, color=color, marker=point, linestyle=style,
                          linewidth=2.25, markersize=5, clip_on=False)
        handles.append(line)
        if arm != 'random':
            right.plot(steps, inside, color=color, marker=point, linestyle=style, linewidth=2.25,
                       markersize=5, clip_on=False)
    for ax, title in ((left, 'Correct held cross-group comparisons'), (right, 'Fits inside the convex region')):
        ax.set_facecolor(background)
        ax.set_title(title, loc='left', weight='bold', fontsize=12, pad=11)
        ax.set_xticks(steps, [str(age) for age in ages])
        ax.set_xlabel('Saved update', labelpad=7)
        ax.tick_params(length=0, pad=6, labelsize=9)
        ax.yaxis.grid(True, color=grid, linewidth=.75)
        ax.set_axisbelow(True)
        ax.set_xlim(-.07, 4.21)
        for spine in ax.spines.values():
            spine.set_visible(False)
    left.set_ylim(42, 105)
    left.set_yticks(range(50, 101, 10), [f'{value}%' for value in range(50, 101, 10)])
    right.set_ylim(-3, 52)
    right.set_yticks(range(0, 49, 12), [f'{value}/48' for value in range(0, 49, 12)])
    left.annotate('86.21%', (4, recorded['weak_aligned'][0][-1]), (-2, 9), textcoords='offset points',
                  ha='right', color=ARMS[1][2], fontsize=10, weight='bold')
    right.annotate('21/48', (4, recorded['weak_aligned'][1][-1]), (-2, 9), textcoords='offset points',
                   ha='right', color=ARMS[1][2], fontsize=10, weight='bold')
    right.annotate('Both controls · 0/48', (2, 0), (0, 8), textcoords='offset points',
                   ha='center', color=muted, fontsize=9)
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.065, .79), ncol=4,
               frameon=False, handlelength=2.2, columnspacing=1.6, fontsize=9)
    fig.text(.075, .072, 'Region membership requires every aligned observed edge product to be at least ½. '
                        'The lines join saved states only.', fontsize=9, color=muted)
    fig.savefig(output, dpi=180, facecolor=background)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    draw(parser.parse_args().output)


if __name__ == '__main__':
    main()
