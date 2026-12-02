"""Draw E345's exact point estimates and parent-group intervals for the course."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


ARCHES = (
    ('Untouched Llama', ('0-untouched-pretrained',), '#485463', 's', -.18),
    ('Dot', tuple(f'{s}-lower_lr_kl05-dot' for s in (731201, 731211, 731221)), '#226653', 'o', 0),
    ('KAM', tuple(f'{s}-lower_lr_kl05-kam' for s in (731201, 731211, 731221)), '#195599', 'D', .18),
)
LOCK = '61b877a5c2359734bc928b04b76e27a248fe5c9fa3590b4e6a0e344452050f6e'
INK, GRID = '#182638', '#d8e1ec'


def create(doc, path):
    scores = doc['per_reader']
    paired = doc['paired']['by_official_class']['all']['contrasts']
    metrics = (('native', 'Original order'), ('pooled', 'Average both orders'), ('both', 'Both correct independently'))
    differences = (('pooled', 'Pooled accuracy', 1), ('center_loss', 'Fewer order-related losses', -1),
                   ('both', 'Both orders correct', 1))
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.4, 5.3), dpi=175, facecolor='#ffffff')
    fig.subplots_adjust(left=.18, right=.97, bottom=.23, top=.73, wspace=.76)
    fig.text(.055, .94, 'What changes when the answer choices trade places?', fontsize=22, weight='bold', color=INK)
    fig.text(.055, .875, 'QuaRTz · 384 development questions with the supplied qualitative rule',
             fontsize=12, color='#40556d')
    for ax in (left, right):
        ax.set_yticks(range(3))
        ax.set_ylim(2.5, -.5)
        ax.grid(axis='x', color=GRID)
        for spine in ('top', 'right', 'left'):
            ax.spines[spine].set_visible(False)
        ax.spines['bottom'].set_color(GRID)
        ax.tick_params(axis='both', labelcolor=INK, length=0, pad=6)
        ax.set_axisbelow(True)
    left.set_title('A  Accuracy for each scoring rule', loc='left', color=INK, fontsize=13, weight='bold', pad=15)
    left.set_yticklabels([label for _, label in metrics])
    left.set_xlabel('Accuracy (%)', color=INK, labelpad=8)
    left.set_xlim(0, 100)
    for label, roster, color, marker, offset in ARCHES:
        values = [100 * mean(scores[model]['all']['counts'][key] / doc['rows'] for model in roster) for key, _ in metrics]
        left.scatter(values, [i + offset for i in range(3)], color=color, label=label, marker=marker, s=58)
    left.legend(loc='upper left', bbox_to_anchor=(0, -.22), ncol=3, frameon=False, fontsize=9,
                      labelcolor=INK, handletextpad=.4, columnspacing=.8, borderaxespad=0)

    right.set_title('B  Decompose the paired gap', loc='left', color=INK, fontsize=13, weight='bold', pad=15)
    right.set_yticklabels([label for _, label, _ in differences])
    right.set_xlabel('KAM minus dot (percentage points)', color=INK, labelpad=8)
    right.set_xlim(-5, 24)
    right.axvline(0, color='#7d8c9d', linewidth=1, linestyle='--')
    right.axhspan(1.65, 2.35, color='#eef4fa', zorder=-1)
    for i, (metric, _, direction) in enumerate(differences):
        row = paired[metric]
        point = direction * row['KAM_minus_dot_mean']
        lo, hi = sorted(direction * val for val in row['fixed_seed_group_interval_95'])
        color = '#195599' if i == 2 else '#324b65'
        right.errorbar(point, i, xerr=[[point - lo], [hi - point]], fmt='o', color=color,
                       linewidth=1.5, capsize=4, markersize=7)
        label = f'{point:+.2f}'.replace('-', '−')
        right.annotate(label, (hi, i), xytext=(7, 0), textcoords='offset points', va='center',
                       color=color, fontsize=10, weight='bold' if i == 2 else 'normal')
    fig.text(.055, .034, 'The two components add to the joint gap. Intervals pair 41 source groups across the three fixed checkpoint pairs.',
             fontsize=10, color='#40556d')
    fig.savefig(path, facecolor=fig.get_facecolor(), metadata={'Software': 'KAM research replay'})
    plt.close(fig)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('safe_aggregate', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    raw = args.safe_aggregate.read_bytes()
    if sha256(raw).hexdigest() != LOCK:
        raise SystemExit('The pinned safe summary is required.')
    create(json.loads(raw), args.output)


if __name__ == '__main__':
    main()
