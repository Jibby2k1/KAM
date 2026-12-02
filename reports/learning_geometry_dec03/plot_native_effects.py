"""Plot matched native retrieval effects from aggregate-only score receipts."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
REPLAY = ROOT / 'scripts' / 'replay_inputs'


def read(subpath):
    with (REPLAY / subpath).open() as stream:
        return json.load(stream)


def effects():
    dev = read('finqa_hybrid_and_crossover/owner-E426-aggregate-v1.safe.json')
    fin = read('finqa_official_split_sensitivity/receipts/owner-grade.safe.json')['cohorts']['full']
    contract = read('contractnli_fixed_inventory_ranking/receipts/owner-e430-test-grade.safe.json')['metrics']
    direct = read('contractnli_direct_template_control/receipts/owner-e433-test-grade.safe.json')['supplement']['outcomes']
    return (
        ('FinQA development', 'Rank 16 minus hybrid · k = 3',
         dev['ordinary']['true_minus_blend']['complete_at_3'],
         dev['twins_audit']['true_minus_blend']['strict_exclusive_order'],
         'fixed_seed_cluster95_pp'),
        ('FinQA official test', 'Rank 16 minus hybrid · k = 3',
         fin['ordinary']['paired_descriptive']['complete@3']['e424_true_minus_supervised_blend'],
         fin['twins']['paired_descriptive']['twin_strict_exclusive']['e424_true_minus_supervised_blend'],
         'crossed_report_seed_cluster95_pp'),
        ('ContractNLI held', 'Rank 16 minus hybrid · k = 5',
         contract['ordinary_true_minus_control']['complete@5']['hybrid'],
         contract['twin_true_minus_control']['strict_exclusive_reversal']['hybrid'], 'paired_document95_pp'),
        ('ContractNLI held, direct control', 'Direct minus rank 16 · k = 5',
         direct['complete@5']['comparisons']['template_direct_minus_true']['primary'],
         direct['strict_exclusive_reversal']['comparisons']['template_direct_minus_true']['primary'],
         'crossed_template_pair_seed95_pp'),
    )


def draw(output):
    ink, muted, background = '#172334', '#52647a', '#fbfcfe'
    colors = ('#206e86', '#a94b36')
    labels = ('Complete support', 'Strict reversal')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': ink, 'axes.labelcolor': ink,
                         'xtick.color': muted, 'ytick.color': ink})
    fig, ax = plt.subplots(figsize=(12, 6.4), facecolor=background)
    fig.subplots_adjust(left=.32, right=.97, top=.72, bottom=.19)
    ax.set_facecolor(background)
    fig.text(.063, .91, 'Same evidence, two retrieval outcomes', fontsize=23, weight='bold')
    fig.text(.064, .846, 'Within-study changes in percentage points with paired 95% intervals', fontsize=12, color=muted)
    ax.axvline(0, color='#5f7286', lw=1.25, alpha=.9, zorder=2)
    ax.xaxis.grid(True, color='#d7e1eb', linewidth=.7, zorder=0)
    ax.set_xlim(-23, 41)
    ax.set_ylim(4.16, -.43)
    ticks, subtitles = [], []
    for i, (title, comparator, complete, strict, interval_key) in enumerate(effects()):
        y = i * 1.18
        ticks.append(y)
        subtitles.append(f'{title}\n{comparator}')
        for offset, color, record in zip((-.14, .14), colors, (complete, strict), strict=True):
            value = record['point_pp']
            lo, hi = record[interval_key]
            ax.errorbar(value, y + offset, xerr=[[value - lo], [hi - value]], color=color,
                        fmt='o', markersize=6, capsize=3, elinewidth=2.1, zorder=3)
    ax.set_yticks(ticks, subtitles, fontsize=10)
    ax.tick_params(axis='y', length=0, pad=12)
    ax.set_xlabel('Difference in percentage points', labelpad=10, fontsize=10)
    ax.set_xticks([-20, -10, 0, 10, 20, 30, 40])
    for spine in ax.spines.values():
        spine.set_visible(False)
    handles = [Line2D([0], [0], marker='o', color=c, lw=2, markersize=5, label=l) for c, l in zip(colors, labels, strict=True)]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.969, .807), ncol=2, frameon=False,
               handlelength=2, fontsize=10)
    fig.text(.064, .035, 'FinQA official test shares report families. ContractNLI repeats exact hypothesis templates.\n'
                         'Intervals preserve each study’s original component and seed resampling scope.', fontsize=9, color=muted)
    fig.savefig(output, dpi=180, facecolor=background)
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    draw(cli.parse_args().output)


if __name__ == '__main__':
    main()
