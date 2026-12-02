"""Plot the signed WikiText replication contrasts and measured training throughput."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    aggregate = json.loads(Path(__file__).with_name('held-aggregate.json').read_bytes())
    budgets = aggregate['budget_metrics']

    ink, muted, shape_first, shape_all = '#24303e', '#596779', '#137a77', '#bd673f'
    figure, (loss_axis, speed_axis) = plt.subplots(1, 2, figsize=(11.8, 5.2), width_ratios=(1.6, 1))
    figure.subplots_adjust(left=0.24, right=0.97, top=0.79, bottom=0.20, wspace=0.44)
    figure.text(0.05, 0.93, 'Independent WikiText byte-window replication', fontsize=18, weight='bold', color=ink)
    figure.text(0.05, 0.872, '256 held articles · three paired seeds · identical decoder size', fontsize=10, color=muted)

    loss_labels = ('Equal bytes · first layer', 'Equal bytes · all layers', 'Equal time · first layer', 'Equal time · all layers')
    y_positions = (3.4, 2.5, 1.25, 0.35)
    loss_axis.axvline(0, color=muted, linestyle='--', linewidth=1)
    for pos, (budget, arm) in zip(y_positions, (('equal_data', 'first'), ('equal_data', 'all'),
                                                 ('equal_time', 'first'), ('equal_time', 'all')), strict=True):
        row = budgets[budget]['loss_contrasts'][f'identity_minus_key_{arm}']
        point = -row['fixed_seed_mean']
        high, low = (-x for x in row['paired_95_interval_conditional_on_seeds'])
        color = shape_first if arm == 'first' else shape_all
        loss_axis.errorbar(point, pos, xerr=[[point - low], [high - point]], fmt='o', color=color,
                           capsize=4, elinewidth=2, markersize=6)
    loss_axis.set_yticks(y_positions, loss_labels)
    loss_axis.set_ylim(-0.25, 4)
    loss_axis.set_xlim(-0.0055, 0.0155)
    loss_axis.set_xticks((-0.005, 0, 0.005, 0.010, 0.015), ('−.005', '0', '+.005', '+.010', '+.015'))
    loss_axis.set_xlabel('Change from identity (nats per byte)', color=ink)
    loss_axis.set_title('Held loss', color=ink, loc='left', pad=13, weight='bold')
    loss_axis.text(0.99, 0.99, 'Higher loss →', transform=loss_axis.transAxes,
                   ha='right', va='top', fontsize=9, color=muted)

    arms = ('identity', 'key-first', 'key-all')
    labels = ('Identity', 'First layer', 'All layers')
    throughputs = [median(row['fixed_data_labels_per_s'] for row in aggregate['fixed_data_training_by_fit']
                          if row['arm'] == arm) / 1000 for arm in arms]
    speed_axis.barh(labels, throughputs, color=('#637995', shape_first, shape_all), height=0.45)
    for i, value in enumerate(throughputs):
        speed_axis.text(value - 6, i, f'{value:.1f}', ha='right', va='center', color='white', weight='bold')
    speed_axis.invert_yaxis()
    speed_axis.set_xlim(0, 230)
    speed_axis.set_xticks((0, 50, 100, 150, 200))
    speed_axis.set_xlabel('Thousands of training labels per second', color=ink)
    speed_axis.set_title('Training throughput on L4', color=ink, loc='left', pad=13, weight='bold')
    speed_axis.grid(axis='x', color='#dde3e9', linewidth=0.75)
    speed_axis.set_axisbelow(True)

    for axis in (loss_axis, speed_axis):
        axis.spines[['left', 'top', 'right']].set_visible(False)
        axis.spines['bottom'].set_color('#bfc7d0')
        axis.tick_params(axis='both', colors=ink, length=0, pad=6)
    figure.text(0.05, 0.063, 'Intervals resample articles with the three trained seeds held fixed.', fontsize=9, color=muted)
    figure.savefig(args.output, dpi=160, facecolor='white')


if __name__ == '__main__':
    main()
