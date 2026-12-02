"""Plot matched held performance and a separately labeled capacity construction."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f'Source hash differs for {path.name}')
    return json.loads(data)


def plot(output):
    source = checked(ROOT / 'receipts/capacity.safe.json', 'e3d43f5800bae196e267b6f07de2da0ba85c972c4d8249c9e18540b9ae9658bb')
    summary = source['study_result']
    suffix = 'exact_positive_twins'
    previous = source['prior_reproduced_shared_correct_counts']
    fitted = [previous['directional'], previous['directional_svd16']]
    constructed = [summary['chosen_exact_certificate'][suffix],
                   summary['exact_rank_truncation_results']['64'][suffix],
                   summary['exact_rank_truncation_results']['16'][suffix]]
    n = summary['components']
    assert n == 772 and fitted == [404, 404] and constructed == [772, 772, 601]

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0), sharex=True)
    fig.patch.set_facecolor('#f7f8fb')
    fig.subplots_adjust(left=.135, right=.97, bottom=.20, top=.65, wspace=.38)
    fig.text(.135, .92, 'Expressible directions and learned directions', size=17, weight='bold', color='#16273a')
    fig.text(.135, .845, 'Same 772 MASH-QA pairs and frozen embeddings', size=10.5, color='#40526a')

    settings = ((fitted, ('Full', 'Rank 16'), 'Learned on separate pairs', '235 original fit pairs', '#285b77'),
                (constructed, ('Full', 'Rank 64', 'Rank 16'), 'Constructed with the target labels', '772 target pairs supplied', '#895331'))
    for ax, (counts, labels, title, sub, color) in zip(axes, settings, strict=True):
        ax.set_facecolor('white')
        ax.text(0, 1.22, title, transform=ax.transAxes, size=11.5, weight='bold', color='#16273a')
        ax.text(0, 1.09, sub, transform=ax.transAxes, size=9, color='#40526a')
        ys = list(range(len(counts)))
        ax.barh(ys, counts, height=.48, color=color, zorder=2)
        for y, count in zip(ys, counts, strict=True):
            ax.text(count - 16, y, str(count), va='center', ha='right', color='white', weight='bold', size=10)
        ax.set_yticks(ys, labels)
        ax.invert_yaxis()
        ax.set_xlim(0, n + 12)
        ax.axvline(n, color='#8793a4', linewidth=.8, linestyle='--', zorder=1)
        ax.grid(axis='x', color='#e5eaf0', linewidth=.8, zorder=1)
        ax.tick_params(axis='both', length=0, labelsize=9, colors='#40526a')
        ax.spines[['left', 'top', 'right']].set_visible(False)
        ax.spines['bottom'].set_color('#bdc9d5')
        ax.set_xlabel('Pairs with exact strict direction', size=9.5, labelpad=9, color='#40526a')
    fig.savefig(output, dpi=200, metadata={'Description': 'Learned held performance and label-conditioned exact capacity'})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    plot(parser.parse_args().output)
