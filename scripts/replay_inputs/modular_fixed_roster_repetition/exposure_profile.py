"""Compute count-only effective support for the frozen repetition schedules."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from repetition_fit import PLAN_PIN, commit, groups, manifest, save, schedule, setup


def profile(p, base, work, out):
    m, pin = manifest(p, work)
    fit, _, _, _, _ = groups(p)
    assert commit(fit) == m['unordered_roster_sha256']['fit']
    data = base.materialize(p['prime'], fit)
    table = {}
    for seed in p['paired_seeds']:
        streams, audit = schedule(p, fit, data, seed)
        assert all(audit[key] == m['schedule_by_seed'][str(seed)][key] for key in audit)
        table[str(seed)] = {}
        for mode, stream in streams.items():
            count = np.bincount(stream.ravel(), minlength=len(data[1])).astype(np.float64)
            _, y, group = (value.numpy() for value in data)
            group_count = np.bincount(group, weights=count)
            by_label = []
            for label in np.unique(y):
                freq = count[y == label]
                by_label.append((freq.sum() ** 2 / (freq @ freq)) / len(freq))
            table[str(seed)][mode] = {
                'effective_ordered_rows': float(count.sum() ** 2 / (count @ count)),
                'effective_unordered_groups': float(group_count.sum() ** 2 / (group_count @ group_count)),
                'mean_effective_ordered_row_fraction_within_label': float(np.mean(by_label)),
                'minimum_effective_ordered_row_fraction_within_label': float(np.min(by_label)),
            }
    save(out, {'protocol': p['protocol'], 'plan_sha256': PLAN_PIN, 'frozen_manifest_sha256': pin,
               'input': 'Frozen fit exposure schedules only, no model/evaluation outcomes.',
               'fit_only_effective_support_by_seed_and_mode_at_maximum_update': table})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--repo', type=Path, required=True)
    cli.add_argument('--work', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    p, helpers, _ = setup(args.repo.resolve())
    profile(p, helpers, args.work.resolve(), args.out.resolve())
