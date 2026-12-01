"""Sensitivity of six-block paired binary outcomes to within-source dependence."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

TRIALS = 80_000
SEED = 154921110
T5 = 2.570581835636305


def simulate(size, d, effect, rho, sequence):
    rng = np.random.default_rng(sequence)
    marginal = np.array(((d + effect) / 2, (d - effect) / 2, 1 - d))
    if rho:
        distribution = rng.dirichlet((1 / rho - 1) * marginal, size=(TRIALS, 6))
    else:
        distribution = np.broadcast_to(marginal, (TRIALS, 6, 3))
    discordance = distribution[:, :, :2].sum(axis=-1)
    n_discord = rng.binomial(size, discordance)
    n_positive = rng.binomial(n_discord, distribution[:, :, 0] / discordance)
    raw = 2 * n_positive - n_discord
    rows = raw / size
    mean = rows.mean(axis=1)
    halfwidth = T5 * rows.std(axis=1, ddof=1) / np.sqrt(6)
    lower, upper = mean - halfwidth, mean + halfwidth
    sign_sum = np.abs(raw.sum(axis=1))
    at_least_observed = np.zeros(TRIALS, dtype=np.uint8)
    for signs in product((-1, 1), repeat=6):
        at_least_observed += np.abs((raw * signs).sum(axis=1)) >= sign_sum
    positive_sign_flip = (at_least_observed <= 3) & (mean > 0)
    # Compare procedures at the same two-sided 5% nominal level.
    return {'role_pairs_per_block': size, 'case_discordance': d, 'true_change': effect,
            'within_source_correlation': rho,
            'median_t_interval_halfwidth_points': float(100 * np.median(halfwidth)),
            'within_two_sided_t_interval': int(np.count_nonzero((lower <= effect) & (effect <= upper))),
            'positive_t_lower_endpoint': int(np.count_nonzero(lower > 0)),
            'positive_exact_sign_flip': int(np.count_nonzero(positive_sign_flip)),
            'both_confirmations': int(np.count_nonzero((lower > 0) & positive_sign_flip)),
            'both_and_sample_at_least_10_points': int(np.count_nonzero(
                (lower > 0) & positive_sign_flip & (mean >= .1 - 1.e-12))),
            'all_block_point_estimates_strictly_positive': int(np.count_nonzero((raw > 0).all(axis=1)))}


def main(output):
    dimensions = list(product((43, 128), (.2, .4, .6), (0., .03, .05, .1, .15), (0., .01, .03, .05)))
    assert all(min(d - effect, 1 - d) > 0 for _, d, effect, _ in dimensions)
    sequences = np.random.SeedSequence(SEED).spawn(len(dimensions))
    rows = [simulate(s, d, e, r, z) for (s, d, e, r), z in zip(dimensions, sequences, strict=True)]
    assert all(x['positive_exact_sign_flip'] == x['all_block_point_estimates_strictly_positive'] for x in rows)
    receipt = {'protocol': 'six-block-revision-power-dirichlet-multinomial-v1',
               'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(), 'replicates_per_cell': TRIALS,
               'seed_sequence_entropy': SEED, 'numpy_version': np.__version__, 'simulated_only': True,
               'independently_sampled_blocks': 6, 'exact_randomization_configurations': 64,
               'training_and_domain_variance_modeled': False, 't_quantile_975_df5': T5, 'cells': rows}
    with output.open('x', encoding='utf-8') as file:
        json.dump(receipt, file, sort_keys=True, indent=2)
        file.write('\n')
    for row in rows:
        if row['role_pairs_per_block'] == 128 and row['case_discordance'] == .4 and row['true_change'] in (0., .1):
            print(json.dumps(row, sort_keys=True))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    main(parser.parse_args().output)
