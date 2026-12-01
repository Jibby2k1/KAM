"""Compute the independent block-direction probabilities at infinite cases per block."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import comb
from pathlib import Path

import scipy
from scipy.special import betaincc


def probability_at_least(success_chance, blocks, required):
    return sum(comb(blocks, k) * success_chance**k * (1 - success_chance)**(blocks - k)
               for k in range(required, blocks + 1))


def cutoff(blocks):
    for k in range(blocks // 2 + 1, blocks + 1):
        if 2 * probability_at_least(.5, blocks, k) <= .05:
            return k
    raise ValueError('No two-sided sign rejection possible')


def main(output):
    rows = []
    for rho in (0., .01, .03, .05):
        if rho:
            concentration = 1 / rho - 1
            block_positive = float(betaincc(.25 * concentration, .15 * concentration, .5))
        else:
            block_positive = 1.
        rows.append({'within_source_correlation': rho, 'probability_positive_block': block_positive,
                     'designs': {blocks: {'required_positive_blocks': cutoff(blocks),
                                          'limit_positive_sign_decision': probability_at_least(
                                              block_positive, blocks, cutoff(blocks))}
                                 for blocks in (6, 8, 10, 12)}})
    model = {'protocol': 'six-source-block-direction-large-case-limit-v1', 'simulated_experiment': True,
             'limit_given_model': 'Number of cases tends to infinity while independent block count stays fixed',
             'true_change': .1, 'case_discordance': .4, 'scipy_version': scipy.__version__,
             'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(), 'cells': rows}
    with output.open('x', encoding='utf-8') as file:
        json.dump(model, file, indent=2, sort_keys=True)
        file.write('\n')
    for row in rows:
        print(row['within_source_correlation'], row['designs'])


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    main(parser.parse_args().output)
