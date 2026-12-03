"""Check decision outcomes on generated mock logits without a model."""

from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from canary_e558 import decision, verified_source


def synthetic_keys():
    pairs = []
    for cell in product((0, 1), repeat=3):
        for j in range(8):
            pairs.append([{'cell': cell, 'true_token_id': w, 'other_token_id': 1 - w,
                           'candidate_ids_ascending': [0, 1], 'shuffled_true_token_id': (1-w if j < 4 else w)}
                          for w in range(2)])
    return pairs


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--pack', type=Path, required=True)
    cli.add_argument('--prompts', type=Path, required=True)
    cli.add_argument('--stage-sha256', required=True)
    a = cli.parse_args()
    families, tokens = verified_source(SimpleNamespace(pack=a.pack, prompts=a.prompts, stage_sha256=a.stage_sha256))
    assert len(set(families)) == 64 and tokens.shape == (64, 2, 58)
    all_right = np.broadcast_to([[6., 0., 7.], [0., 6., 7.]], (64, 2, 3)).copy()
    keys = synthetic_keys()
    result = decision(all_right, keys)
    assert result['pass'] and result['primary_two_world_strict'] == 64 and result['shuffled_truth_both'] == 32
    assert result['unrestricted_both_exact'] == 0 and all(x == 8 for x in result['factual_cell_correct_of_eight'].values())
    all_right[:16, 0, :2] = 0
    result = decision(all_right, keys)
    assert result['pass'] and result['primary_two_world_strict'] == 48 and result['worlds'][0]['two_code_ties'] == 16
    all_right[16, 0, :2] = 0
    result = decision(all_right, keys)
    assert not result['pass'] and result['primary_two_world_strict'] == 47
    print(json.dumps({'blind_factual_pairs_verified': 64, 'exact_boundary_passed': 48,
                      'one_below_boundary_failed': 47, 'mock_group_vs_unrestricted': True, 'model_used': False}, sort_keys=True))


if __name__ == '__main__':
    main()
