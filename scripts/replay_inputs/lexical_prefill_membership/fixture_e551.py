"""Exact count and probability examples independent of the sealed data."""

import json
from types import SimpleNamespace

import numpy as np

from diagnose_e551 import SCOPE, code_groups, summary


class Engine:
    codes = {' gold': (0,), ' Gold': (2,), ' GOLD': (9, 0), ' teal': (1,),
             ' Teal': (3,), ' TEAL': (4,), ' split': (8, 7)}

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=list(self.codes[text]))

    def decode(self, ids, skip_special_tokens):
        assert not skip_special_tokens
        return next(text for text, values in self.codes.items() if list(values) == ids)


def main():
    groups = code_groups(Engine(), ['gold', 'teal', 'split'])
    assert groups == {0: (0, 2), 1: (1, 3, 4)}
    weights = np.array([[[10, 3, 2, 1, 1, 14], [3, 5, 3, 20, 1, 9]],
                        [[8, 7, 1, 7, 7, 2], [5, 5, 1, 0.5, 0.5, 1]]], dtype=float)
    targets = [(0, 1), (0, 1)]
    logits = np.log(weights)
    result = summary(logits, targets, groups)
    assert result['canonical_codes'] == 2 and result['accepted_case_tokens'] == 5
    first, second = (result['worlds'][name] for name in SCOPE)
    assert first['canonical_top1_count'] == 2 and first['group_top1_count'] == 1
    assert first['full_exact_count'] == 1 and first['strict_alternate_count'] == 2
    assert first['full_first_categories'] == {'outside_accepted_code_tokens': 1, 'canonical_target': 1}
    assert second['full_first_categories'] == {'other_case_of_target': 1, 'another_registered_identity': 1}
    assert second['canonical_top_tie_count'] == second['alternate_tie_count'] == second['group_top_tie_count'] == 1
    assert result['both_world_counts'] == {'strict_alternate': 1, 'canonical_top1': 1,
                                           'group_top1': 1, 'full_exact': 0}
    for row, world in enumerate((first, second)):
        ww = weights[:, row]
        gold = np.array(targets)[:, row]
        truth = ww[range(2), gold] / ww.sum(axis=1)
        assert abs(world['mean_full_nll'] + np.log(truth).mean()) < 1e-13
        assert abs(world['mean_canonical_roster_mass'] - (ww[:, :2].sum(axis=1) / ww.sum(axis=1)).mean()) < 1e-13
    shifted = summary(logits + np.array([[[128.], [-64.]], [[256.], [32.]]]), targets, groups)
    for world in SCOPE:
        for k, value in result['worlds'][world].items():
            updated = shifted['worlds'][world][k]
            assert (abs(updated - value) < 1e-12) if isinstance(value, float) else updated == value
    print(json.dumps({'rows': 4, 'count_contract': True, 'exact_probability_checks': 4,
                      'independent_shift_control': True}, sort_keys=True))


if __name__ == '__main__':
    main()
