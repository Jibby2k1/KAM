"""Generated exact clock, stable version, completeness, and noisy-table checks."""
from dataclasses import replace
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
import json

from e256_benchmark import (BM25, HERE, LOCK_SHA, SECOND, Row, bank_order, calibrate, exact_reader, interval_reader,
                            match_donors, ordered_json, render_time, table_census, verified)


def make(crate, version, second, nanos=0, stable=True, clock=True):
    return Row(crate, version, second*SECOND+nanos, second*SECOND if clock else None, stable)


def main():
    lock = json.loads(verified(HERE / 'SOURCE_LOCK_E256.json', LOCK_SHA, 1 << 20))
    names = ['data-core', 'data-core-extras', 'math-file', 'math-file-lru']
    pairs = match_donors(names, lock['donor_salt'])
    assert pairs == match_donors(reversed(names), lock['donor_salt'])
    assert {frozenset((left, right)) for left, right, _ in pairs} == {frozenset(names[:2]),frozenset(names[2:])}
    assert all(overlap > Fraction(1,3) for _, _, overlap in pairs)
    target = 'data-core'
    left, right = 8*SECOND, 12*SECOND
    anchor = make(target, '4.1.1', 6)
    appendix = make(target, '4.0.0', 10)
    prerelease = make(target, '9.0.0-rc.2', 11, stable=False)
    future = make(target, '5.0.0', 12, 1)
    border = make(target, '4.0.1', 12)
    donor = make('data-core-extras', '13.4.9', 8)
    sparse_unknown = make(target, '3.0.0', 2, clock=False)
    rows = bank_order([anchor, appendix, prerelease, future, border, donor, sparse_unknown], lock['row_salt'])
    assert render_time(right + 1) == '1970-01-01T00:00:12.000000001Z'
    for table in (rows, rows[::-1]):
        assert exact_reader(table, 'DATA_CORE', left) == anchor.key
        assert exact_reader(table, target, right) == border.key
        assert exact_reader(table, target, right+1) is None  # tied containing seconds are unresolved
        assert exact_reader(table, target, right, 'semver_order') == anchor.key
        assert interval_reader(table, target, left, right, complete=True) is True
        assert interval_reader(table, target, 3*SECOND, 5*SECOND, complete=True) is False
        assert interval_reader([donor, prerelease], target, left, right, complete=False) is None
        assert interval_reader([border], target, left, right, complete=False) is True
        assert exact_reader((sparse_unknown,), target, right) is None
        lexical = BM25(table, lock['bm25']['k1'], lock['bm25']['b'])
        assert len(lexical.retrieve('data core publication', 3)) == 3
        assert len(lexical.retrieve('data core publication', 16)) == len(table)
    changed = {'target': target, 'dyad': tuple(names[:2]), 'table': rows, 'label': 'changed', 'bin': 0,
               'left': left, 'right': right, 'gold': (anchor.key, border.key), 'absence': False,
               'nonplain_interval': True, 'postright_stable': True, 'nearest_qgram_overlap': True, 'capture_receipt_count': 4}
    stable = {**changed,'right':9*SECOND, 'gold': (anchor.key, anchor.key), 'absence': True,
              'label':'stable', 'bin':1, 'nonplain_interval': False}
    output = calibrate([changed, stable], lock)
    for order in ('hash_order','mirror'):
        assert output[order]['typed_exact']['all']['pair_correct'] == 2
        assert output[order]['typed_exact']['all']['interval_known_correct'] == 2
        assert output[order]['latest_cutoff_blind']['changed']['pair_correct'] == 0
        assert output[order]['semver_max_at_cutoff']['changed']['pair_correct'] == 0
        assert output[order]['bm25_top_16']['all']['endpoint_correct'] == 4
    narrow = {**lock, 'bm25': {**lock['bm25'], 'top_rows': [1]}}
    truncated = calibrate([changed, stable], narrow)
    assert truncated['hash_order']['bm25_top_1']['stable']['interval_unresolved'] == 1
    census = table_census([changed,stable], lock)
    assert census['independent_donor_dyads'] == 1 and census['typed_full_oracle_endpoints_checked'] == 8
    assert census['future_model_native_noise_floor_passed'] is False
    print(ordered_json({'status':'pass','generated_only':True,'raw_roles_or_scores_read':0,'closes_false_absence':True,
                        'cutoff_fraction_and_tie_covered':True,'role_order_mirrors':2,
                        'mirrored_typed_oracle_endpoints':8,'frozen_bm25_arithmetic_and_budget':True}).decode(), end='')


if __name__ == '__main__':
    main()
