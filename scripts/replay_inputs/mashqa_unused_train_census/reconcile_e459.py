"""Derive exact unused strict and tighter matched bounds using safe receipts only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

CENSUS='5e585ae13e7a6142218982194022d8725e7d9195a2e1af69800d14002539bcbd'
CAPACITY='b61dc2ee121e74aa5108eb8b7700dcdf85b6f721e4a366fa3330ab04f022c246'


def verified(path,checksum):
    raw=path.read_bytes()
    assert sha256(raw).hexdigest()==checksum
    return json.loads(raw)


def reconcile(census,old):
    assert census['validation_or_test_members_opened']==census['model_or_score_reads']==0
    assert census['exact_e450_fit_tuning_reader_support_and_receipt_replay'] is True
    used=census['source_status_counts']
    original=old['strict_pair_stages_by_literal_role']['train']
    train_pure=original['eligible_components_before_role_reservations']-original['eligible_components_touching_another_role']
    e450_consumed=sum(used[r]['strict_component_count'] for r in ('fit','tuning'))
    unused=train_pure-e450_consumed
    candidates=used['unclassified']['strict_component_count']
    contaminated=candidates-unused
    assert 0<=contaminated<=census['unclassified_components_inside_full_mixed_components']
    assert census['held_free_untouched_capacity_intervals']['strict_component_count'][0]<=unused<=census['held_free_untouched_capacity_intervals']['strict_component_count'][1]
    exact={}
    for key in ('canonical_strict_pair_has_matched_controls','any_strict_pair_has_matched_controls'):
        value=used['unclassified'][key]
        assert 0<=value<=candidates
        exact[key]=[max(0,value-contaminated),min(value,unused)]
    assert exact['any_strict_pair_has_matched_controls'][0]>=400
    return {'study':'kam-e459-aggregate-only-strict-capacity-reconciliation-v1','e459_census_sha256':CENSUS,
            'e448_capacity_sha256':CAPACITY,'original_pure_train_strict_components':train_pure,
            'e450_consumed_pure_train_strict_components':e450_consumed,'unused_pure_train_strict_components_exact':unused,
            'unclassified_strict_components_of_mixed_custody_exact':contaminated,
            'unclassified_nonstrict_components_of_mixed_custody_exact':census['unclassified_components_inside_full_mixed_components']-contaminated,
            'refined_matchable_untouched_pure_train_component_intervals':exact,
            'actual_component_membership_recovered':False,'native_or_model_files_opened':0}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--census',type=Path,required=True)
    p.add_argument('--original-capacity',type=Path,required=True)
    a=p.parse_args()
    result=reconcile(verified(a.census,CENSUS),verified(a.original_capacity,CAPACITY))
    print(json.dumps(result,sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
