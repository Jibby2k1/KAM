"""Verify the ContractNLI qualifier census from plan and aggregate counts alone."""
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PLAN='e09c0f004d2fe1bb70cb9a639c63dba812526815b3b111c33e9499b9d45c73bf'
RECEIPT='b9f86562ff8ed6acceaa35dab0a9cc2edf10ae04731a899735f5ed536701de8f'


def get(name,pin):
    raw=(ROOT/name).read_bytes()
    assert sha256(raw).hexdigest()==pin
    return json.loads(raw)


def main():
    plan=get('plan.json',PLAN)
    repository=ROOT.parents[2]
    result=repository/'results/general_benchmarks_evidence_loss/ld-contractnli-donor-screen-census.json'
    raw=result.read_bytes()
    assert sha256(raw).hexdigest()==RECEIPT
    r=json.loads(raw)
    assert r['plan_sha256']==PLAN and r['publisher_train_only']
    assert r['old_geometry_preparer_sha256']==plan['previous_geometry_preparer_sha256']
    assert sha256((ROOT/'census.py').read_bytes()).hexdigest()==r['census_code_sha256']
    assert r['original_pilot_families_excluded_from_all_census_lanes']==8
    assert r['private_prior_packet_vote_or_scorekeeper_files_read']==r['publisher_development_or_test_members_opened']==r['new_review_packets_or_model_rows_created']==0
    assert r['semantic_irrelevance_judgments_created']==0
    parent=r['aggregate_paired_source_counts']
    cells=r['paired_counts_by_publisher_reference_class']
    for key,value in parent.items():
        if key!='original_clean_pairs_replayed_exactly':
            assert value==sum(row[key] for row in cells.values())
    for row in (parent,*cells.values()):
        n=row['original_geometry_rows']
        assert row['baseline_donors_screened']==n*2
        counts=[row[f'baseline_rows_with_{k}_flagged_donors'] for k in range(3)]
        assert sum(counts)==n and counts[1]+2*counts[2]==row['baseline_donors_with_markers']
        for key in ('screened_exact_padding','screened_flexible_padding'):
            assert row[f'{key}_available_rows']+row[f'{key}_unfilled_rows']==n
            assert counts[0]+row[f'{key}_replacement_rows_among_flagged']==row[f'{key}_available_rows']
    assert parent['original_geometry_rows']==667 and parent['original_clean_pairs_replayed_exactly']==398
    assert parent['screened_exact_padding_available_rows']==413 and parent['screened_flexible_padding_available_rows']==555
    assert cells['Contradiction']['screened_exact_padding_replacement_rows_among_flagged']==3<4
    for lane in r['family_and_hypothesis_capacity'].values():
        e,c=lane['family_count_by_publisher_class']['Entailment'],lane['family_count_by_publisher_class']['Contradiction']
        n=lane['independent_family_union']
        assert n==e+c-lane['cross_class_family_overlap']
        assert lane['exact_balanced_groups_per_class_ignoring_hypothesis_and_width']==min(e,c,n//2)
        assert lane['geometric_four_width_matched_hypotheses_with_disjoint_label_pairs_exist']
    print('Count-only source census, protection, and geometry arithmetic verified.')


if __name__=='__main__':
    main()
