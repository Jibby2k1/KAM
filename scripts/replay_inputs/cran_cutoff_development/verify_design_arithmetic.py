"""Compute E309 protocol dimensions using only already available safe source counts."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

E307='6986013f68ec7233d188260f8cb2a5b836600d358d3505fe71a56637c64d6896'


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--safe-clock-aggregate',type=Path,required=True)
    a=p.parse_args()
    raw=a.safe_clock_aggregate.read_bytes()
    if sha256(raw).hexdigest()!=E307:
        raise ValueError('wrong safe E307 receipt')
    root=json.loads(raw)
    groups=root['family_role_results']
    answer={}
    for role,out in groups.items():
        bins=out['case_statuses']
        rows=out['retained_clock_census']['retained_raw_versions']
        changed=bins['changed']
        stable=bins['stable_with_positively_later_higher_version']
        pairs=changed+stable
        answer[role]={'changed':changed,'stable':stable,'pairs':pairs,'endpoints':2*pairs,'role_bank_rows':rows,
                      'full_native_row_exposures_per_scoring_arm':2*pairs*rows,
                      'physical_rows_per_topk_arm_all_three_budgets':2*pairs*sum((4,8,16)),
                      'perfect_changed_exact_binomial_lower_95':0.025**(1/changed),
                      'minimum_two_sided_exact_sign_probability_for_changed_class':2.0/(2**changed)}
    assert answer['development']['pairs']==21 and answer['held']['pairs']==17
    print(json.dumps({'safe_aggregate_sha256':E307,'design_arithmetic':answer,
                      'original_rows_queries_or_scores_opened':0},sort_keys=True))


if __name__=='__main__':
    main()
