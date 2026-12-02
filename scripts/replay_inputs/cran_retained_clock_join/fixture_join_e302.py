"""Generated completeness, uncertain competitors, exact identity and stable-control witnesses."""

from collections import defaultdict
import json

import join_clocks_e302 as e
from action_census_e299 import clock


def fixed(current='2.0',archives=('1.0','1.1'),name='Generated'):
    return {'name':name,'current_raw_version':current,'current_explicit_dcf_utc':None,
            'retained_archive_raw_versions':list(archives)}


def view(date):
    return {clock(date,'12:34:56')}


def main():
    change={'1.1':view('2024-09-01'),'2.0':view('2025-03-01')}
    first=e.ROLE_WINDOWS['development']
    changed,meta=e.qualify_case(fixed(),change,first)
    assert changed=='changed' and meta['retained_versions_without_publish_observation']==1
    assert meta['first_cutoff_certified']==meta['second_cutoff_certified']==1
    stable={'1.1':view('2024-09-01'),'2.0':view('2025-09-01')}
    assert e.qualify_case(fixed(),stable,first)[0]=='stable_with_positively_later_higher_version'
    assert e.qualify_case(fixed('1.1',('1.0',)),stable,first)[0]=='stable_without_positive_later_higher_control'
    unknown={'1.1':view('2024-09-01')}
    assert e.qualify_case(fixed(),unknown,first)[0]=='unresolved_cutoff_or_no_definite_version'
    conflicting={**stable,'2.0':view('2025-07-01')|view('2025-07-02')}
    assert e.qualify_case(fixed(),conflicting,first)[1]['retained_versions_invalid_or_conflicting_clock_observations']==1
    boundary={**stable,'2.0':view('2025-07-01')}
    assert e.qualify_case(fixed(),boundary,first)[0]=='unresolved_cutoff_or_no_definite_version'
    assert e.qualify_case(fixed('01.10-0',('01.10',)),stable,first)[0]=='numeric_equivalent_raw_versions_stop'

    source=[['2024-09-01','12:34:56','publish','Generated','1.1'],
            ['2025-09-01','12:34:56','publish','Generated','2.0.0'],
            ['2025-09-02','12:34:56','archive','Generated','2.0'],
            ['2025-09-03','12:34:56','publish','OtherPackage','2.0']]
    records,counts=e.row_sources(source,{'development':[fixed()]})
    assert counts['all_native_publish_rows_walked']==3
    assert counts['publish_rows_matching_exact_retained_raw_keys']==1
    assert counts['selected_package_publish_rows_outside_reconciled_retained_raw_keys']==1
    assert '2.0' not in records['Generated']
    only_positive=e.grade({'development':[fixed()]},defaultdict(dict,{'Generated':stable}))
    assert only_positive['development']['certified_source_cases']==1
    assert only_positive['development']['passes_minimum'] is False
    print(json.dumps({'status':'generated_complete_retained_clock_controls_passed',
                      'native_row_or_action_body_reads':0,'unknown_lower_version_does_not_block_higher':True,
                      'unknown_higher_and_ambiguous_cutoff_block':True,'stable_requires_positively_later_higher':True,
                      'archive_event_never_substitutes_for_publish':True,
                      'numeric_equivalent_does_not_join_raw_version':True},sort_keys=True))


if __name__=='__main__':
    main()
