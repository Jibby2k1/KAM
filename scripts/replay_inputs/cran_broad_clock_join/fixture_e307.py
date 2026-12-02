"""Generated exact cutoff and independent cause diagnostics, without native or network reads."""
from collections import defaultdict
from datetime import timedelta
import json

import run_e307 as study
from action_census_e299 import clock


def certain(day):
    return clock(day.date().isoformat(),'12:00:00Z')


def civil(day):
    return clock(day.date().isoformat(),'01:00:00')


def scenario(role,i):
    a,b=study.clocks.ROLE_WINDOWS[role]
    category=i%8
    selector={'name':f'Generated{role.title()}{i}','retained_archive_raw_versions':['1.0','1.1'],
              'current_raw_version':'2.0','current_explicit_dcf_utc':None}
    before={certain(a-timedelta(days=90))}
    known_old={'1.1':before}
    if category==0:
        later={certain(a+timedelta(days=50))}
    elif category==1:
        later={certain(b+timedelta(days=50))}
    elif category==2:
        later=set()
    elif category==3:
        later={civil(b)}
    elif category==4:
        later={certain(b+timedelta(days=1)),certain(b+timedelta(days=2))}
    elif category==5:
        known_old={'1.0':{certain(b+timedelta(days=2))},'1.1':{certain(b+timedelta(days=2))}}
        later={certain(b+timedelta(days=3))}
    elif category==6:
        selector['retained_archive_raw_versions']=['1.1','2.0.0']
        later={certain(b+timedelta(days=2))}
    else:
        selector['retained_archive_raw_versions']=['1.0']
        selector['current_raw_version']='1.1'
        later=set()
    return selector,dict(known_old,**({'2.0':later} if later else {}))


def main():
    roles={}
    observed=defaultdict(dict)
    for role in ('development','held'):
        rows=[]
        for i in range(32):
            case,stamp=scenario(role,i)
            rows.append(case)
            observed[case['name']]=stamp
        roles[role]=rows
    result,typed=study.aggregates(roles,observed)
    for r,source in result.items():
        assert source['passes_minimum'] is True and source['case_statuses']['changed']==4
        assert source['case_statuses']['stable_with_positively_later_higher_version']==4
        assert source['case_statuses']['stable_without_positive_later_higher_control']==4
        second=list(typed[r].values())[1]
        assert second=={'certified_maximum_raw_version':12,'missing_exact_possible_competitor_clock':4,
                        'highest_possible_interval_crosses_boundary':4,'conflicting_or_invalid_possible_competitor_clock':4,
                        'no_possibly_eligible_retained_version':4,'retained_rank_alias_conflict':4}
    print(json.dumps({'status':'generated_independent_typed_endpoint_diagnosis_passed',
                      'groups_per_role':32,'diagnostic_partition_matches_inherited':True,
                      'lower_unknown_does_not_block_higher_confirmed':True,'stable_requires_later_higher':True,
                      'native_or_held_data_opened':0},sort_keys=True))


if __name__=='__main__':
    main()
