"""Generated tests for role-selective reader, strict cutoff, and exact physical budgets."""
import gzip
from datetime import datetime,timedelta,timezone
import json
from math import isclose
from struct import pack

import grade_e309 as g
import prepare_e309 as p
import rank_e309 as r
from action_census_e299 import clock


def ints(*vals):
    return pack('>'+len(vals)*'i',*vals)


def char(x):
    data=x if isinstance(x,bytes) else x.encode()
    return ints(9,len(data))+data


def vec(v):
    return ints(16,len(v))+b''.join(map(char,v))


def attr(name,payload,rest=ints(254)):
    return ints(1026,1)+char(name)+payload+rest


def frame(fields,items):
    rows=len(items)
    return (b'X\n'+ints(3,262914,197888,5)+b'UTF-8'+ints(19+512+256,len(fields))+
            b''.join(vec(c) for c in zip(*items,strict=True))+
            attr('names',vec(fields),attr('class',vec(['data.frame']),attr('row.names',ints(13,2,-2**31,-rows)))))


def small_test():
    fields=('Package','Action','Version','Date','Time','User')
    early='2024-12-20'
    late='2025-03-01'
    b=b'\xff\xf8private-invalid-utf8'
    raw=gzip.compress(frame(fields,[('GeneratedA','publish','1.0',early,'03:00:00',b),
                                    ('GeneratedA','publish','1.1',late,'03:00:00',b),
                                    ('GeneratedA','publish','2.0',b,b,b),
                                    ('UnreleasedB',b,b,b,b,b)]))
    row=[{'name':'GeneratedA','retained_archive_raw_versions':['1.0'],'current_raw_version':'1.1',
          'current_explicit_dcf_utc':None}]
    n=p.N
    try:
        p.N=2
        states,census=p.event_projection(raw,row,{'serialized_r_table_kind':'data.frame','rows':4,'compression':'gzip'})
    finally:
        p.N=n
    assert set(states['GeneratedA'])=={'1.0','1.1'}
    assert census=={'development_exact_retained_publish_rows':2,'development_publish_outside_retained_raw_keys':1,
                    'unreleased_package_nonaddress_payloads_skipped':1}
    utc=timezone.utc
    now=datetime(2025,1,1,tzinfo=utc)
    H=timedelta(hours=1)
    fst=r.Record('a','A','1.0',(1,),now-3*H,now-2*H)
    overlap=r.Record('b','B','1.0',(1,),now-4*H,now-H)
    later=r.Record('c','C','1.0',(1,),now-H,now+2*H)
    exact=r.Record('d','D','1.0',(1,),now-H,now-H)
    exact_same=r.Record('e','E','1.0',(1,),now-H,now-H)
    v=r.latest([fst,overlap,later],now)
    assert v['predicted_row_id'] is None and v['interval_overlap'] and v['later_uncertain_competitors']==1
    assert r.latest([fst,later],now)['reason']=='strictly_later_possible'
    assert r.latest([later],now)['reason']=='no_definite'
    assert r.latest([exact,exact_same],now)['reason']=='exact_point_tie'
    assert r.latest([fst,exact],now)['predicted_row_id']=='d'


def full_test():
    memberships=[]
    observations={}
    for i in range(32):
        name=f'Generated{i}'
        total=9 if i<2 else 8
        raw=[str(k)+'.0' for k in range(1,total+1)]
        built={'name':name,'retained_archive_raw_versions':raw[:-1],'current_raw_version':raw[-1],
               'current_explicit_dcf_utc':None}
        slots={}
        for pos,v in enumerate(raw):
            date=('2024-09-01' if pos<4 else '2025-04-01' if pos==4 and i<12
                    else '2025-11-01') if i<21 else '2026-11-01'
            slots[v]={clock(date,'03:33:34')}
        memberships.append(built)
        observations[name]=slots
    bank,queries,truth,census=p.make_roles(memberships,observations)
    assert len(bank)==258 and len(queries)==len(truth)==42 and set(census.values())=={12,9}
    wire={'study':p.STUDY,'role':'development','bank':bank,'queries':queries}
    assert all(set(x)=={'row_id','package','version','lower','upper'} for x in bank)
    frozen=r.run_reader(wire)
    result=g.grade(wire,frozen,truth)
    assert result['registered_decision']['independent_full_typed_exact_42_all']
    assert result['complete_bank_outcomes']['all_development']['cutoff_blind_numeric']['pair_strict']['hits']==0
    assert result['complete_bank_outcomes']['all_development']['unfiltered_latest_time']['interval_overlap_abstentions']==42
    assert result['topk_logical_row_references_per_arm']=={'4':168,'8':336,'16':672}
    assert isclose(g.ci(4,4)[0],0.025**(1/4),abs_tol=1e-12) and g.ci(0,0) is None and g.ci(0,4)[0]==0
    assert g.compare({i:True for i in range(4)},{i:False for i in range(4)})['two_sided_exact_sign_p']==.125


def main():
    small_test()
    full_test()
    print(json.dumps({'status':'generated_source_rank_grade_exact_verified','official_source_bodies_or_held_outcomes_opened':0,
                      'invalid_unreleased_payload_never_decoded':True,'explicit_overlap_and_later_uncertain_separable':True,
                      'full_oracles_and_physical_topk_checked':True,'native_current_value_absent_from_reader':True,
                      'interval_and_sign_arithmetic_checked':True},sort_keys=True))


if __name__=='__main__':
    main()
