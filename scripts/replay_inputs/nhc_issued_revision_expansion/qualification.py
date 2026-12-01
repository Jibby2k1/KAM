"""Count exact frozen NHC source capacity with two distinct matching methods."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

import expanded_parser as dialect
from fetch import HERE,LOCK,load,save,sha


def resources(event,group):
    return {('group',group),*(('issue_day',x) for x in dialect.days(event))}


def exact_match(events,groups):
    held=[resources(event,g) for event,g in zip(events,groups,strict=True)]
    kinds={item:i for i,item in enumerate(sorted(set.union(set(),*held),key=str))}
    bits=[sum(1<<kinds[k] for k in row) for row in held]
    changed=[i for i,e in enumerate(events) if e['changed']]
    stable=[i for i,e in enumerate(events) if not e['changed']]
    edges={i:tuple(j for j in stable if events[i]['bin']==events[j]['bin'] and bits[i]&bits[j]==0) for i in changed}
    @lru_cache(maxsize=None)
    def solve(index,occupied):
        if index==len(changed):
            return ()
        i=changed[index]
        possibilities=[solve(index+1,occupied)]
        for j in edges[i]:
            joined=bits[i]|bits[j]
            if not occupied&joined:
                possibilities.append(((i,j),)+solve(index+1,occupied|joined))
        return min(possibilities,key=lambda q:(-len(q),q))
    witness=solve(0,0)
    return witness,sum(map(len,edges.values()))


def subset_capacity(events,groups):
    # If a subset has globally disjoint role resources, complete bipartite matching
    # within a bin exists exactly when its counts of changed and stable storms agree.
    for k in range(len(events)//2,-1,-1):
        for subset in combinations(range(len(events)),2*k):
            seen_components={groups[i] for i in subset}
            if len(seen_components)!=2*k:
                continue
            days=[day for i in subset for day in dialect.days(events[i])]
            if len(set(days))!=len(days):
                continue
            histogram=Counter((events[i]['bin'],events[i]['changed']) for i in subset)
            if all(histogram[band,True]==histogram[band,False] for band,_ in histogram):
                return k
    raise AssertionError('Empty maximum match is available')


def verified_counts(events,groups):
    selected,edges=exact_match(events,groups)
    cap=subset_capacity(events,groups)
    if len(selected)!=cap:
        raise ValueError('Independent exact subset and edge matching disagree')
    commit=[]
    taken=set()
    for a,b in selected:
        first,second=events[a],events[b]
        assert first['changed'] and not second['changed'] and first['bin']==second['bin']
        for idx in (a,b):
            roles=resources(events[idx],groups[idx])
            if roles & taken:
                raise ValueError('Realized witness reused a storm family or UTC issue date')
            taken |= roles
        commit.append([first['atcf'],second['atcf']])
    return {'capacity':cap,'edges':edges,'components':len(set(groups))},commit,taken


def audit(work,plan,out):
    spec=load(HERE/'selection-lock.json',LOCK)
    seen=load(HERE/'execution-lock.json')
    expected=load(plan,seen['advisory_plan_sha256'])
    for field,name in (('transport_sha256','fetch.py'),('metadata_sha256','metadata.py'),('outcome_parser_sha256','qualification.py'),
                       ('prior_parser_sha256','prior_parser.py'),('expanded_parser_sha256','expanded_parser.py')):
        if seen[field]!=sha((HERE/name).read_bytes()):
            raise ValueError('Software differs from frozen source census')
    for phase,pin in expected['earlier_metadata_sha256'].items():
        load(work/f'{phase}-fetch.json',pin)
    actual=load(work/'advisory-fetch.json')
    responses=actual['responses']
    if len(responses)!=len(expected['requests']) or any(any(row[f]!=item[f] for f in item) for row,item in zip(responses,expected['requests'],strict=True)):
        raise ValueError('Frozen source roster differs from acquired order')
    if actual['total_body_bytes']>spec['acquisition']['maximum_all_response_bytes']:
        raise ValueError('Applied total transfer cap exceeded')
    if any(int(v['atcf'][-4:]) in spec['prior_pilot_years_excluded'] for v in responses):
        raise ValueError('Pilot storm identities overlap the fresh roster')
    extracted,counts=dialect.source_events(work,expected,actual)
    ordinary=dialect.components(extracted,False)
    strict=dialect.components(extracted,True)
    owners=defaultdict(set)
    for i,record in enumerate(extracted):
        owners[strict[i]].add(record['block'])
    excluded={i for i,g in enumerate(strict) if len(owners[g])>1}
    report={}
    seen_roles=set()
    sealed={}
    for row in spec['index_roster']:
        block=f'{row["year"]}-{row["atcf_prefix"].lower()}'
        indices=[i for i,item in enumerate(extracted) if item['block']==block and i not in excluded]
        prior,_,_=verified_counts([extracted[i] for i in indices],[ordinary[i] for i in indices])
        final,pairs,taken=verified_counts([extracted[i] for i in indices],[strict[i] for i in indices])
        if taken & seen_roles:
            raise ValueError('Conservative source witness reused a cross-block role')
        seen_roles |= taken
        report[block]={'study_role':row['phase'],'typed_admission_counts':dict(counts[block]),
                       'metadata':expected['diagnostics'][block], 'without_temporal_coalescence':prior,'conservative':final}
        sealed[block]=pairs
    gates=spec['gates']
    by_phase={phase:{k:v['conservative']['capacity'] for k,v in report.items() if v['study_role']==phase} for phase in ('fit','development','test')}
    test=by_phase['test']
    cap_per_block={block:min(cnt,gates['test_max_credit_per_block']) if cnt>=gates['test_min_per_counted_block'] else 0 for block,cnt in test.items()}
    qualified=sum(a>0 for a in cap_per_block.values())
    final_credit=sum(cap_per_block.values())
    test_pass=qualified>=gates['test_required_qualified_blocks'] and final_credit>=gates['test_required_total_pairs']
    dev_pass=len(by_phase['development'])==2 and all(cnt>=gates['development_min_each'] for cnt in by_phase['development'].values())
    fit_pass=all(cnt>=gates['fit_reserve_min_each_if_training'] for cnt in by_phase['fit'].values())
    result={'source_archive':'NOAA/NWS/NHC official Forecast/Advisory archive',
            'scope_lock_sha256':LOCK,'execution_lock_sha256':sha((HERE/'execution-lock.json').read_bytes()),
            'advisory_plan_sha256':seen['advisory_plan_sha256'],'advisory_capture_sha256':sha((work/'advisory-fetch.json').read_bytes()),
            'phase_totals':{'body_request_slots':len(responses),'successful_bodies':sum(x['status']=='ok' for x in responses),'all_body_bytes':actual['total_body_bytes']},
            'excluded_cross_block_component_rows':len(excluded),'control_and_target_witness_sha256':sha(json.dumps(sealed,sort_keys=True).encode()),
            'by_block':report,'max_matched_pairs_by_phase_block':by_phase,'test_eligible_pairs_after_dispersion_cap':cap_per_block,
            'test_total_credited_pairs':final_credit,'test_nonempty_block_count':qualified,'test_source_gate':test_pass,
            'test_pair_floor_deficit':max(0,gates['test_required_total_pairs']-final_credit),'test_block_floor_deficit':max(0,gates['test_required_qualified_blocks']-qualified),
            'development_gate':dev_pass,'reserve_fit_gate_if_training':fit_pass,'full_source_admission':test_pass and dev_pass,
            'earlier_pilot_overlap':False,'verified_historical_first_web_arrival_blocks':0,'no_readers_or_models':True}
    save(out,result)
    print(sha(out.read_bytes()),'checked',len(extracted),'heldout credited',final_credit,'blocks',qualified)


def fixture():
    dialect.fixture()
    synthetic=[]
    for i,offset in enumerate((0,1,110,220,260,330)):
        tm=dialect.datetime(2017,5,1,3,tzinfo=dialect.UTC)+offset*dialect.HOUR
        synthetic.append({'atcf':f'test{i}','start':tm,'newer':tm+12*dialect.HOUR,'valid':tm+21*dialect.HOUR,
                          'block':'test','commitments':{i},'changed':i%2==0,'bin':1})
    for conservative in (False,True):
        groups=dialect.components(synthetic,conservative)
        counts,_,_=verified_counts(synthetic,groups)
        assert counts['capacity']==2
    assert verified_counts(synthetic[2:4],[1,2])[0]['capacity']==1
    assert verified_counts(synthetic[2:4],[1,1])[0]['capacity']==0
    print('Independent exact four-resource matching and holdout support fixtures passed.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fixture',action='store_true')
    for n in ('work','plan','out'):
        p.add_argument('--'+n,type=Path)
    args=p.parse_args()
    fixture() if args.fixture else audit(args.work,args.plan,args.out)
