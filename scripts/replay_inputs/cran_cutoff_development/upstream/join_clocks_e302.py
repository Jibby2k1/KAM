"""Conservative cutoff decisions over a sealed complete retained CRAN membership."""

from argparse import ArgumentParser
from collections import Counter,defaultdict
from datetime import datetime
import json
from pathlib import Path

import membership_e302 as membership
from membership_e302 import PROTOCOL,ROLES,STUDY

from acquire_e299 import Stop as TransportStop,capture,read_expect
from action_census_e299 import CUTS,clock,version_num
from xdr_e299 import Reader,Unsupported,inflate

BODY='eec1f88d15243d29cbd52ce210106d025fffa2415f070b50d67d192cd5ab176e'
ROLE_WINDOWS=dict(zip(ROLES,((CUTS[0],CUTS[1]),(CUTS[1],CUTS[2])),strict=True))


def answer(ranks,clocks,cutoff):
    definite=None
    possible=None
    for _,identity in ranks:
        observed=clocks.get(identity)
        if observed is not None and observed.upper<=cutoff:
            definite=identity
        if observed is None or observed.lower<=cutoff:
            possible=identity
    return definite if definite is not None and definite==possible else None


def row_sources(reader,picks):
    exact={row['name']:set(row['retained_archive_raw_versions'])|{row['current_raw_version']}
           for rows in picks.values() for row in rows}
    observations=defaultdict(lambda:defaultdict(set))
    native_publishes=0
    shown_identity_publishes=0
    retained_identity_publishes=0
    outside_reconciled_retained_rows=0
    for day,at,action,pkg,rawver in reader:
        if action!='publish':
            continue
        native_publishes+=1
        if pkg not in exact:
            continue
        shown_identity_publishes+=1
        if rawver not in exact[pkg]:
            outside_reconciled_retained_rows+=1
            continue
        retained_identity_publishes+=1
        observations[pkg][rawver].add(clock(day,at))
    metadata={'all_native_publish_rows_walked':native_publishes,
              'publish_rows_for_selected_roster_packages':shown_identity_publishes,
              'publish_rows_matching_exact_retained_raw_keys':retained_identity_publishes,
              'selected_package_publish_rows_outside_reconciled_retained_raw_keys':outside_reconciled_retained_rows}
    return observations,metadata


def qualify_case(p,observed,cutoffs):
    first,second=cutoffs
    detail=Counter()
    ranks=sorted((version_num(v),v) for v in (*p['retained_archive_raw_versions'],p['current_raw_version']))
    clocks={}
    for rank,identity in ranks:
        stamps=observed.get(identity)
        detail['retained_raw_versions']+=1
        if not stamps:
            detail['retained_versions_without_publish_observation']+=1
        elif len(stamps)==1 and None not in stamps:
            detail['retained_versions_one_typed_clock_observation']+=1
            clocks[identity]=next(iter(stamps))
        else:
            detail['retained_versions_invalid_or_conflicting_clock_observations']+=1
    detail['retained_later_raw_version_candidates_with_typed_clock']=sum(c.lower>second for c in clocks.values())
    current=clocks.get(p['current_raw_version'])
    if p['current_explicit_dcf_utc'] is None:
        detail['current_dcf_has_no_typed_comparison_clock']+=1
    elif current is None:
        detail['current_action_clock_unresolved_for_dcf_comparison']+=1
    else:
        native=datetime.fromisoformat(p['current_explicit_dcf_utc'])
        relation='inside' if current.lower<=native<=current.upper else 'outside'
        detail[f'current_explicit_dcf_{relation}_action_interval']+=1
    if len({r for r,_ in ranks})<len(ranks):
        return 'numeric_equivalent_raw_versions_stop',detail
    a=answer(ranks,clocks,first)
    b=answer(ranks,clocks,second)
    detail['first_cutoff_certified']+=a is not None
    detail['second_cutoff_certified']+=b is not None
    if a is None or b is None:
        return 'unresolved_cutoff_or_no_definite_version',detail
    if a!=b:
        membership.need(version_num(a)<version_num(b),'observed version rank decreases when cutoff increases')
        return 'changed',detail
    rank=version_num(a)
    if any(v>rank and k in clocks and clocks[k].lower>second for v,k in ranks):
        return 'stable_with_positively_later_higher_version',detail
    return 'stable_without_positive_later_higher_control',detail


def grade(picks,observations):
    tables={}
    for role,entries in picks.items():
        hits=Counter()
        details=Counter()
        for package in entries:
            result,counters=qualify_case(package,observations[package['name']],ROLE_WINDOWS[role])
            hits[result]+=1
            details.update(counters)
        changed=hits['changed']
        stable=hits['stable_with_positively_later_higher_version']
        membership.need(sum(hits.values())==len(entries),'frozen source family count changed')
        tables[role]={'families':len(entries),'certified_source_cases':changed+stable,'case_statuses':dict(hits),
                      'retained_clock_census':dict(details),'every_family_is_used_once':True,
                      'changed_floor':2,'stable_floor':2,'passes_minimum':changed>=2 and stable>=2}
    return tables


def read_membership(stage,safe_sha,roster,prior):
    membership.checked_directory(stage)
    safe=json.loads(membership.checked(stage/'membership-safe.json',safe_sha))
    field=stage/'owner-membership-private.json'
    a=json.loads(membership.checked(field,safe['private_membership_sha256']))
    membership.need(not field.is_symlink() and field.stat().st_mode&0o077==0,'sealed exact owner membership boundary')
    expected=membership.roster(roster,prior)
    out=a['roles']
    membership.need(safe['study']==a['study']==STUDY and safe['status']=='retained_membership_qualified' and
                    safe['action_log_body_reads']==safe['distribution_bytes']==safe['typed_cutoff_pairs']==0 and
                    safe['prospective_protocol_sha256']==a['protocol_sha256']==PROTOCOL and
                    safe['native_action_anchor_aggregate_sha256']==a['action_aggregate_sha256']==membership.E299 and
                    set(out)==set(expected)==set(ROLES) and all(len(out[r])==len(expected[r])==4 for r in ROLES),
                    'wrong role or membership seal for action join')
    for role,carriers in out.items():
        mapping={membership.key('family-identity',fam):set(values) for fam,values in expected[role].items()}
        membership.need(len({c['family'] for c in carriers})==4 and set(mapping)=={c['family'] for c in carriers},
                        'frozen family IDs or roles changed')
        for p in carriers:
            archived=p['retained_archive_raw_versions']
            v=p['current_raw_version']
            membership.need(p['name'] in mapping[p['family']] and archived and archived==sorted(set(archived)) and
                            all(membership.version_identity(x) for x in (v,*archived)) and v not in archived,
                            'exact raw selected membership changed')
    membership.need(len({p['name'] for rows in out.values() for p in rows})==8,'package identities cross roles')
    return out


def main():
    p=ArgumentParser(description=__doc__)
    for k in ('membership-stage','head-receipt','action-receipt','prior-roster','roster','output'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--membership-sha256',required=True)
    a=p.parse_args()
    membership.checked_directory(a.output.parent)
    membership.need(not a.output.exists(),'exact fresh join output')
    membership.checked(Path(__file__).with_name('PROTOCOL_E302.md'),PROTOCOL)
    picks=read_membership(a.membership_stage,a.membership_sha256,a.roster,a.prior_roster)
    prior=json.loads(membership.checked(a.action_receipt,membership.E299))
    membership.need(prior['status']=='official_action_source_census_complete' and prior['two_exact_GET_bodies_match'] and
                    all(x['sha256']==BODY for x in prior['transport_receipts']),'E299 pinned official body linkage mismatch')
    want=read_expect(a.head_receipt)
    calls=[]
    error=None
    tables=None
    source=None
    data=None
    try:
        data=capture(want,calls)
        membership.need(all(x['sha256']==BODY for x in calls),'exact official E299 body changed')
    except (TransportStop,ValueError):
        error='exact_official_action_transport_stop'
    if error is None:
        try:
            raw,compression=inflate(data)
            r=Reader(raw)
            layout=r.layout()
            obs,source=row_sources(r.projected_rows(layout),picks)
            membership.need(source['all_native_publish_rows_walked']==prior['native_projection']['action_counts']['publish'] and
                            layout.count==prior['native_projection']['rows'] and
                            compression==prior['native_projection']['compression'] and 'User' in layout.names,
                            'bounded direct row projection diverges from qualified native aggregate')
            tables=grade(picks,obs)
            del raw,obs,r
        except (Unsupported,ValueError,OSError,OverflowError,MemoryError):
            error='sealed_inert_action_projection_or_census_stop'
    del data
    pass_=error is None and tables is not None and all(t['passes_minimum'] for t in tables.values())
    summary={'study':STUDY,'status':'source_family_cutoff_roster_qualified' if pass_ else 'source_family_cutoff_roster_stop',
             'failure':error,'source_membership_receipt_sha256':a.membership_sha256,'E299_action_aggregate_sha256':membership.E299,
             'protocol_sha256':PROTOCOL,'action_transport_receipts':calls,'source_row_coverage':source,
             'scope':'cutoff choices within same frozen official retained roster under broad UTC uncertainty',
             'held_independent_source_role_only':True,'family_role_results':tables,
             'roster_floor_met_both_roles':pass_,'qualified_benchmark_or_model_eval_rows':0,
             'source_rows_or_bodies_written':0,'user_values_decoded':0,'distribution_bytes':0,
             'model_calls':0,'cluster_transfers':0}
    raw=membership.pack(summary)
    with a.output.open('xb') as f:
        f.write(raw)
    a.output.chmod(0o600)
    print(membership.pack({'status':summary['status'],'safe_sha256':membership.pin(raw),'failure':error}).decode(),end='')


if __name__=='__main__':
    main()
