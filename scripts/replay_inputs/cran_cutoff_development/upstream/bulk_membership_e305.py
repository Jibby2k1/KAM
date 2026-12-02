"""Bounded bulk presence qualification with exact owner-local and fresh direct comparisons."""

from argparse import ArgumentParser
from collections import Counter,defaultdict
import json
from pathlib import Path

import headers_e305 as h
from headers_e305 import digest,pack,require
from xdr_filename_projection_e305 import project
from action_census_e299 import NAME,version_num
import e302_core as direct

HEAD='6f0ea3bfb1a9d8febc3f6ec0451d5f48c6783719cc3e03e13104a4502b7cd574'
E293_ROSTER='1d34b283e61e886ce531948f0204a2b98859ee31d071677522244018a8e57a6a'
E302_ROSTER='6e3659df1ffe773a286e55f2b251ea9fc8c494c095d0b9e03878f62e99f20229'
E302_MEMBERSHIP='b2f47a24e67df6f66747cf8f14bc70cb4a27e06cbfca9380dae2d7dadfd32071'
ROLES=('development','held')
TARGET=32
FRESH=2
TOTAL_CAP=23<<20
EXT='.tar.gz'


def checked(path,identity,limit=1<<20):
    raw=path.read_bytes()
    require(0<len(raw)<=limit and digest(raw)==identity,'source receipt or owner-local roster identity changed')
    return json.loads(raw)


def key(domain,*items):
    return digest(pack([h.STUDY,domain,*items]))


def prior_rosters(a):
    left=checked(a.e293_anchor_roster,E293_ROSTER)
    right=checked(a.e302_anchor_roster,E302_ROSTER)
    old=left['development']+left['held']+[p for f in right['families'].values() for p in f]
    require(len(old)==len({p.casefold() for p in old})==27 and all(NAME.fullmatch(p) for p in old),
            'earlier exclusion universe does not match the frozen registered counts')
    return {x.casefold() for x in old},{family(x) for x in old}


def frozen_control(root):
    direct.checked_directory(root)
    sealed=checked(root/'membership-safe.json',E302_MEMBERSHIP)
    require(sealed['status']=='retained_membership_qualified' and sealed['action_log_body_reads']==sealed['distribution_bytes']==0,
            'previous direct transport qualification changed')
    path=root/'owner-membership-private.json'
    require(not path.is_symlink() and path.stat().st_mode&0o077==0,'direct controls must stay owner-only')
    source=checked(path,sealed['private_membership_sha256'])
    require(len(source['roles']['development'])==len(source['roles']['held'])==4,'wrong prior direct control scope')
    return [row for role in ROLES for row in source['roles'][role]]


def read_heads(path):
    entry=checked(path,HEAD)
    require(entry['status']=='aggregate_header_scope_qualified' and entry['study']==h.STUDY and
            entry['protocol_sha256']==h.PROTOCOL and entry['body_requests']==entry['body_bytes']==0 and
            len(entry['requests'])==4,'two exact official headers for each file required')
    for name,v in entry['pins'].items():
        witnesses=[i for i in entry['requests'] if i['object_role']==name]
        require(len(witnesses)==2 and all(h.qualified(w,name) and w['projection']==v for w in witnesses),
                'metadata headers disagree with frozen arm pin')
    require(set(entry['pins'])==set(h.NAMES) and 2*sum(x['length']+1 for x in entry['pins'].values())<=TOTAL_CAP,
            'combined metadata object sizes outside predeclared bound')
    return entry['pins']


def read_one(row,reply,expected):
    shown=row['projection']
    require(row['status']==200 and row['exact_url'] and shown['etag']==expected['etag'] and
            shown['last_modified']==expected['last_modified'] and shown['encoding']=='identity',
            'GET object identity or transport differs from frozen HEAD')
    length=h.only_header(reply.headers,'Content-Length')
    require(length is None or length==str(expected['length']),'GET advertised body size differs from pin')
    require(shown['type'] is None or shown['type'] in h.MEDIA,'GET media outside inert metadata scope')
    body=bytearray()
    while len(body)<=expected['length']:
        block=reply.read(min(65536,expected['length']+1-len(body)))
        if not block:
            break
        body.extend(block)
    row['body_bytes']=len(body)
    require(len(body)==expected['length'],'GET exact streamed object size differs')
    row['sha256']=digest(body)
    return body


def exact_body(client,role,expected):
    invoke=lambda:client.fetch(role,'GET',lambda row,r:read_one(row,r,expected),
                               fields={'If-Match':expected['etag']})
    one=invoke()
    two=invoke()
    require(one==two and client.rows[-2]['sha256']==client.rows[-1]['sha256'],'independent official body changed')
    return one


def family(name):
    return ''.join(c for c in name.casefold() if 'a'<=c<='z')[:2]


def raw_id(path,expected=None):
    bits=path.split('/')
    leaf=bits[-1]
    if not leaf.endswith(EXT):
        return None
    stem,sep,version=leaf[:-len(EXT)].partition('_')
    if (not sep or not NAME.fullmatch(stem) or version_num(version) is None or
        (expected is not None and expected!=stem) or not (
        len(bits)==1 or expected is not None and len(bits)==2 and bits[0]==stem)):
        return None
    return stem,version


def identities(current_source,archive_source):
    counts=Counter()
    curr=defaultdict(list)
    arch={}
    uncertain_current=set()
    folded_current=defaultdict(set)
    folded_archive=defaultdict(set)
    for path in current_source:
        record=raw_id(path)
        if record is None:
            counts['current_invalid_filename_rows']+=1
            possible=path.rsplit('/',1)[-1].partition('_')[0]
            if possible and NAME.fullmatch(possible):
                uncertain_current.add(possible.casefold())
            continue
        name,version=record
        curr[name].append(version)
        folded_current[name.casefold()].add(name)
    for name,paths in archive_source:
        if not NAME.fullmatch(name):
            counts['archive_bad_group_names']+=1
            continue
        rows=[raw_id(path,name) for path in paths]
        if any(x is None for x in rows):
            counts['archive_incomplete_or_invalid_typed_groups']+=1
            continue
        versions=[value for _,value in rows]
        if len(versions)!=len(set(versions)):
            counts['archive_groups_with_repeated_raw_identity']+=1
            continue
        arch[name]=tuple(sorted(versions))
        folded_archive[name.casefold()].add(name)
    counts['complete_typed_archive_groups']=len(arch)
    counts['active_packages_with_valid_current_row']=len(curr)
    uncertain_current|={folded for folded,owners in folded_current.items() if len(owners)>1}
    uncertain_current|={folded for folded,owners in folded_archive.items() if len(owners)>1}
    return curr,arch,uncertain_current,counts


def shortlist(curr,arch,unclear,old_names,old_families):
    family_banks=defaultdict(list)
    screening=Counter()
    for name,versions in curr.items():
        group=family(name)
        older=arch.get(name,())
        if name.casefold() in old_names or group in old_families:
            screening['excluded_prior_name_or_prefix_family']+=1
        elif len(group)!=2 or name.casefold() in unclear or len(versions)!=1:
            screening['invalid_or_ambiguous_current_identity_or_prefix']+=1
        elif len(older)<2:
            screening['insufficient_complete_archive_roster']+=1
        else:
            combined=sorted({version_num(v) for v in (*older,versions[0])})
            if len(combined)!=len(older)+1:
                screening['raw_duplicate_or_numeric_version_rank_collision']+=1
                continue
            screening['active_archive_structurally_eligible_package']+=1
            family_banks[group].append(name)
    tally={r:0 for r in ROLES}
    selections={r:[] for r in ROLES}
    universe=key('eligible-complete-roster-v1',[(g,sorted(v)) for g,v in sorted(family_banks.items())])
    for group,names in family_banks.items():
        role=ROLES[int(key('window-role-v1',group),16)%2]
        tally[role]+=1
        selected=min(names,key=lambda name:(key('package-representative-v1',group,name),name))
        selections[role].append((group,selected))
    for role,items in selections.items():
        items.sort(key=lambda p:(key('family-roster-order-v1',role,p[0]),p[0]))
        selections[role]=items[:TARGET]
    counts={r:len(pairs) for r,pairs in selections.items()}
    selection=key('complete-retained-roster-final-v1',{r:[(g,p,curr[p][0],arch[p]) for g,p in pairs]
                                                    for r,pairs in selections.items()})
    return selections,{'eligibility_attrition':dict(screening),'eligible_family_groups':tally,
                       'preclock_selected_family_counts':counts,'eligible_identity_universe_sha256':universe,
                       'full_selected_exact_retained_membership_sha256':selection,
                       'selected_archived_raw_version_counts':{r:sum(len(arch[p]) for _,p in v) for r,v in selections.items()},
                       'whole_family_groups_reserved':len(old_families)}


def exact_control(row,curr,arch):
    name=row['name']
    return name in curr and curr[name]==[row['current_raw_version']],(
        name in arch and list(arch[name])==row['retained_archive_raw_versions'])


def old_control_counts(known,curr,arch):
    counts=Counter()
    for row in known:
        now,former=exact_control(row,curr,arch)
        counts['current_matches']+=now
        counts['archive_matches']+=former
        counts['both_match']+=now and former
    return {'cases':len(known),**dict(counts)}


def fresh_controls(selections,curr,arch):
    client=direct.Client()
    result={}
    error=None
    try:
        for role,items in selections.items():
            selected=sorted(items,key=lambda p:(key('fresh-direct-control-v1',role,p[0],p[1]),p[0]))[:FRESH]
            counts=Counter()
            for _,name in selected:
                sample,outcome=direct.get_one(client,name)
                counts[outcome]+=1
                if sample:
                    now,former=exact_control(sample,curr,arch)
                    counts['current_matches']+=now
                    counts['archive_matches']+=former
                    counts['both_match']+=now and former
                    counts['current_dcf_explicit_utc_present']+=sample['current_explicit_dcf_utc'] is not None
            result[role]=dict(counts)
    except direct.Stop:
        error='fresh_direct_official_transport_stop'
    require(client.n<=16 and client.bytes<=4<<20,'fixed direct-source validation budget crossed')
    return {'by_role':result,'requests':client.n,'body_bytes':client.bytes,'transport_stop':error,
            'role_control_target':FRESH}


def main():
    p=ArgumentParser(description=__doc__)
    for k in ('head-receipt','e293-anchor-roster','e302-anchor-roster','e302-direct-validated','output'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    h.scope()
    prior_names,prior_families=prior_rosters(a)
    control=frozen_control(a.e302_direct_validated)
    expect=read_heads(a.head_receipt)
    direct.checked_directory(a.output.parent)
    require(not a.output.exists(),'fresh safe output required')
    client=h.Client(4,20)
    projected={}
    shape={}
    roles=None
    selected=None
    old=None
    fresh=None
    attr=None
    stage='aggregate_wire'
    error=None
    try:
        all_bodies={role:exact_body(client,role,expect[role]) for role in h.NAMES}
        stage='inert_XDR_metadata_projection'
        for role,raw in all_bodies.items():
            projected[role],shape[role]=project(raw,role)
        del all_bodies,raw
        stage='typed_identity_membership'
        now,former,unknown,attr=identities(projected['current'],projected['archive'])
        del projected
        roles,selected=shortlist(now,former,unknown,prior_names,prior_families)
        stage='prior_frozen_direct_cross_route_agreement'
        old=old_control_counts(control,now,former)
        require(old['both_match']==8,'earlier complete direct controls do not agree with both aggregate sources')
        stage='independent_complete_two_role_membership'
        require(all(len(v)==TARGET for v in roles.values()),'complete structurally name-disjoint role floors not met')
        stage='fresh_direct_cross_route_agreement'
        fresh=fresh_controls(roles,now,former)
        require(fresh['transport_stop'] is None and all(fresh['by_role'].get(r,{}).get('both_match')==FRESH for r in ROLES),
                'fresh complete direct controls do not agree with both aggregate sources')
        stage='complete'
    except (ValueError,OSError,OverflowError,TypeError,MemoryError,EOFError) as exc:
        error=type(exc).__name__
    output={'study':h.STUDY,'status':'aggregate_membership_roster_qualified' if error is None else 'aggregate_membership_roster_stop',
            'last_stage':stage,'safe_error_class':error,'protocol_sha256':h.PROTOCOL,'head_receipt_sha256':HEAD,
            'anchor_scope_digests':{'E293':E293_ROSTER,'E302':E302_ROSTER,'E302_direct_validation':E302_MEMBERSHIP},
            'all_bulk_transport_receipts':client.rows,'bulk_body_requests':len(client.rows),
            'bulk_body_bytes':sum(w.get('body_bytes',0) for w in client.rows),'bulk_inert_projection':shape,
            'native_typed_catalog_attributes':attr,'membership_selection_aggregate':selected,
            'earlier_frozen_direct_controls':old,'fresh_direct_validation':fresh,
            'lower_family_floor_each_role':TARGET,'registered_prior_packages_all_reserved':len(prior_names),
            'filesystem_or_mirror_time_used_as_publication':False,'raw_or_identifying_rows_written':0,
            'distribution_bytes':0,'official_publish_action_body_reads':0,'model_runs':0,'cluster_transfers':0,
            'trained_or_held_eval_cases_qualified':0}
    raw=pack(output)
    with a.output.open('xb') as out:
        out.write(raw)
    a.output.chmod(0o600)
    print(pack({'status':output['status'],'last_stage':stage,'safe_sha256':digest(raw)}).decode(),end='')


if __name__=='__main__':
    main()
