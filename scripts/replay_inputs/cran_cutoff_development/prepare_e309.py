"""Authenticate retained CRAN sources and split development-only reader/scorer roles."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from datetime import timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import run_e307 as prior
from run_e307 import BODY,clocks,headers,roster
from action_census_e299 import clock,version_num
from acquire_e299 import Stop as ActionStop,capture,read_expect
from xdr_e299 import Reader,Unsupported,inflate

STUDY='kam-e309-cran-standard-development-rank-v1'
DRAFT='3fea419b56511e8a4ff3cb09673b4400edba0c58a9eb4b1cc02d36ae79ec95fe'
SCOPE='fa4e8cc3521e44fa0ede99d44d2cf0620a97ebe6f4b0f32c497c107e3809c983'
E307='6986013f68ec7233d188260f8cb2a5b836600d358d3505fe71a56637c64d6896'
CLASSES=('changed','stable_with_positively_later_higher_version')
N=258
CASES=21
QUERIES=42
DISCRIMINATOR='retained-source-row-v1'
CUTS=clocks.ROLE_WINDOWS['development']
HERE=Path(__file__).resolve().parent
pack=headers.pack
digest=headers.digest
need=headers.require


def pins():
    need(digest((HERE/'DRAFT_PROTOCOL_E309.md').read_bytes())==DRAFT and
         digest((HERE/'EXECUTION_SCOPE_E309.md').read_bytes())==SCOPE,'registered E309 scope changed')


def key(domain,*cells):
    return digest(pack([STUDY,domain,*cells]))


def private(path):
    need(not path.is_symlink() and path.stat().st_mode&0o077==0,'owner-local document required')


def save(path,obj):
    raw=pack(obj)
    with path.open('xb') as f:
        f.write(raw)
    path.chmod(0o600)
    return digest(raw)


def read(path,sha,cap=2<<20):
    private(path)
    raw=path.read_bytes()
    need(0<len(raw)<=cap and digest(raw)==sha,'path does not match frozen E309 owner-local bytes')
    return json.loads(raw)


def event_projection(raw,membership,old):
    expanded,codec=inflate(raw)
    reader=Reader(expanded)
    shape=reader.layout()
    need(shape.kind==old['serialized_r_table_kind'] and shape.count==old['rows'] and codec==old['compression'] and
         'User' in shape.names,'pinned inert source schema changed')
    fields=('Package','Action','Version','Date','Time')
    strides={name:shape.starts[shape.names.index(name)] for name in fields}
    exact={row['name']:set(row['retained_archive_raw_versions'])|{row['current_raw_version']}
           for row in membership}

    def next_value(field,interpret):
        reader.at=strides[field]
        out=reader.string(interpret)
        strides[field]=reader.at
        return out

    clocks_by_package=defaultdict(lambda:defaultdict(set))
    lexical=Counter()
    for _ in range(shape.count):
        package=next_value('Package',True)
        accessible=package in exact
        action=next_value('Action',accessible)
        publish=accessible and action=='publish'
        version=next_value('Version',publish)
        bound=publish and version in exact[package]
        day=next_value('Date',bound)
        at=next_value('Time',bound)
        if bound:
            clocks_by_package[package][version].add(clock(day,at))
            lexical['development_exact_retained_publish_rows']+=1
        elif publish:
            lexical['development_publish_outside_retained_raw_keys']+=1
        elif not accessible:
            lexical['unreleased_package_nonaddress_payloads_skipped']+=1
    need(set(clocks_by_package)==set(exact) and all(versions==clocks_by_package[pkg].keys()
                                                    for pkg,versions in exact.items()) and
         all(None not in cell and len(cell)==1 for record in clocks_by_package.values() for cell in record.values()) and
         lexical['development_exact_retained_publish_rows']==N,
         'development complete-clock bank does not reproduce exact certified E307 source')
    return clocks_by_package,dict(lexical)


def make_roles(membership,stamps):
    records=[]
    queries=[]
    hidden=[]
    counts=Counter()
    for m in membership:
        name=m['name']
        raw_versions=(*m['retained_archive_raw_versions'],m['current_raw_version'])
        observed=stamps[name]
        numeric=sorted((version_num(raw),raw) for raw in raw_versions)
        verified={k:next(iter(v)) for k,v in observed.items()}
        need(len(verified)==len(raw_versions)==len({n for n,_ in numeric}),'wrong exact or numeric development identity')
        row_ids={}
        for raw,stamp in verified.items():
            token=key(DISCRIMINATOR,name,raw)
            row_ids[raw]=token
            need(stamp.status=='civil_no_offset' and stamp.precision=='second_or_finer' and
                 stamp.upper-stamp.lower==timedelta(hours=26),'registered second-resolved civil projection changed')
            records.append({'row_id':token,'package':name,'version':raw,
                            'lower':stamp.lower.isoformat(),'upper':stamp.upper.isoformat()})
        kind,_=clocks.qualify_case(m,observed,CUTS)
        if kind not in CLASSES:
            continue
        counts[kind]+=1
        c=key('paired-family',name)
        for endpoint,cut in enumerate(CUTS):
            ans=clocks.answer(numeric,verified,cut)
            need(ans is not None,'certified development cutoff has no inherited exact numeric result')
            stable_order=key('independent-endpoint-order',c,endpoint)
            queries.append({'query_id':stable_order,'case_id':c,'package':name,'cutoff':cut.isoformat(),'endpoint':endpoint})
            stronger=sorted(row_ids[k] for n,k in numeric if n>version_num(ans))
            later=sum(verified[k].lower>cut for n,k in numeric if n>version_num(ans))
            hidden.append({'query_id':stable_order,'case_id':c,'class':kind,'expected_version':ans,
                           'expected_row_id':row_ids[ans],'required_higher_row_ids':stronger,
                           'has_later_higher_hard_negative':later>0,'current_version':m['current_raw_version']})
    records.sort(key=lambda row:(key('published-row-hash',row['row_id']),row['row_id']))
    queries.sort(key=lambda query:query['query_id'])
    hidden.sort(key=lambda answer:answer['query_id'])
    return records,queries,hidden,dict(counts)


def main():
    p=ArgumentParser(description=__doc__)
    for k in ('bulk-head-receipt','bulk-receipt','e293-anchor-roster','e302-anchor-roster','action-head-receipt',
              'action-receipt','e307-safe','output'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    pins()
    need(not a.output.exists(),'fresh reader/scorer roles required')
    private(a.output.parent)
    old=roster.checked(a.e307_safe,E307)
    existing=roster.checked(a.action_receipt,prior.E299)
    bulk_wire=headers.Client(4,20)
    action_wire=[]
    err=None
    try:
        roster_data,admitted=prior.committed_roster(a,bulk_wire)
        release=roster_data.pop('development')
        del roster_data
        need(len(release)==32 and admitted['preclock_selected_family_counts']=={'development':32,'held':32} and
             old['exact_preclock_membership_commitment_sha256']==prior.E305_SELECTED and
             existing['status']=='official_action_source_census_complete','frozen original native source roles differ')
        raw=capture(read_expect(a.action_head_receipt),action_wire)
        need(len(action_wire)==2 and all(x['sha256']==BODY for x in action_wire),'different source publication action bytes')
        obs,census=event_projection(raw,release,existing['native_projection'])
        del raw
        need(clocks.grade({'development':release},obs)['development']==old['family_role_results']['development'],
             'registered development qualification or time cohort changed')
        bank,queries,truth,counts=make_roles(release,obs)
        need(len(bank)==N and len(queries)==len(truth)==QUERIES and len({q['case_id'] for q in queries})==CASES and
             counts==dict(zip(CLASSES,(12,9),strict=True)), 'registered reader and scorer denominators changed')
    except (ActionStop,Unsupported,ValueError,OSError,MemoryError,OverflowError,EOFError) as exc:
        err=type(exc).__name__
    if err:
        info={'study':STUDY,'status':'development_source_stop','failure_class':err,
              'bulk_receipts':bulk_wire.rows,'action_receipts':action_wire,
              'held_event_payloads_or_labels_decoded':0,'native_objects_persisted':0}
        print(pack({'status':info['status'],'receipt_sha256':save(a.output.parent/'native-source-stop-safe.json',info)}).decode(),end='')
        return
    with TemporaryDirectory(dir=a.output.parent,prefix='.e309-roles-') as temporary:
        staging=Path(temporary)/'roles'
        staging.mkdir(mode=0o700)
        for role in ('reader','scorer'):
            (staging/role).mkdir(mode=0o700)
        body=save(staging/'reader'/'roles.json',{'study':STUDY,'role':'development','bank':bank,'queries':queries})
        labels=save(staging/'scorer'/'truth.json',{'study':STUDY,'role':'development','labels':truth})
        safe={'study':STUDY,'status':'development_native_roles_sealed','draft_sha256':DRAFT,'approval_scope_sha256':SCOPE,
              'source_E307_sha256':E307,'roster_sha256':prior.E305_SELECTED,'reader_sha256':body,'scorer_sha256':labels,
              'role':'development','bank_native_rows':N,'paired_cases':CASES,'endpoint_questions':QUERIES,
              'opaque_truth_class_counts':counts,'development_address_projection_census':census,
              'bulk_receipts':bulk_wire.rows,'action_receipts':action_wire,
              'held_event_payloads_or_labels_decoded':0,'native_download_objects_persisted':0,'cluster_transfers':0,'model_runs':0}
        receipt=save(staging/'source-safe.json',safe)
        need(not a.output.exists(),'fresh owner scope no longer available')
        staging.rename(a.output)
    print(pack({'status':safe['status'],'source_sha256':receipt}).decode(),end='')


if __name__=='__main__':
    main()
