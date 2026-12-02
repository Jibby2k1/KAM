"""Create and seal exactly one authorized E197 role from E194 typed source."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from time import monotonic
from zoneinfo import ZoneInfo
import json
import re

from common import HERE, HEX, bucket_for, checked, digest, key, plan, require, write

EASTERN=ZoneInfo('America/New_York')
NATIVE_ROLES={'dev':'development','held':'held'}
SLOTS='ABCD'
STRATA=('current_changed','mature_unchanged')
BASELINES=('earliest','latest','valid_time_only','typed_oracle')
OFFSETS=(-1,60)
EDITION_ROW=((0,0),(0,1),(1,0),(1,1))
FIXED_ADDRESS={'source':'federal-reserve-g17-ip','season':'SA','unit':'2017=100'}
FRONT=('Use the Federal Reserve G.17 tables below. Choose the edition and the exact industrial production index '
       'for the requested series and reference month. Use the most recently published listed edition at or before '
       'the as-of time. All times are Eastern. The index is seasonally adjusted, 2017=100.\n')


def utc(s):
    value=datetime.fromisoformat(s.replace('Z','+00:00'))
    require(value.utcoffset()==timedelta(0),'clock is not an explicit UTC time')
    return value


def stable_rank(domain,*parts):
    return sha256(json.dumps([domain,*parts],separators=(',',':'),ensure_ascii=True).encode()).digest()


def verify_dev_gate(path,pin,cfg):
    require(path is not None and pin and HEX.fullmatch(pin),'held requires an exact positive dev decision')
    d=checked(path,pin)
    g=d['competence']
    scores=g['untouched']
    counts=g['cutoff_blind_baseline_pooled_joint']
    report=d['by_checkpoint'][key(cfg['checkpoints'][0])]['all']
    pooled=report['times']['both']['pooled']
    require(set(d['by_checkpoint'])=={key(cfg['checkpoints'][0])}
            and report['components']==d['rows'] and pooled['n']==2*d['rows']
            and scores=={'complete_joint':report['complete_joint']/d['rows'],
                         **{f'pooled_{k}':pooled[k]/pooled['n'] for k in ('joint','edition','value')}},
            'development decision figures do not reconcile to original count denominators')
    checks={'complete_joint':scores['complete_joint']>=cfg['gate']['min_complete_joint'],
            'pooled_joint':scores['pooled_joint']>=cfg['gate']['min_pooled_joint'],
            'pooled_edition':scores['pooled_edition']>=cfg['gate']['min_pooled_edition'],
            'pooled_value':scores['pooled_value']>=cfg['gate']['min_pooled_value'],
            'above_all_cutoff_blind':all(scores['pooled_joint']>p for p in counts.values())}
    require(d['study']==cfg['study'] and d['role']=='dev' and d['rows']==cfg['source_roles']['dev']
            and d['score_complete'] and d['aggregate_only'] and HEX.fullmatch(d['score_seal_sha256'])
            and d['plan_sha256']==digest(HERE/'plan.json') and d['protocol_sha256']==digest(HERE/'PROTOCOL.md')
            and d['source_corpus_commitment_sha256']==cfg['source_corpus_commitment_sha256']
            and set(counts)==set(BASELINES)-{'typed_oracle'} and all(p==.5 for p in counts.values())
            and g['checks']==checks and all(checks.values()) and g['passed'] is True,
            'held competence gate did not verify')
    return d


def read_stream(path,entry,n):
    raw=path.read_bytes()
    require(sha256(raw).hexdigest()==entry['sha256'] and entry['rows']==n,
            'an authorized typed stream does not match the frozen commitment')
    records=[json.loads(line) for line in raw.splitlines()]
    by_id={r['record_id']:r for r in records}
    require(len(records)==len(by_id)==n,'typed stream has missing or duplicate records')
    return by_id


def get_source(root,role,cfg):
    commit=checked(root/'source-commitment.json',cfg['source_corpus_commitment_sha256'])
    require(commit['prequalified_source_aggregate_sha256']==cfg['source_qualification_sha256']
            and commit['prequalified_source_intake_sha256']==cfg['source_intake_sha256']
            and commit['sources_verified_with_both_native_readers'] and commit['model_scores_read_or_generated']==0,
            'upstream corpus provenance differs')
    catalog=checked(root/'publisher-catalog.json',commit['publisher_catalog_sha256'])
    require(catalog['timezone']==EASTERN.key and len(catalog['editions'])==8,
            'publisher clock catalog changed')
    metadata=catalog['editions']
    role_key=NATIVE_ROLES[role]
    files=[f'{role_key}-candidate-{s}.jsonl' for s in ('reader','oracle')]
    n=cfg['source_roles'][role]
    rows,gold=(read_stream(root/f,commit['source_files'][f],n) for f in files)
    require(set(rows)==set(gold),'typed role join is incomplete')
    return rows,gold,metadata


def conditions(row,gold,catalog):
    addr=row['address']
    series=addr['series']
    require({k:addr[k] for k in FIXED_ADDRESS}==FIXED_ADDRESS
            and not any(c in series for c in '|\n\r\t') and 1<=len(series)<=48
            and re.fullmatch(r'\d{4}-\d{2}',addr['reference']),
            'unregistered series syntax, unit or reference')
    require(re.fullmatch(r'\d{3}',gold['industry_parent']) and gold['registered_source_class'] in STRATA,
            'unregistered source stratum or parent')
    records=row['observations']
    require(len(records)==2,'the compact display requires exactly two captures')
    a,b=records
    eds=tuple(c['source_edition'] for c in records)
    releases=[utc(c['release_utc']) for c in records]
    require(eds[0]!=eds[1] and releases[0]<releases[1],'source edition chronology differs')
    for obs,stamp in zip(records,releases,strict=True):
        require(re.fullmatch(r'[+-]?\d+\.\d{4}',obs['value']),'typed numeric lexeme changed')
        meta=catalog[obs['source_edition']]
        local=stamp.astimezone(EASTERN)
        require(meta['publisher_local_date']==local.date().isoformat()
                and meta['publisher_local_clock']=='09:15'
                and meta['publisher_local_clock_label']=='09:15 Eastern'
                and local.strftime('%H:%M:%S')=='09:15:00'
                and utc(meta['publisher_release_utc'])==stamp
                and HEX.fullmatch(meta['body_sha256']),
                'authentic publisher date or clock differs')
    cutoffs={c['seconds_after_second_issue']:c for c in gold['query_cutoffs']}
    require(set(cutoffs)=={-1,0,60} and len(gold['query_cutoffs'])==3,
            'independently certified cutoff times are incomplete')
    winners={}
    for offset,c in cutoffs.items():
        at=utc(c['as_of_utc'])
        eligible=[j for j,stamp in enumerate(releases) if stamp<=at]
        require(eligible and at==releases[1]+timedelta(seconds=offset),'wrong declared issue offset')
        j=max(eligible,key=releases.__getitem__)
        require(c['expected_source_edition']==eds[j] and c['expected_value']==records[j]['value'],
                'independent E194 typed oracle differs on edition or exact numeric lexeme')
        winners[offset]=2*j
    values={Decimal(c['value']) for c in records}
    require((len(values)==2)==(gold['registered_source_class']=='current_changed'),
            'typed classification disagrees with reserved source stratum')
    return eds, values, cutoffs, winners


def matching(ids,edges,domain):
    by_donor={}
    order=sorted(ids,key=lambda i:stable_rank(domain,'target',i))

    def augment(i,seen):
        for j in sorted(edges[i],key=lambda j:stable_rank(domain,'edge',i,j)):
            if j in seen:
                continue
            seen.add(j)
            if j not in by_donor or augment(by_donor[j],seen):
                by_donor[j]=i
                return True
        return False

    for i in order:
        require(augment(i,set()),'no preregistered distinct-parent exact-value distractor matching')
    assigned={i:j for j,i in by_donor.items()}
    require(set(assigned)==set(assigned.values())==set(ids),'distractor matching is not a derangement')
    return assigned


def prepare_groups(rows,gold,catalog,cfg):
    geo={i:conditions(r,gold[i],catalog) for i,r in rows.items()}
    groups=defaultdict(list)
    for i,r in rows.items():
        addr=r['address']
        group=(geo[i][0],addr['reference'],gold[i]['registered_source_class'])
        groups[group].append(i)
    require(len(groups)==6 and set(map(len,groups.values()))=={16},'source group size differs')
    require(Counter(gold[i]['registered_source_class'] for i in rows)=={stratum:48 for stratum in STRATA},
            'source stratum counts differ')
    for stratum in STRATA:
        require(len({r['address']['series'] for i,r in rows.items()
                     if gold[i]['registered_source_class']==stratum})==16,'distinct source series count differs')
    require(len({(r['address']['series'],r['address']['reference']) for r in rows.values()})==len(rows),
            'source address repeated')
    domains=cfg['source_matching_domains']
    design={}
    edges_n=[]
    for ids in groups.values():
        edges={i:[j for j in ids if gold[i]['industry_parent']!=gold[j]['industry_parent']
                  and geo[i][1].isdisjoint(geo[j][1])] for i in ids}
        edges_n.extend(map(len,edges.values()))
        assigned=matching(ids,edges,domains['edge'])
        for rank,i in enumerate(sorted(ids,key=lambda i:stable_rank(domains['group'],i))):
            j=assigned[i]
            require(j in edges[i] and rows[i]['address']['series']!=rows[j]['address']['series'],
                    'wrong authentic distractor')
            design[i]=(j,rank%4,rank//4%2,rank//8%2)
    require(set(design)==set(rows),'incomplete layout or denominator')
    return geo,design,{'groups':len(groups),'complete_distractor_matching':True,
                       'eligible_distractors_min':min(edges_n),'eligible_distractors_max':max(edges_n),
                       'typed_oracle_source_value_crosschecks':3*len(rows),
                       'all_layout_factors_orthogonally_balanced':True}


def render(target,distractor,catalog,geo,rotation,release_flip,row_flip):
    eds,_,cutoffs,winners=geo
    edition_order=(1,0) if release_flip else (0,1)
    row_order=(distractor,target) if row_flip else (target,distractor)
    dates=[catalog[e]['publisher_local_date'] for e in eds]
    table=[]
    rows=(target,distractor)
    ref=target['address']['reference']
    for j in edition_order:
        table.append(f'Edition dated {dates[j]}, published {catalog[eds[j]]["publisher_local_clock_label"]}')
        table.append('Series | Reference month | Index level')
        for row in row_order:
            table.append(f'{row["address"]["series"]} | {ref} | {row["observations"][j]["value"]}')
    block=FRONT+'\n'.join(table)
    cell_values=[rows[r]['observations'][e]['value'] for e,r in EDITION_ROW]
    candidates=[f'{dates[e]} | {cell_values[k]}' for k,(e,_) in enumerate(EDITION_ROW)]
    require(len(set(candidates))==4,'authentic answer strings collided')
    order=list(range(4))[rotation:]+list(range(4))[:rotation]
    orders=[order,list(reversed(order))]
    presentations=[]
    by_cutoff=[]
    for q,offset in enumerate(OFFSETS):
        timestamp=utc(cutoffs[offset]['as_of_utc']).astimezone(EASTERN)
        stem=(f'{block}\nRequested series: {target["address"]["series"]}; reference month: {ref}.'
              f'\nAs of {timestamp:%Y-%m-%d %H:%M:%S} Eastern, what edition date and exact level apply?\nChoices:\n')
        for mirror,perm in enumerate(orders):
            choices='\n'.join(f'{slot}. {candidates[cell]}' for slot,cell in zip(SLOTS,perm,strict=True))
            presentations.append((q,mirror,stem+choices+'\nReply with A, B, C, or D.\nAnswer:'))
        by_cutoff.append({'truth':winners[offset],'slot_to_cell':orders,
                          'baselines':{'earliest':0,'latest':2,'valid_time_only':2*edition_order[0],
                                       'typed_oracle':winners[offset]}})
    value_ranks={}
    groups=[]
    for v in map(Decimal,cell_values):
        groups.append(value_ranks.setdefault(v,len(value_ranks)))
    return presentations,by_cutoff,groups


def role_predictions(tok,cfg):
    labels=[tok.encode(x,add_special_tokens=False).ids for x in cfg['label_token_tail']]
    require(all(len(row)==1 for row in labels) and len({x[0] for x in labels})==len(SLOTS),
            'registered A–D completions are not distinct single tokens')
    return [x[0] for x in labels]


def tokenize(tok,text,labels,cfg):
    ids=tok.encode(text,add_special_tokens=False).ids
    require(all(tok.encode(text+tail,add_special_tokens=False).ids==ids+[lab]
                for tail,lab in zip(cfg['label_token_tail'],labels,strict=True)),
            'full-prefix token IDs change when a choice completion is appended')
    return ids


def open_tokenizer(path,cfg):
    from importlib.metadata import version
    from tokenizers import Tokenizer
    require(version('tokenizers')==cfg['runtime']['tokenizers']
            and digest(path)==cfg['stack_tokenizer_file_pins']['tokenizer.json'],'registered tokenizer changed')
    return Tokenizer.from_file(str(path))


def prepare(args):
    cfg=plan()
    if args.role=='held':
        verify_dev_gate(args.dev_decision,args.dev_sha,cfg)
    else:
        require(args.dev_decision is None and args.dev_sha is None,'dev accepts no held release decision')
    start=monotonic()
    tok=open_tokenizer(args.tokenizer,cfg)
    labels=role_predictions(tok,cfg)
    rows,gold,catalog=get_source(args.source_root,args.role,cfg)
    geo,design,checks=prepare_groups(rows,gold,catalog,cfg)
    wire=[]; scored=[]; bins=Counter(); tokenize_s=0.
    for i,rid in enumerate(sorted(rows,key=lambda i:stable_rank(cfg['source_matching_domains']['order'],i))):
        donor,rotation,release_flip,row_flip=design[rid]
        views,cutoffs,groups=render(rows[rid],rows[donor],catalog,geo[rid],rotation,release_flip,row_flip)
        for q,view,text in views:
            t=monotonic()
            ids=tokenize(tok,text,labels,cfg)
            tokenize_s+=monotonic()-t
            bins[str(bucket_for(len(ids),cfg))]+=1
            wire.append({'id':i,'cutoff':q,'mirror':view,'context':ids})
        scored.append({'id':i,'stratum':gold[rid]['registered_source_class'],'parent':gold[rid]['industry_parent'],
                       'value_groups':groups,'cutoffs':cutoffs})
    args.output.mkdir(mode=0o700)
    for sub in ('reader-private','scorer-private'):
        (args.output/sub).mkdir(mode=0o700)
    identity={'study':cfg['study'],'role':args.role}
    w=write(args.output/'reader-private'/'wire.json',{**identity,'label_ids':labels,'rows':wire},sync=True)
    g=write(args.output/'scorer-private'/'labels.json',{**identity,'rows':scored},sync=True)
    receipt={**identity,'rows':len(rows),'presentations':len(wire),'label_ids':labels,'width_buckets':dict(bins),
             'plan_sha256':digest(HERE/'plan.json'),'protocol_sha256':digest(HERE/'PROTOCOL.md'),
             'source_corpus_commitment_sha256':cfg['source_corpus_commitment_sha256'],
             'wire_sha256':w,'scorer_sha256':g,'input_qualification':checks,
             'only_authorized_role_parsed_or_digested':True,'scorer_wire_separate':True,
             'dev_decision_sha256':args.dev_sha}
    pin=write(args.output/'source-receipt.json',receipt,sync=True)
    write(args.output/'staging-performance.json',{**identity,'source_receipt_sha256':pin,
          'role_preparation_seconds':monotonic()-start,'tokenization_seconds':tokenize_s},sync=True)
    print('E197 source input receipt',args.role,len(rows),pin)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--role',required=True,choices=('dev','held'))
    for name in ('tokenizer','output','source-root'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--dev-decision',type=Path)
    parser.add_argument('--dev-sha')
    prepare(parser.parse_args())
