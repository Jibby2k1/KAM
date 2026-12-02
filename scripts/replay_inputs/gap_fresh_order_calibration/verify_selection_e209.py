"""Independent selected-cohort, label-neutral order, and role custody verifier."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from html import unescape
from pathlib import Path
from unicodedata import normalize
from urllib.parse import unquote, parse_qs, urlsplit
import csv
import json
import stat

HERE=Path(__file__).resolve().parent


def check(flag,msg):
    if not flag:
        raise ValueError(msg)


def read(p,expected=None):
    b=p.read_bytes()
    check(expected is None or sha256(b).hexdigest()==expected,'artifact checksum differs')
    return json.loads(b)


def canonical(name):
    return ' '.join(normalize('NFKC',unescape(name).replace('_',' ')).casefold().split())


def snippet_key(s):
    return ' '.join(normalize('NFKC',s).casefold().split())


def page(url):
    data=urlsplit(url)
    if data.path=='/w/index.php':
        n,=parse_qs(data.query)['title']
    else:
        check(data.path.startswith('/wiki/'),'unexpected route in selected role')
        n=unquote(data.path.removeprefix('/wiki/'),errors='strict')
    return canonical(n)


def digest_payload(domain,uid):
    canonical_json=json.dumps([domain,uid],sort_keys=True,separators=(',',':'),ensure_ascii=False)+'\n'
    return sha256(canonical_json.encode()).digest()


def verify(a):
    plan=read(HERE/'SOURCE_LOCK_E209.json')
    receipt=read(a.source/'qualification.json',a.source_sha)
    commit=read(a.inventory/'inventory-receipt.json',receipt['historical_inventory_receipt_sha256'])
    history=read(a.inventory/'inventory.private.json',commit['private_inventory_sha256'])
    reserves=set().union(*(set(l) for l in history['titles_by_catalogue'].values()))
    historical=history['historical_author_ids']
    old_keys={r['folded_snippet'] for r in historical.values()}
    check(receipt['status']=='qualified' and not receipt['author_development_opened']
          and set(receipt['private_commitments'])=={'calibration','held'}
          and len(reserves)==commit['normalized_union_titles'] and len(historical)==480,
          'source or historical inventory scope differs')
    titles=set()
    snippets=set()
    submitted_ids=set()
    all_author_roles={}
    counts={}
    for role in ('calibration','held'):
        root=a.source/role
        c=receipt['private_commitments'][role]
        bpath=root/'reader-private'/'source.json'
        gpath=root/'scorer-private'/'labels.json'
        check(stat.S_IMODE(bpath.stat().st_mode)==stat.S_IMODE(gpath.stat().st_mode)==0o600
              and all(stat.S_IMODE(root.joinpath(side).stat().st_mode)==0o700 for side in ('reader-private','scorer-private')),
              'qualified source streams are not owner-only')
        blind=read(bpath,c['blind_source_sha256'])
        labels=read(gpath,c['gold_attribution_sha256'])
        exp=96 if role=='calibration' else 384
        check(blind['role']==labels['role']==role and blind['rows']==labels['rows']==exp
              and len(blind['records'])==len(labels['records'])==exp,'separate role denominator differs')
        archive=a.cache_root/plan['e188_dir']/'author-source-private'/plan['archive_roles'][role]['file']
        with archive.open(encoding='utf-8',newline='') as f:
            native={r['ID']:r for r in csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE)}
        all_author_roles[role]=native
        ids=[r['author_id'] for r in labels['records']]
        domain=plan['frozen_domains']['one_pass_order']
        scores=sorted((digest_payload(domain,uid),uid) for uid in ids)
        first={uid for _,uid in scores[:exp//2]}
        assignment=Counter()
        balance=Counter()
        spans=0
        for b,g in zip(blind['records'],labels['records'],strict=True):
            r=native[g['author_id']]
            v='forward' if g['author_id'] in first else 'mirror'
            positive=[s for s in ('A','B') if r[s+'-coref'].upper()=='TRUE']
            t=page(r['URL'])
            sample=snippet_key(r['Text'])
            pron=r['Pronoun'].casefold()
            p='masculine' if pron in ('he','him','his') else 'feminine' if pron in ('she','her','hers') else None
            check(set(b)=={'id','snippet','spans','fixed_one_pass_order'} and b['id']==g['id']
                  and g['source_url']==r['URL'] and t==g['normalized_title'] and r['Text']==b['snippet']
                  and p and p==g['pronoun_stratum'] and positive==[g['answer']] and b['fixed_one_pass_order']==v,
                  'independent exact selected source or label-neutral orientation differs')
            check(g['author_id'] not in historical and g['author_id'] not in submitted_ids
                  and t not in reserves|titles and sample not in old_keys|snippets,'selected historical clash or cross-role duplicate')
            check(not any(x in r['Text'] for x in ('[[',']]','<<','>>')),'selected exact passage collides with pinned E191 markers')
            for field in ('Pronoun','A','B'):
                x,y=b['spans'][field]['char']
                key=r[field]
                check(x==int(r[field+'-offset']) and y-x==len(key) and key==r['Text'][x:y]
                      and not any(c in key for c in '\r\n\t'),'selected marked span cannot round-trip exactly')
                spans+=1
            assignment[v]+=1
            balance[p,g['answer'],v]+=1
            titles.add(t)
            snippets.add(sample)
            submitted_ids.add(g['author_id'])
        reported=receipt['source_role_counts'][role]
        check(dict(assignment)==reported['fixed_assignment_count']=={'forward':exp//2,'mirror':exp//2}
              and all({v:balance[p,y,v] for v in ('forward','mirror')}==reported['fixed_assignment_counts_by_stratum'][f'{p}|{y}']
                      and balance[p,y,'forward']+balance[p,y,'mirror']==exp//4
                      for p in ('feminine','masculine') for y in ('A','B')),'exact balancing or chance strata reporting differs')
        counts[role]={'rows':exp,'offsets_verified':spans,'seed_neutral_global_assignment_exact':True}
    check(len(titles)==len(snippets)==len(submitted_ids)==480,'pooled fresh exact-role uniqueness differs')
    record={'study':receipt['study'],'source_receipt_sha256':a.source_sha,
            'role_counts':counts,'exact_selected_overlap_with_reserved_titles_or_e191':0,
            'both_cached_author_split_names_only':True,'protected_stream_modes_verified':True,
            'original_annotated_span_and_title_verified':True,
            'selected_e191_marker_surface_compatible':True,'model_tokens_or_prompts_generated':False,
            'author_development_opened':False}
    raw=(json.dumps(record,sort_keys=True,separators=(',',':'))+'\n').encode()
    with a.output.open('xb') as handle:
        handle.write(raw)
    print('E209 independent selected-source readback',sha256(raw).hexdigest())


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for name in ('source','inventory','cache-root','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--source-sha',required=True)
    verify(p.parse_args())
