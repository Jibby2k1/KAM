"""Offline E209 historical inventory and independent publisher split qualification."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha1, sha256
from html import unescape
import io
import json
from pathlib import Path
import re
import sys
from unicodedata import normalize
from urllib.parse import parse_qs, unquote, urlsplit

HERE=Path(__file__).resolve().parent
NATIVE_HEADER=('ID','Text','Pronoun','Pronoun-offset','A','A-offset','A-coref','B','B-offset','B-coref','URL')
ROLES=('calibration','held')
GROUPS=('masculine','feminine')
STRATA=tuple((g,a) for g in GROUPS for a in ('A','B'))
PRONOUN={**dict.fromkeys(('he','him','his'),'masculine'),**dict.fromkeys(('she','her','hers'),'feminine')}
NAMESPACE=set('wiki|special|file|category|help|talk|user|user talk|template|portal|module|mediawiki|draft|wikipedia|book|timedtext'.split('|'))


def need(ok,message):
    if not ok:
        raise ValueError(message)


def payload(obj):
    return (json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def checked(path,digest):
    raw=path.read_bytes()
    need(sha256(raw).hexdigest()==digest,'expected exact committed bytes')
    return raw


def store(path,obj):
    raw=payload(obj)
    with path.open('xb') as f:
        f.write(raw)
        f.flush()
        from os import fsync
        fsync(f.fileno())
    return sha256(raw).hexdigest()


def fold(text):
    return ' '.join(normalize('NFKC',text).casefold().split())


def title_key(title):
    if not isinstance(title,str) or any(ord(c)<32 for c in title):
        return None
    key=fold(unescape(title).replace('_',' '))
    return key if key and (':' not in key or key.partition(':')[0] not in NAMESPACE) else None


def article_title(url):
    try:
        field=urlsplit(url)
        if field.scheme not in ('http','https') or field.netloc not in ('en.wikipedia.org','en.m.wikipedia.org'):
            return None
        if field.path.startswith('/wiki/'):
            raw=field.path[6:]
            if re.search(r'%(?![a-fA-F0-9]{2})',raw):
                return None
            title=unquote(raw,encoding='utf-8',errors='strict')
        elif field.path=='/w/index.php':
            raw=parse_qs(field.query,encoding='utf-8',errors='strict').get('title',[])
            if len(raw)!=1:
                return None
            title=raw[0]
        else:
            return None
        return title_key(title)
    except (UnicodeError,ValueError):
        return None


def rank(domain,*parts):
    return sha256(payload([domain,*parts])).hexdigest()


def project(data,parser):
    if parser=='case-preserving-vectors':
        need(isinstance(data,dict) and len(data)==28977,'restored historical cardinality differs')
        return [title_key(title) for variants in data.values() for title in variants]
    if parser=='tabfact-page-url':
        need(isinstance(data,dict) and len(data)==15807,'author TabFact cardinality differs')
        return [article_title(item[1]) for item in data.values()]
    if parser=='author-train-title':
        need(isinstance(data,list) and len(data)==3053,'official DocRED train cardinality differs')
        return [title_key(row['title']) for row in data]
    if parser=='official-author-source-title-projection':
        return [title_key(row['archive_title']) for row in data['candidate_rows']]
    if parser=='official-category-main-title':
        return [title_key(row['title']) for row in data['query']['categorymembers'] if row['ns']==0]
    if parser=='official-main-title-buckets':
        need(isinstance(data,dict) and len(data)==12,'indexed main namespace cohort mismatch')
        return [title_key(title) for sub in data.values() for title in sub]
    if parser=='sitelinks-enwiki-title':
        return [title_key(row['sitelinks']['enwiki']['title']) for row in data['entities'].values()
                if 'enwiki' in row.get('sitelinks',{})]
    raise ValueError('unregistered reservation parser')


def frozen():
    lock=json.loads((HERE/'SOURCE_LOCK_E209.json').read_bytes())
    need(lock['source_body_cap_bytes']==1320978==sum(role['bytes'] for role in lock['archive_roles'].values())
         and lock['network_body_byte_cap']==0 and lock['author_development_access_permitted'] is False
         and tuple((lock['archive_roles'][r]['file'],lock['archive_roles'][r]['target_per_stratum']) for r in ROLES)
           ==(('gap-validation.tsv',24),('gap-test.tsv',96)), 'fixed authorized files or role counts differ')
    basis={'source_protocol_sha256':checksum(HERE/'SOURCE_PROTOCOL_E209.md'),
           'analysis_proposal_sha256':checksum(HERE/'ANALYSIS_PROPOSAL_E209.md'),
           'source_code_sha256':checksum(HERE/'source_e209.py'),
           'source_design_sha256':checksum(HERE/'SOURCE_LOCK_E209.json')}
    return lock,basis


def original_roles(base,lock):
    e188=base/lock['e188_dir']
    receipts={}
    for name,pin in lock['e188_artifact_sha256'].items():
        raw=checked(e188/name,pin)
        if name.endswith('.json'):
            receipts[name]=json.loads(raw)
    source=receipts['receipts/source-qualification.json']
    blind=receipts['blinded-private/source-map.json']
    grader=receipts['scorer-private/source-labels.json']
    need(source['blinded_source_map_sha256']==lock['e188_artifact_sha256']['blinded-private/source-map.json']
        and source['scorer_seal_sha256']==lock['e188_artifact_sha256']['scorer-private/source-labels.json'],
        'inherited E191 source map and protected roster commitment differ')
    ids={};titles=set();snippets=set()
    for phase,n in lock['original_e191_roster_expected'].items():
        need(len(blind[phase])==len(grader[phase])==n,'historical exact role denominator differs')
        for r,t in zip(blind[phase],grader[phase],strict=True):
            title=article_title(t['source_url'])
            snippet=fold(r['snippet'])
            need(r['id']==t['id'] and t['author_id'] not in ids and title and title==t['normalized_title']
                 and snippet and snippet not in snippets and title not in titles and t['answer'] in ('A','B'),
                 'historical private scorer ID, snippet or title is inconsistent')
            ids[t['author_id']]={'title':title,'folded_snippet':snippet,'old_role':phase, 'source_url':t['source_url']}
            titles.add(title)
            snippets.add(snippet)
    return receipts,ids,titles,snippets


def inventory(base,out):
    lock,basis=frozen()
    source,prior,old_titles,old_snippets=original_roles(base,lock)
    known={}
    summary={}
    for tag,part in lock['historical_reserve_inputs'].items():
        raw=checked(base/part['path'],part['sha256'])
        need(len(raw)==part['bytes'],'historical exact byte volume differs')
        values=project(json.loads(raw),part['parser'])
        temp={x for x in values if x}
        if tag in ('tabfact_published_table_pages','restored_wikipedia_reservations'):
            need(None not in values and temp,'historical mandatory reservation title invalid')
        need(temp,'empty historical title projection')
        known[tag]=sorted(temp)
        summary[tag]={'title_occurrences_projected':len(values),'normalized_titles':len(temp),
                      'unusable_title_occurrences':sum(x is None for x in values),'input_sha256':part['sha256']}
    known['e191_all_prior_scored_roles']=sorted(old_titles)
    explicit={'titles_by_catalogue':known,'historical_author_ids':prior}
    out.mkdir(mode=0o700)
    corpus=store(out/'inventory.private.json',explicit)
    count=store(out/'inventory-receipt.json',{'study':lock['study'],'pre_author_archive_access_basis':basis,
           'historical_catalogs':summary,'exact_E191_historical_records':len(prior),
           'exact_E191_title_components':len(old_titles),'exact_E191_normalized_snippets':len(old_snippets),
           'normalized_union_titles':len(set().union(*(set(x) for x in known.values()))),
           'private_inventory_sha256':corpus,'native_archive_body_opened':False,
           'author_development_opened':False,'network_requests':0})
    print('E209 sealed historical inventory before authorized archive access',count)


def native_rows(e188,spec,expected_sha):
    path=e188/'author-source-private'/spec['file']
    body=checked(path,expected_sha)
    git=sha1(f'blob {len(body)}\0'.encode()+body).hexdigest()
    need(len(body)==spec['bytes'] and git==spec['git_blob_sha1'],'publisher transport identity or cap differs')
    stream=io.StringIO(body.decode('utf-8',errors='strict'),newline='')
    parser=csv.DictReader(stream,delimiter='\t',quoting=csv.QUOTE_NONE,strict=True)
    need(tuple(parser.fieldnames)==NATIVE_HEADER,'publisher header differs')
    rows=list(parser)
    need(len(rows)==spec['rows'] and all(set(r)==set(NATIVE_HEADER)
              and all(v is not None for v in r.values())
              and r['ID'].startswith(spec['split']+'-') for r in rows),'source row count or native identity changed')
    return rows


def author_flags(row):
    raw=[row[side+'-coref'].casefold() for side in ('A','B')]
    return tuple(x=='true' for x in raw) if all(x in ('true','false') for x in raw) else None


def assign_orders(ids,domain):
    need(len(ids)%2==0 and len(ids)==len(set(ids)),'one-pass orientation preconditions not met')
    rows=sorted(ids,key=lambda i:rank(domain,i))
    return {i:j>=len(rows)//2 for j,i in enumerate(rows)}


def cohort_key(stratum):
    return '|'.join(stratum)


def select_rows(available,role,lock):
    domains=lock['frozen_domains']
    chosen={}
    for r in sorted(available,key=lambda x:rank(domains['page'],role,x['row']['ID'])):
        chosen.setdefault(r['title'],r)
    cells={s:[] for s in STRATA}
    for r in chosen.values():
        cells[r['stratum']].append(r)
    per=lock['archive_roles'][role]['target_per_stratum']
    ranked=[r for strata in STRATA
            for r in sorted(cells[strata],key=lambda c:rank(domains['select'],role,c['row']['ID']))[:per]]
    capacity={cohort_key(key):len(xs) for key,xs in cells.items()}
    admits=ranked if len(ranked)==len(STRATA)*per else []
    return chosen,admits,capacity


def qualify(base,pre,pre_pin,out):
    lock,basis=frozen()
    inv=json.loads(checked(pre/'inventory-receipt.json',pre_pin))
    need(inv['study']==lock['study'] and inv['pre_author_archive_access_basis']==basis
         and inv['native_archive_body_opened'] is False and inv['author_development_opened'] is False,
         'unrecognized pre-archive protocol and inventory freeze')
    projected=json.loads(checked(pre/'inventory.private.json',inv['private_inventory_sha256']))
    known={k:set(v) for k,v in projected['titles_by_catalogue'].items()}
    prior=projected['historical_author_ids']
    old_snippets={r['folded_snippet'] for r in prior.values()}
    historical_titles=known['e191_all_prior_scored_roles']
    reserved=set().union(*known.values())
    e188=base/lock['e188_dir']
    capture=json.loads(checked(e188/'receipts/native-capture.json',lock['e188_artifact_sha256']['receipts/native-capture.json']))
    frozen_source=json.loads(checked(e188/'gap-design.json',lock['e188_artifact_sha256']['gap-design.json']))
    need(frozen_source['publisher_commit']==lock['publisher_commit'],'publisher repository revision differs')
    for artifact in ('qualify_gap.py','acquire_gap.py'):
        checked(e188/artifact,lock['e188_artifact_sha256'][artifact])
    sys.path.insert(0,str(e188))
    from qualify_gap import locators, opportunity, strict_article
    from qualify_gap import fixture as inherited_geometry_fixture
    need(all(inherited_geometry_fixture().values()),'inherited geometry generated fixture failed')
    raw={role:native_rows(e188,spec,capture['objects'][spec['old_role']]['sha256'])
         for role,spec in lock['archive_roles'].items()}
    variants=defaultdict(list)
    title_roles=defaultdict(set)
    attest=defaultdict(list)
    observed={}
    seen_prior=set()
    for role in ROLES:
        for r in raw[role]:
            key=r['ID']
            title=article_title(r['URL'])
            snippet=fold(r['Text'])
            need(key not in observed and title==strict_article(r['URL']) and snippet,'independent row ID or source route differs')
            observed[key]={'title':title,'excerpt':snippet}
            variants[snippet].append(key)
            if title:
                title_roles[title].add(role)
            if key in prior:
                p=prior[key]
                need(title==p['title'] and snippet==p['folded_snippet'] and p['old_role']==lock['archive_roles'][role]['old_role']
                     and p['source_url']==r['URL'],'historical author row does not independently join')
                seen_prior.add(key)
            marks=tuple(sorted(((r['A-offset'],r['A'],r['A-coref'].casefold()),
                                (r['B-offset'],r['B'],r['B-coref'].casefold()))))
            k=(r['Text'],r['Pronoun-offset'],r['Pronoun'],tuple((p,t) for p,t,_ in marks))
            attest[k].append((key,tuple(flag for _,_,flag in marks)))
    need(seen_prior==set(prior) and len(prior)==480,'historical protected source join not exhaustive')
    cross={t for t,s in title_roles.items() if len(s)>1}
    repeated={i for ids in variants.values() if len(ids)>1 for i in ids}
    conflicts={i for items in attest.values() if len({f for _,f in items})>1 for i,_ in items}
    count={}
    rosters={}
    for role,rows in raw.items():
        reject=Counter()
        local=[]
        hits=Counter()
        pages={k:set() for k in known}
        exact_prior=Counter()
        for r in rows:
            i=r['ID']
            t=observed[i]['title']
            excerpt=observed[i]['excerpt']
            for name,values in known.items():
                if t in values:
                    hits[name]+=1
                    pages[name].add(t)
            exact_prior['native_id']+=i in prior
            exact_prior['normalized_excerpt']+=excerpt in old_snippets
            exact_prior['normalized_title']+=t in historical_titles
            if not t:
                reject['unapproved_title_route']+=1
                continue
            if t in cross:
                reject['cross_role_title']+=1
                continue
            if i in prior or excerpt in old_snippets or t in historical_titles:
                reject['e191_old_scored_atom_or_article']+=1
                continue
            if t in reserved:
                reject['additional_historical_title']+=1
                continue
            if i in conflicts:
                reject['cross_row_label_conflict']+=1
                continue
            if i in repeated:
                reject['duplicate_normalized_snippet']+=1
                continue
            labels=author_flags(r)
            group=PRONOUN.get(fold(r['Pronoun']))
            if labels is None or sum(labels)!=1 or group is None:
                reject['not_registered_single_positive']+=1
                continue
            spans,tokens,error=locators(r)
            if error:
                reject[error]+=1
                continue
            if opportunity(r,spans,tokens) is None:
                reject['fixed_geometry_unqualified']+=1
                continue
            local.append({'title':t,'row':r,'marked_spans':spans,'stratum':(group,'A' if labels[0] else 'B')})
        unique,role_rows,cells=select_rows(local,role,lock)
        rosters[role]=role_rows
        reject['extra_same_title_eligible_row']=len(local)-len(unique)
        need(sum(reject.values())+len(unique)==len(rows),'sequential attrition denominator failed')
        all_titles={observed[r['ID']]['title'] for r in rows}-{None}
        count[role]={'publisher_rows':len(rows),'publisher_normalized_titles':len(all_titles),
                     'eligible_rows_before_title_dedup':len(local),'eligible_components':len(unique),
                     'eligible_by_native_stratum':cells,'target_per_native_stratum':lock['archive_roles'][role]['target_per_stratum'],
                     'old_e191_positive_exclusion_checks':dict(exact_prior),'sequential_rejections':dict(reject),
                     'historical_overlap_breakdown':{name:{'rows':hits[name],'normalized_titles':len(pages[name])} for name in known},
                     'all_historical_union_titles_present':len(all_titles&reserved)}
    admitted=all(rosters.values())
    out.mkdir(mode=0o700)
    commitments={}
    admitted_titles=set()
    admitted_excerpts=set()
    for role,rows in rosters.items():
        count[role]['admitted_components']=len(rows) if admitted else 0
        if not admitted:
            continue
        domains=lock['frozen_domains']
        ids=[r['row']['ID'] for r in rows]
        by_order=assign_orders(ids,domains['one_pass_order'])
        need(sum(by_order.values())==len(ids)//2,'exact label-independent rotation balance failed')
        blind=[]
        scorer=[]
        chance={cohort_key(s):{'forward':0,'mirror':0} for s in STRATA}
        for r in sorted(rows,key=lambda x:rank(domains['record_order'],role,x['row']['ID'])):
            original=r['row']
            uid=original['ID']
            opaque=rank(domains['opaque'],role,uid)[:28]
            mode='mirror' if by_order[uid] else 'forward'
            chance[cohort_key(r['stratum'])][mode]+=1
            excerpt=observed[uid]['excerpt']
            need(r['title'] not in reserved|admitted_titles and uid not in prior and excerpt not in admitted_excerpts|old_snippets,
                 'admitted group overlaps a reserved title, snippet, identity or role')
            admitted_titles.add(r['title'])
            admitted_excerpts.add(excerpt)
            blind.append({'id':opaque,'snippet':original['Text'],'spans':r['marked_spans'],'fixed_one_pass_order':mode})
            scorer.append({'id':opaque,'author_id':uid,'answer':r['stratum'][1],'pronoun_stratum':r['stratum'][0],
                           'source_url':original['URL'],'normalized_title':r['title']})
        role_root=out/role
        reader=role_root/'reader-private'
        grades=role_root/'scorer-private'
        for path in (role_root,reader,grades):
            path.mkdir(mode=0o700)
        record={'study':lock['study'],'role':role,'rows':len(blind)}
        reader_pin=store(reader/'source.json',{**record,'records':blind})
        grader_pin=store(grades/'labels.json',{**record,'records':scorer})
        commitments[role]={'blind_source_sha256':reader_pin,'gold_attribution_sha256':grader_pin}
        count[role]['fixed_assignment_count']={'forward':len(ids)//2,'mirror':len(ids)//2}
        count[role]['fixed_assignment_counts_by_stratum']=chance
    result={'study':lock['study'],'basis':basis,'historical_inventory_receipt_sha256':pre_pin,
            'status':'qualified' if admitted else 'fixed_author_source_capacity_stop',
            'source_capture_sha256':lock['e188_artifact_sha256']['receipts/native-capture.json'],
            'prequalified_official_original_e191_roles_exactly_joined':len(seen_prior),
            'all_source_rows_seen':len(observed),'cross_split_normalized_titles':len(cross),
            'exact_normalized_duplicate_source_rows':len(repeated),'same_span_label_conflict_rows':len(conflicts),
            'exact_candidate_source_roles_disjoint':admitted,'source_role_counts':count,'private_commitments':commitments,
            'fixed_one_pass_seed_uses_labels':False,'author_development_opened':False,'cached_author_bytes':lock['source_body_cap_bytes'],
            'new_source_requests_or_bytes':0,'model_outputs_read_or_generated':0,'prompts_generated':0,
            'universal_canonical_redirect_independence_proven':False}
    pin=store(out/'qualification.json',result)
    print('E209 source-only result',result['status'],pin)
    if not admitted:
        raise SystemExit(2)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('inventory','qualify'))
    p.add_argument('--cache-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--inventory',type=Path)
    p.add_argument('--inventory-sha')
    a=p.parse_args()
    import os
    os.umask(0o077)
    if a.phase=='inventory':
        need(a.inventory is None and a.inventory_sha is None,'reservation stage cannot access publisher archive')
        inventory(a.cache_root,a.output)
    else:
        need(a.inventory is not None and a.inventory_sha,'seal historical inventory before qualifying source')
        qualify(a.cache_root,a.inventory,a.inventory_sha,a.output)
