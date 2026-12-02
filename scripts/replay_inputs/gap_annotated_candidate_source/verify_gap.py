"""Replay the exact GAP source results and independently check the admitted map joins."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from stat import S_IMODE
from unicodedata import normalize
from urllib.parse import parse_qs, unquote, urlsplit

from qualify_gap import qualify
from acquire_gap import PLAN, ROOT, RCP, SOURCE, digest, read, need, save


def body(obj): return (json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False)+'\n').encode()


def article_title(url):
    u=urlsplit(url)
    if u.path.startswith('/wiki/'):
        title=unquote(u.path[6:],errors='strict')
    else:
        title=parse_qs(u.query)['title'][0]
    from html import unescape
    return ' '.join(normalize('NFKC',unescape(title).replace('_',' ')).casefold().split())


def pronoun_group(token):
    return 'masculine' if token.casefold() in ('he','him','his') else 'feminine'


def coords_from_raw(row,key):
    begin=int(row[key+'-offset']); return begin,begin+len(row[key])


def verify():
    q=RCP/'source-qualification.json'; observed=read(q)
    blind=ROOT/'blinded-private/source-map.json'; truth=ROOT/'scorer-private/source-labels.json'
    core,maps,answers=qualify()
    need(maps and answers and observed['status']=='literal_source_candidates_admitted','admitted source scope changed')
    core['blinded_source_map_sha256']=sha256(body(maps)).hexdigest()
    core['scorer_seal_sha256']=sha256(body(answers)).hexdigest()
    need(body(core)==q.read_bytes() and body(maps)==blind.read_bytes() and body(answers)==truth.read_bytes(), 'idempotent frozen source replay differs')
    need(all(S_IMODE(p.stat().st_mode)==0o600 for p in (blind,truth)), 'blinded and scorer maps must be separate private files')
    seen_pages=set(); seen_rows=set(); offsets={}; strata_receipt={}
    for role,spec in PLAN['roles'].items():
        with (SOURCE/spec['file']).open(encoding='utf-8',newline='') as f:
            raw={r['ID']:r for r in csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE)}
        refs={row['id']:row for row in answers[role]}; strata=Counter()
        need(len(raw)==spec['rows'] and len(refs)==len(maps[role]),'native or selected denominator differs')
        tally=Counter()
        for r in raw.values():
            for key in ('Pronoun','A','B'):
                x,y=coords_from_raw(r,key)
                tally[key+'-exact']+=r['Text'][x:y]==r[key]
        offsets[role]=dict(tally)
        for item in maps[role]:
            code=item['id']; ref=refs[code]; row=raw[ref['author_id']]; page=article_title(row['URL'])
            need(set(item)=={'id','snippet','spans','focal_window','non_mention_windows'},'reader map includes an unapproved field')
            need(item['snippet']==row['Text'] and ref['source_url']==row['URL'] and page==ref['normalized_title'],'source map mismatches original row')
            need(page not in seen_pages and code not in seen_rows,'duplicate component or code among admitted rows')
            seen_pages.add(page); seen_rows.add(code)
            label_flags=[row[k+'-coref'].casefold()=='true' for k in ('A','B')]
            need(sum(label_flags)==1 and ref['answer']==('A' if label_flags[0] else 'B'),'private scorer labels differ')
            strata[pronoun_group(row['Pronoun'])+'|'+ref['answer']]+=1
            snippet=item['snippet']; words=list(re.finditer(r"[^\W_]+(?:[’'][^\W_]+)*",snippet))
            for key,span in item['spans'].items():
                a,b=span['char']; lo,hi=span['word']
                need((a,b)==coords_from_raw(row,key) and snippet[a:b]==row[key]
                     and [a,b]==[words[lo].start(),words[hi-1].end()],'selected exact character or word anchors differ')
            minimum=min(v['char'][0] for v in item['spans'].values()); maximum=max(v['char'][1] for v in item['spans'].values())
            x,y=item['focal_window']['char']; need(x<=minimum<maximum<=y,'focal window omitted one marked span')
            first,second=item['non_mention_windows']; maximum_difference=PLAN['geometry']['max_window_distance_difference']
            need(first['side']==second['side'] and first['word'][1]<=second['word'][0]
                 and abs(first['distance_words']-second['distance_words'])<=maximum_difference,'window pairing invalid')
            widths=[]
            for win in (first,second):
                x,y=win['char']; lo,hi=win['word']; widths.append(y-x)
                need(hi-lo==PLAN['geometry']['nonmention_lexical_words_per_window'] and [x,y]==[words[lo].start(),words[hi-1].end()],
                     'non-mention window source geometry differs')
                need(all(y<=p['char'][0] or x>=p['char'][1] for p in item['spans'].values()),'non-mention window overlaps marked span')
                p0,p1=item['spans']['Pronoun']['word']
                distance=p0-hi if win['side']=='before' else lo-p1
                need(distance==win['distance_words'] and PLAN['geometry']['anchor_distance_min_words']<=distance<=PLAN['geometry']['anchor_distance_max_words'],
                     'pronoun distance differs')
            need(abs(widths[0]-widths[1])<=PLAN['geometry']['max_window_character_width_difference'],'non-mention character width difference is out of bounds')
        need(len(strata)==4 and all(x==spec['target_per_cell'] for x in strata.values()),'admitted strata quotas differ')
        strata_receipt[role]=dict(strata)
    results={'source_qualification_sha256':digest(q),'blinded_source_map_sha256':digest(blind),'scorer_seal_sha256':digest(truth),
             'exact_map_and_aggregate_replayed':True,'independent_join_verified':True,'private_artifact_permissions_verified':True,
             'author_raw_exact_character_offsets':offsets,'admitted_strata_counts':strata_receipt,
             'unique_normalized_page_count_across_roles':len(seen_pages),'scores_or_prompts_made':False}
    print('GAP verification',save(RCP/'independent-source-readback.json',results),len(seen_pages))


if __name__=='__main__': verify()
