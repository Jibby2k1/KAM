"""Bounded GAP source census, lexical geometry and blinded annotated-candidate maps."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from html import unescape
from pathlib import Path
import re
from unicodedata import normalize
from urllib.parse import parse_qs, unquote, urlsplit

from acquire_gap import ROOT, SOURCE, RCP, PLAN, blob_id, check_plan, digest, need, read, save

HEAD=('ID','Text','Pronoun','Pronoun-offset','A','A-offset','A-coref','B','B-offset','B-coref','URL')
WORDS=re.compile(r"[^\W_]+(?:[’'][^\W_]+)*",re.UNICODE)
HEADERS={'wiki','special','file','category','help','talk','user','user talk','template','portal','module','mediawiki','draft','wikipedia','book','timedtext'}
GENDERS={**dict.fromkeys(('he','him','his'),'masculine'),**dict.fromkeys(('she','her','hers'),'feminine')}
CELL=tuple((g,answer) for g in ('masculine','feminine') for answer in ('A','B'))
GEOMETRY=PLAN['geometry']


def fold(s):
    return ' '.join(normalize('NFKC',s).casefold().split())


def normalize_title(s):
    return fold(unescape(s).replace('_',' '))


def strict_article(url):
    try:
        u=urlsplit(url)
        if u.scheme not in ('http','https') or u.netloc not in ('en.wikipedia.org','en.m.wikipedia.org'):
            return None
        if u.path.startswith('/wiki/'):
            part=u.path[len('/wiki/'):]
            if re.search(r'%(?![a-fA-F0-9]{2})',part): return None
            title=unquote(part,encoding='utf-8',errors='strict')
        elif u.path=='/w/index.php':
            vals=parse_qs(u.query,encoding='utf-8',errors='strict').get('title',[])
            if len(vals)!=1: return None
            title=vals[0]
        else:
            return None
        key=normalize_title(title)
        return key if key and not any(ord(c)<32 for c in title) and (':' not in key or key.partition(':')[0] not in HEADERS) else None
    except (UnicodeError,ValueError):
        return None


def hash_of(*items):
    return sha256('|'.join([PLAN['case_salt'],*map(str,items)]).encode()).hexdigest()


def row_title_catalogues():
    out={}
    for name,pin in PLAN['prior_catalogs'].items():
        path=ROOT/pin['path']
        need(digest(path)==pin['sha256'],'prior reservation bytes differ')
        source=read(path)
        need(len(source)==pin['entries'],'prior reservation count differs')
        if name=='restored_wikipedia_reservations':
            out[name]={normalize_title(title) for spellings in source.values() for title in spellings}
        else:
            out[name]={strict_article(row[1]) for row in source.values()}
        need(None not in out[name] and '' not in out[name],'prior catalogue article format differs')
    return out


def overlap(first,second):
    return first[0]<second[1] and second[0]<first[1]


def tokenize(text):
    return [(match.start(),match.end(),fold(match.group())) for match in WORDS.finditer(text)]


def locators(row):
    text=row['Text']; spans={}; tokens=tokenize(text)
    if not 0<len(tokens)<=GEOMETRY['max_snippet_lexical_words']:
        return None,None,'source_length'
    left={x:i for i,(x,_,_) in enumerate(tokens)}
    right={y:i+1 for i,(_,y,_) in enumerate(tokens)}
    for key in ('Pronoun','A','B'):
        body=row[key]; pos=row[key+'-offset']
        if not body or not re.fullmatch(r'[0-9]+',pos): return None,None,'exact_offset'
        x=int(pos); y=x+len(body)
        if text[x:y]!=body or x not in left or y not in right or left[x]>=right[y]:
            return None,None,'exact_offset'
        spans[key]={'char':[x,y],'word':[left[x],right[y]]}
    if any(overlap(spans[a]['char'],spans[b]['char']) for a,b in (('A','B'),('A','Pronoun'),('B','Pronoun'))):
        return None,None,'overlapping_marks'
    def identity(role):
        x,y=spans[role]['word']; return tuple(token[2] for token in tokens[x:y])
    a,b=identity('A'),identity('B')
    smaller,larger=sorted((a,b),key=len)
    if any(larger[j:j+len(smaller)]==smaller for j in range(len(larger)-len(smaller)+1)):
        return None,None,'candidate_alias_or_equal'
    return spans,tokens,None


def opportunity(row,spans,tokens):
    repeated=set()
    values=tuple(t[2] for t in tokens)
    for span in spans.values():
        a,b=span['word']; marked=values[a:b]; n=b-a
        for i in range(len(values)-n+1):
            if values[i:i+n]==marked:
                repeated.update(range(i,i+n))
    p,q=spans['Pronoun']['word']; width=GEOMETRY['nonmention_lexical_words_per_window']
    candidates=[]
    for i in range(len(tokens)-width+1):
        j=i+width
        if any(k in repeated for k in range(i,j)):
            continue
        side='before' if j<=p else 'after' if i>=q else None
        distance=p-j if side=='before' else i-q
        if not side or not GEOMETRY['anchor_distance_min_words']<=distance<=GEOMETRY['anchor_distance_max_words']:
            continue
        x,y=tokens[i][0],tokens[j-1][1]
        candidates.append({'char':[x,y],'word':[i,j],'side':side,'distance_words':distance})
    pairs=[]
    for num,a in enumerate(candidates):
        for b in candidates[num+1:]:
            if a['side']!=b['side'] or overlap(a['word'],b['word']): continue
            dist=abs(a['distance_words']-b['distance_words'])
            char=abs((a['char'][1]-a['char'][0])-(b['char'][1]-b['char'][0]))
            if dist<=GEOMETRY['max_window_distance_difference'] and char<=GEOMETRY['max_window_character_width_difference']:
                pairs.append(((dist,char,hash_of('window',row['ID'],a['word'][0],b['word'][0])),a,b))
    if not pairs:
        return None
    score,a,b=min(pairs,key=lambda x:x[0]); pad=GEOMETRY['focal_padding_words']
    lo=max(0,min(s['word'][0] for s in spans.values())-pad)
    hi=min(len(tokens),max(s['word'][1] for s in spans.values())+pad)
    return {'focal_window':{'word':[lo,hi],'char':[tokens[lo][0],tokens[hi-1][1]]},'non_mention_windows':[a,b],
            'distance_difference':score[0],'character_width_difference':score[1]}


def flags(row):
    val=[row[k+'-coref'].casefold() for k in ('A','B')]
    if any(x not in ('true','false') for x in val):
        return None
    return tuple(x=='true' for x in val)


def fixture():
    text='Alice and Bella greet visitors at museum every morning before breakfast during summer before they hear farmers nearby, she smiled.'
    row={'Text':text,'A':'Alice','B':'Bella','Pronoun':'she','ID':'example','A-coref':'TRUE','B-coref':'FALSE'}
    for name in ('A','B','Pronoun'): row[name+'-offset']=str(text.index(row[name]))
    spans,words,err=locators(row)
    need(err is None and flags(row)==(True,False) and opportunity(row,spans,words) is not None,'generated source geometry differs')
    reverse={**row,'A-offset':'3'}
    need(locators(reverse)[2]=='exact_offset','incorrect offset was accepted')
    need(strict_article('http://en.m.wikipedia.org/wiki/An_example#part')==strict_article('https://en.wikipedia.org/w/index.php?title=An%20example&oldid=23')
         and strict_article('https://en.wikipedia.org/wiki/File:Thing') is None,'URL identity fixture differs')
    return {'exact_offsets':True,'component_link':True,'nonmention_geometry':True}


def record_author():
    check_plan()
    capture=read(RCP/'native-capture.json')
    need(capture['pre_source_lock_sha256']==digest(RCP/'pre-source-lock.json') and capture['publisher_total_body_bytes']<=PLAN['cumulative_publisher_body_cap_bytes'], 'capture differs')
    catalogues=row_title_catalogues()
    split_rows={}
    identity=set()
    for role,spec in PLAN['roles'].items():
        path=SOURCE/spec['file']; data=path.read_bytes()
        need(len(data)==spec['bytes'] and blob_id(data)==spec['git_blob_sha1'] and digest(path)==capture['objects'][role]['sha256'],'source bytes differ')
        with path.open('r',encoding='utf-8',newline='') as input_:
            parser=csv.DictReader(input_,delimiter='\t',quoting=csv.QUOTE_NONE,strict=True)
            need(tuple(parser.fieldnames)==HEAD,'author header differs')
            rows=list(parser)
        need(len(rows)==spec['rows'] and all(set(row)==set(HEAD) and all(v is not None for v in row.values()) for row in rows),'author row denominator or schema differs')
        for row in rows:
            uid=row['ID']; need(uid and uid not in identity and uid.startswith(spec['native_split']+'-'),'publisher row identity conflicted')
            identity.add(uid)
        split_rows[role]=rows
    return capture,split_rows,catalogues


def qualify():
    fixture_checks=fixture()
    capture,splits,catalogues=record_author()
    known_pages=defaultdict(set); identical=defaultdict(list); by_title={}
    native_by_excerpt=defaultdict(set); conflict_rows=defaultdict(set)
    for role,rows in splits.items():
        for row in rows:
            uid=row['ID']; title=strict_article(row['URL']); by_title[uid]=title
            if title: known_pages[title].add(role)
            identical[fold(row['Text'])].append(uid)
            marks=tuple(sorted(((row['A-offset'],row['A'],row['A-coref'].casefold()),(row['B-offset'],row['B'],row['B-coref'].casefold()))))
            key=(row['Text'],row['Pronoun-offset'],row['Pronoun'],tuple((x,y) for x,y,_ in marks))
            native_by_excerpt[key].add(tuple(flag for _,_,flag in marks))
            conflict_rows[key].add(uid)
    duplicates=set().union(*(set(ids) for ids in identical.values() if len(ids)>1))
    conflicts=set().union(*(conflict_rows[k] for k,vals in native_by_excerpt.items() if len(vals)>1))
    cross={title for title,roles in known_pages.items() if len(roles)>1}
    reserved=set().union(*catalogues.values())
    counts,selectable={},{}
    for role,rows in splits.items():
        rejects=Counter(); local=[]; page_hits={name:set() for name in catalogues}; row_hits=Counter()
        valid_titles={by_title[r['ID']] for r in rows if by_title[r['ID']]}
        for row in rows:
            uid=row['ID']; title=by_title[uid]; labels=flags(row)
            for name,keys in catalogues.items():
                if title in keys: row_hits[name]+=1; page_hits[name].add(title)
            if not title: rejects['nonarticle_url']+=1; continue
            if title in cross: rejects['cross_split_article']+=1; continue
            if title in reserved: rejects['prior_article_reservation']+=1; continue
            if uid in duplicates: rejects['duplicate_normalized_snippet']+=1; continue
            if labels is None: rejects['invalid_coreference_flag']+=1; continue
            if sum(labels)!=1: rejects['not_single_coreferent']+=1; continue
            gender=GENDERS.get(fold(row['Pronoun']))
            if gender is None: rejects['pronoun_group_outside_scope']+=1; continue
            spans,words,err=locators(row)
            if err: rejects[err]+=1; continue
            geom=opportunity(row,spans,words)
            if geom is None: rejects['no_registered_nonmention_window_pair']+=1; continue
            local.append((title,row,spans,geom,(gender,'A' if labels[0] else 'B')))
        winners={}
        for entry in sorted(local,key=lambda x:hash_of('page',x[1]['ID'])):
            winners.setdefault(entry[0],entry)
        rejects['second_eligible_row_same_article']=len(local)-len(winners)
        strata={c:[] for c in CELL}
        for entry in winners.values(): strata[entry[-1]].append(entry)
        target=PLAN['roles'][role]['target_per_cell']
        selected=[]
        for cell in CELL:
            sorted_cases=sorted(strata[cell],key=lambda entry:hash_of('roster',entry[1]['ID']))
            selected.extend(sorted_cases[:target])
        need(sum(rejects.values())+len(winners)==len(rows),'sequential attrition does not sum to source')
        selectable[role]=selected if all(len(values)>=target for values in strata.values()) else None
        counts[role]={'native_rows':len(rows),'normalized_titles':len(valid_titles),'row_attrition':dict(rejects),
            'source_per_row_geometry_pass':len(local),'eligible_component_count':len(winners),'requested_each_of_four_cells':target,
            'eligible_counts_by_gender_and_author_answer':{'|'.join(c):len(v) for c,v in strata.items()},
            'normalized_cross_split_titles_in_role':len(valid_titles&cross),
            'native_rows_in_duplicate_normalized_snippet':sum(r['ID'] in duplicates for r in rows),
            'native_rows_in_label_conflict':sum(r['ID'] in conflicts for r in rows),
            'prior_title_overlap_per_catalog':{n:{'native_rows':row_hits[n],'normalized_titles':len(t)} for n,t in page_hits.items()},
            'prior_overlap_union_titles':len(valid_titles&reserved)}
    admitted=all(rows is not None for rows in selectable.values())
    maps={}; scorer={}
    if admitted:
        seen=set()
        for role,rows in selectable.items():
            maps[role]=[]; scorer[role]=[]
            for page,row,spans,geom,(_,answer) in sorted(rows,key=lambda entry:hash_of('reader_order',entry[1]['ID'])):
                need(page not in seen,'selected article pooled across role or duplicate');seen.add(page)
                key=hash_of('opaque',row['ID'])[:28]
                maps[role].append({'id':key,'snippet':row['Text'],'spans':spans,'focal_window':geom['focal_window'],
                                   'non_mention_windows':geom['non_mention_windows']})
                scorer[role].append({'id':key,'answer':answer,'author_id':row['ID'],'source_url':row['URL'],'normalized_title':page})
            need(len(maps[role])==PLAN[('development_target' if role=='dev' else 'held_target')],'selected cohort size differs')
            counts[role]['admitted_count']=len(maps[role])
            cc={'max_anchor_distance_difference':0,'max_character_width_difference':0,'min_focal_word_length':10000,'max_focal_word_length':0}
            for _,_,_,g,_ in rows:
                cc['max_anchor_distance_difference']=max(cc['max_anchor_distance_difference'],g['distance_difference'])
                cc['max_character_width_difference']=max(cc['max_character_width_difference'],g['character_width_difference'])
                a,b=g['focal_window']['word']; length=b-a
                cc['min_focal_word_length']=min(cc['min_focal_word_length'],length); cc['max_focal_word_length']=max(cc['max_focal_word_length'],length)
            counts[role]['admitted_source_geometry']=cc
    else:
        for c in counts.values(): c['admitted_count']=0
    receipt={'study':PLAN['study'],'status':'literal_source_candidates_admitted' if admitted else 'source_capacity_stop',
        'fixture':fixture_checks,'pre_source_lock_sha256':digest(RCP/'pre-source-lock.json'),'native_capture_sha256':digest(RCP/'native-capture.json'),
        'publisher_total_body_bytes':capture['publisher_total_body_bytes'],'source_split_census':counts,
        'prior_catalogue_normalized_keys':{name:len(v) for name,v in catalogues.items()},'prior_normalized_key_union':len(reserved),
        'cross_split_normalized_title_components_excluded':len(cross),'all_prior_and_roles_use_title_identity_only':True,
        'redirect_complete_independence_proven':False,'prior_docred_full_page_ids_resolved':False,
        'scorer_link_is_private':True,'human_evidence_or_rationale_claimed':False,'model_scores_or_prompts_generated':False}
    return receipt,maps,scorer


def run():
    receipt,maps,scorer=qualify()
    if maps:
        blind=ROOT/'blinded-private'; truth=ROOT/'scorer-private'
        blind.mkdir(mode=0o700);truth.mkdir(mode=0o700)
        receipt['blinded_source_map_sha256']=save(blind/'source-map.json',maps)
        receipt['scorer_seal_sha256']=save(truth/'source-labels.json',scorer)
    else:
        receipt['blinded_source_map_sha256']=receipt['scorer_seal_sha256']=None
    print('GAP qualification', save(RCP/'source-qualification.json',receipt),receipt['status'])


if __name__=='__main__': run()
