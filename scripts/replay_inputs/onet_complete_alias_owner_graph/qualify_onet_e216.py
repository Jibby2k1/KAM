"""Offline E216 title-owner qualification. Emit aggregate-only exact publisher membership counts."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import io
from pathlib import Path
import re
import unicodedata

from fetch_onet_e216 import PATHS, PIN, ROOT, encode, frozen_json, require, save, sha

HEADERS={'Job Titles.txt':('O*NET-SOC Code','Job Title','Short Title','Source(s)'),
         'Occupation Data.txt':('O*NET-SOC Code','Title','Description')}
CODE=re.compile(r'[0-9]{2}-[0-9]{4}\.[0-9]{2}\Z')
TAGS=frozenset(f'{j:02d}' for j in range(1,11))
WORDS=re.compile(r'[^\W\d_]+',re.UNICODE)
PHASES=('development','held')


def rank(domain,*items):
    return sha(('\x1f'.join((domain,*items))).encode())


def strict(text):
    return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())


def words(text):
    return WORDS.findall(text)


def contents(text,stop):
    return tuple(w for w in words(text) if w not in stop)


def table(raw,name,expected):
    text=raw.decode('utf-8-sig',errors='strict')
    require('\x00' not in text,'NUL in publisher TSV')
    primary=list(map(tuple,csv.reader(io.StringIO(text,newline=''),delimiter='\t',quoting=csv.QUOTE_NONE,strict=True)))
    plain=text.removesuffix('\n').split('\n')
    secondary=[tuple(line.removesuffix('\r').split('\t')) for line in plain]
    require(primary==secondary and len(primary)==expected+1 and primary[0]==HEADERS[name],
            'parser, ordered schema or publisher cardinality discrepancy')
    require(all(len(row)==len(primary[0]) and CODE.fullmatch(row[0]) for row in primary[1:]),
            'TSV field width or O*NET-SOC code differs from official contract')
    return primary[1:]


def inventory(occupations,policy):
    groups=defaultdict(set)
    for code in occupations:
        groups[code[:2]].add(code[:7])
    order=sorted(groups,key=lambda major:(rank(policy['phase_hash_domain'],major),major))
    roles={major:PHASES[i%2] for i,major in enumerate(order)}
    kept=set()
    for major,bases in groups.items():
        order=sorted(bases,key=lambda b:(rank(policy['bank_hash_domain'],major,b),b))
        kept.update(base for i,base in enumerate(order) if i%4<3)
    visible={code for code in occupations if code[:7] in kept}
    require({c[:7] for c in visible}.isdisjoint(c[:7] for c in set(occupations)-visible),
            'exact O*NET suffix siblings crossed into another bank role')
    return roles,visible


def build_owner_sets(rows,occupations):
    owners=defaultdict(lambda: defaultdict(set))
    raw_variants=defaultdict(set)
    punctuation_surface=defaultdict(set)
    short_forms_present=0
    count=Counter()
    for code,title,short,source in rows:
        require(code in occupations and strict(title) and len(title)<=250 and len(short)<=150 and len(source)<=50,
                'invalid title ownership or documented field width')
        # These are publisher source categories, with no presumed reliability ordering.
        tags=tuple(x.strip() for x in source.split(','))
        require(all(x in TAGS for x in tags) and len(tags)==len(set(tags)),
                'malformed or missing official source category')
        cue=strict(title)
        owners[cue][code].update(tags)
        raw_variants[cue].add(title)
        punctuation_surface[' '.join(words(cue))].add(cue)
        count.update(tags)
        short_forms_present+=bool(strict(short) and strict(short)!='n/a')
    extra=0
    for keys in punctuation_surface.values():
        joint=set().union(*(owners[k] for k in keys))
        extra+=len(keys)>1 and len(joint)>max(len(owners[k]) for k in keys)
    audits={'unique_long_title_strict_keys':len(owners), 'strict_keys_with_multiple_raw_spellings':sum(len(a)>1 for a in raw_variants.values()),
            'punctuation_or_nonword_normalization_adds_owner_groups':extra,
            'global_strict_multiowner_cues':sum(len(a)>1 for a in owners.values()),
            'globally_maximum_owner_set_size':max(map(len,owners.values())),
            'short_title_present_rows_descriptive_only':short_forms_present,'publisher_source_category_row_incidence':dict(count)}
    return owners,audits


def lexical_shape(content,others):
    best_n,best_d,ties=0,1,0
    for title in others:
        n,d=len(content & title),len(content | title)
        d=max(1,d)
        if n*best_d > best_n*d:
            best_n,best_d,ties=n,d,1
        elif n*best_d==best_n*d:
            ties+=1
    bin_id=0 if best_n==0 else 1 if 4*best_n<=best_d else 2 if 2*best_n<=best_d else 3
    return bin_id,ties


def component_sizes(owner_sets):
    nodes={x:x for owners in owner_sets for x in owners}
    def find(u):
        while nodes[u]!=u:
            nodes[u]=nodes[nodes[u]]
            u=nodes[u]
        return u
    for owners in owner_sets:
        first,*rest=sorted(owners)
        for node in rest:
            nodes[find(node)]=find(first)
    return sorted(Counter(find(node) for node in nodes).values(),reverse=True)


def sparse_matched_pairs(support,absent,domain):
    edges={}
    for left,first in support.items():
        for right,second in absent.items():
            if left[:2]!=right[:2]:
                continue
            options=[]
            for (length,bin_id),cue in first.items():
                for delta in (-1,0,1):
                    other=second.get((length+delta,bin_id))
                    if other is not None:
                        options.append((rank(domain,'pair',cue,other),cue,other))
            if options:
                _,cue,other=min(options)
                edges[left,right]=(cue,other)
    adjacency=defaultdict(list)
    for left,right in edges:
        adjacency[left].append(right)
    for left,rights in adjacency.items():
        rights.sort(key=lambda right:(rank(domain,'edge',left,right),right))
    assigned={}
    def augment(left,seen):
        for right in adjacency[left]:
            if right in seen:
                continue
            seen.add(right)
            if right not in assigned or augment(assigned[right],seen):
                assigned[right]=left
                return True
        return False
    for left in sorted(adjacency,key=lambda code:(rank(domain,'left-owner',code),code)):
        augment(left,set())
    profiles=sorted((left,right,*edges[left,right]) for right,left in assigned.items())
    require(len({l for l,_,_,_ in profiles})==len({r for _,r,_,_ in profiles})==len(profiles),
            'a matched exact owner was reused')
    return profiles


def census(occupations,owners,policy):
    roles,visible=inventory(occupations,policy)
    literal=set(map(strict,occupations.values()))
    permuted={tuple(sorted(words(t))) for t in literal}
    stop=set(policy['contents_stop_words'])
    canonical_in_bank=defaultdict(list)
    for code in visible:
        canonical_in_bank[code[:2]].append(frozenset(contents(strict(occupations[code]),stop)))
    timing_forbidden=True
    phase_lists={p:{label:{} for label in ('supported','absent','ambiguous')} for p in PHASES}
    lexical_filters=Counter()
    accepted_giant_basis=[]
    lexical_cache={}
    for cue,by_code in owners.items():
        tags=set().union(*by_code.values())
        if cue in literal or tuple(sorted(words(cue))) in permuted:
            lexical_filters['canonical_or_trivial_permutation']+=1
            continue
        if any(ch.isdecimal() for ch in cue):
            lexical_filters['contains_decimal_digits']+=1
            continue
        terms=contents(cue,stop)
        if len(terms)<policy['min_content_words']:
            lexical_filters['too_few_content_words']+=1
            continue
        major={code[:2] for code in by_code}
        splits={roles[m] for m in major}
        if len(by_code)>1:
            accepted_giant_basis.append(tuple(by_code))
        if len(splits)!=1:
            lexical_filters['whole_owner_set_crosses_phases']+=1
            continue
        phase,=splits
        is_visible=visible.intersection(by_code)
        if len(by_code)>1:
            if len(is_visible)==len(by_code):
                phase_lists[phase]['ambiguous'][cue]=(tuple(sorted(by_code)),tags)
            elif is_visible:
                lexical_filters['multilabel_partially_in_bank']+=1
            else:
                lexical_filters['multilabel_wholly_outside_bank']+=1
            continue
        code,=by_code
        fam=code[:2]
        same_family=canonical_in_bank[fam]
        if len(same_family)<=int(code in visible):
            lexical_filters['no_inbank_same_major_competitor']+=1
            continue
        token_set=frozenset(terms)
        criterion=fam,token_set
        if criterion not in lexical_cache:
            lexical_cache[criterion]=lexical_shape(token_set,same_family)
        lexical_bin,ties=lexical_cache[criterion]
        label='supported' if is_visible else 'absent'
        phase_lists[phase][label][cue]=(code, len(terms), lexical_bin, ties, tags)

    result={}
    per_phase_owner_sets={p:set() for p in PHASES}
    digest_only=[]
    domain=policy['matching_hash_domain']
    for phase,labels in phase_lists.items():
        report={}
        options={}
        for label in ('supported','absent'):
            table=labels[label]
            exact_codes={v[0] for v in table.values()}
            per_phase_owner_sets[phase].update(exact_codes)
            report[label]={'qualified_cues':len(table),'exact_codes':len(exact_codes),'majors':len({k[:2] for k in exact_codes}),
                           'source_tag_incidence':dict(Counter(t for *_,tags in table.values() for t in tags)),
                           'lexical_bin_counts':dict(Counter(str(v[2]) for v in table.values())),
                           'tied_max_visible_jaccard_cues':sum(v[3]>1 for v in table.values())}
            representatives=defaultdict(dict)
            for cue,(code,length,bucket,_,_) in sorted(table.items(),key=lambda v:(rank(domain,'cue',v[0]),v[0])):
                representatives[code].setdefault((length,bucket),cue)
            options[label]=representatives
        ambiguity=labels['ambiguous']
        registers=[codes for codes,_ in ambiguity.values()]
        components=component_sizes(registers)
        target_set={code for group in registers for code in group}
        per_phase_owner_sets[phase].update(target_set)
        report['ambiguous']={'qualified_cues':len(ambiguity),'exact_codes':len(target_set),'majors':len({k[:2] for k in target_set}),
                             'connected_owner_components':len(components),'largest_component_distinct_codes':max(components,default=0),
                             'owner_set_size_histogram':dict(Counter(str(len(z)) for z in registers)),
                             'source_tag_incidence':dict(Counter(t for _,tags in ambiguity.values() for t in tags))}
        matched=sparse_matched_pairs(options['supported'],options['absent'],domain)
        digest_only.extend((phase,*row) for row in matched)
        report['matched']={'distinct_code_pairs':len(matched),'majors':len({row[0][:2] for row in matched})}
        report['role_inventory']={'major_groups':sum(p==phase for p in roles.values()),
                                  'all_code_rows':sum(roles[c[:2]]==phase for c in occupations),
                                  'visible_code_rows':sum(roles[c[:2]]==phase for c in visible)}
        minima=policy['gates_per_phase']
        report['gates']={'supported_source_capacity':report['supported']['exact_codes']>=minima['supported_codes'] and report['supported']['majors']>=minima['supported_majors'],
                         'absent_source_capacity':report['absent']['exact_codes']>=minima['absent_codes'] and report['absent']['majors']>=minima['absent_majors'],
                         'whole_owner_ambiguity_capacity':len(ambiguity)>=minima['ambiguous_cues'] and len(components)>=minima['ambiguous_components'] and report['ambiguous']['majors']>=minima['ambiguous_majors'],
                         'lexically_matched_capacity':len(matched)>=minima['matched_code_pairs'] and report['matched']['majors']>=minima['matched_majors']}
        report['passed']=all(report['gates'].values())
        result[phase]=report
    selected_cues={p:{a for subset in phase_lists[p].values() for a in subset} for p in PHASES}
    require(per_phase_owner_sets['development'].isdisjoint(per_phase_owner_sets['held']) and
            selected_cues['development'].isdisjoint(selected_cues['held']),'phase ownership or cue leakage')
    global_components=component_sizes(accepted_giant_basis)
    return {'phases':result,'lexical_or_scope_filter_counts':dict(lexical_filters),'exact_global_active_owners':len(occupations),
            'bank_visible_exact_codes':len(visible),'bank_excluded_exact_codes':len(occupations)-len(visible),
            'major_family_count':len(roles),'largest_global_connected_component_before_role_exclusions':max(global_components,default=0),
            'cross_phase_owner_or_cue_overlap':0,'bank_phase_commitment':sha(encode({'roles':roles,'visible':sorted(visible)})),
            'matched_case_commitment':sha(encode(digest_only)),'all_source_gates_passed':all(p['passed'] for p in result.values()),
            'no_timing_or_scoring':timing_forbidden}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--transport-sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    spec=frozen_json(ROOT/'design.json')
    preflight=frozen_json(ROOT/'dedicated-schema-preflight.json',PIN)
    receipt=frozen_json(a.source/'transport.json',a.transport_sha256)
    require(receipt['transport_complete'] and not receipt['errors'] and receipt['get_attempts']==2
            and receipt['body_bytes_read']==preflight['future_pending_exact_text_bytes'] and receipt['bulk_archives']==0,
            'sealed publisher transport failed or exceeds scope')
    streams={}
    for label in PATHS:
        artifact=receipt['objects'][label]
        meta=preflight['dataset_heads'][label]['headers']
        raw=(a.source/label).read_bytes()
        require(artifact['strong_etag']==meta['etag'] and artifact['url']==PATHS[label]
                and artifact['size']==int(meta['content-length'])==len(raw) and artifact['sha256']==sha(raw),
                'publisher body identity or exact size changed')
        streams[label]=table(raw,label,spec['expected_source_rows'][label])
    origins=streams['Occupation Data.txt']
    occupations={code:title for code,title,description in origins if title and description and len(title)<=150 and len(description)<=1000}
    require(len(occupations)==len(origins),'canonical occupation rows have duplicates or invalid required fields')
    owners,audit=build_owner_sets(streams['Job Titles.txt'],occupations)
    report=census(occupations,owners,spec)
    save(a.output,{'study':spec['study'],'attribution':spec['attribution'],'body_receipt_sha256':a.transport_sha256,
                   'official_schema_source_rows':{k:len(v) for k,v in streams.items()},'bytes_read':receipt['body_bytes_read'],
                   'direct_tsv_readers_agreed_on_all_ordered_rows':True,'published_owner_provenance':audit,**report,
                   'raw_rows_or_titles_exported':0,'model_cost_or_output_rows_opened':0,'hpg':0})


if __name__=='__main__':
    main()
