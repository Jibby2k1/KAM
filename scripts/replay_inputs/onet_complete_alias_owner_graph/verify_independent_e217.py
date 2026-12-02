"""Independent byte reader, BFS owner graph, exact Fraction and matching check for E217."""
from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

ROOT=Path(__file__).resolve().parent
PIN='593bebf4b2a1d82bd70676edf9c5e68c50736ee7a39aa1c571a82508cafc6231'
AGGREGATE='aef0b0f6c6fec0d3370e7067b49c61170aec6e66615a460ce2a99e89ec840ff3'


def hash_bytes(data):
    return sha256(data).hexdigest()


def parse_ts(path,first,expected):
    blob=path.read_bytes()
    assert len(blob)==first['observed_bytes'] and hash_bytes(blob)==first['sha256']
    lines=blob.rstrip(b'\n').split(b'\n')
    f=[tuple(col.decode('utf-8') for col in row.rstrip(b'\r').split(b'\t')) for row in lines]
    assert len(f)==expected+1
    return f[1:]


def fold(surface):
    s=unicodedata.normalize('NFKC',surface).casefold()
    return ' '.join(s.split())


def lexical(s):
    return re.findall(r'[^\W\d_]+',s)


def components(ambiguity):
    edges=defaultdict(set)
    for owner_set in ambiguity.values():
        for code in owner_set:
            edges[code].update(owner_set-{code})
    seen={}
    sizes=[]
    for root in sorted(edges):
        if root in seen:
            continue
        queue=deque([root])
        seen[root]=root
        size=0
        while queue:
            node=queue.popleft()
            size+=1
            for linked in edges[node]:
                if linked not in seen:
                    seen[linked]=root
                    queue.append(linked)
        sizes.append((size,root))
    sizes.sort(reverse=True)
    largest_root=sizes[0][1]
    largest_size=sizes[0][0]
    aliases_in_largest=sum(seen[next(iter(codes))]==largest_root for codes in ambiguity.values())
    return len(sizes),largest_size,aliases_in_largest


def distinct_max_matching(left,right):
    graph={}
    for known, shapes in left.items():
        graph[known]=[absent for absent, extra in right.items() if absent[:2]==known[:2] and
                      any((max(0,w+delta),bin_id) in extra for w,bin_id in shapes for delta in (-1,0,1))]
    # Alternating-path BFS from each unmatched left endpoint, independent of registered tie order.
    link_right,link_left={},{}
    for root in sorted(graph):
        todo=deque([root]); tried_left={root}; parent_right={}
        leaf=None
        while todo and leaf is None:
            node=todo.popleft()
            for option in sorted(graph[node]):
                if option in parent_right:
                    continue
                parent_right[option]=node
                if option not in link_right:
                    leaf=option
                    break
                neighbor=link_right[option]
                if neighbor not in tried_left:
                    todo.append(neighbor)
                    tried_left.add(neighbor)
        while leaf is not None:
            node=parent_right[leaf]
            previous=link_left.get(node)
            link_left[node]=leaf
            link_right[leaf]=node
            leaf=previous
    assert len(link_left)==len(link_right) and set(link_left.values())==set(link_right)
    return len(link_left), len({owner[:2] for owner in link_left})


def verify(source):
    spec=json.loads((ROOT/'design.json').read_bytes())
    original=(ROOT/'aggregate.json').read_bytes()
    transport=(source/'transport.json').read_bytes()
    assert hash_bytes(original)==AGGREGATE and hash_bytes(transport)==PIN
    check=json.loads(original)
    source_meta=json.loads(transport)
    assert source_meta['exact_named_official_sources_both_repeated_bytes'] and source_meta['body_bytes']==5560774
    first,second=[source_meta['passes'][i] for i in ('1','2')]
    assert all(first[label]['sha256']==second[label]['sha256'] and first[label]['headers']['date']!=second[label]['headers']['date']
               for label in first)
    occ={code:title for code,title,_ in parse_ts(source/'Occupation Data.txt',first['Occupation Data.txt'],1016)}
    external=defaultdict(set)
    sources=Counter()
    for code,alias,_,tag in parse_ts(source/'Job Titles.txt',first['Job Titles.txt'],57543):
        assert code in occ
        external[fold(alias)].add(code)
        sources.update(tag.split(','))
    assert len(occ)==1016 and len(external)==check['published_owner_provenance']['unique_long_title_strict_keys']==46687
    assert sources==check['published_owner_provenance']['publisher_source_category_row_incidence']
    assert sum(len(s)>1 for s in external.values())==check['published_owner_provenance']['global_strict_multiowner_cues']==7061
    majors=sorted({k[:2] for k in occ},key=lambda m:hash_bytes((spec['phase_hash_domain']+'\x1f'+m).encode()))
    role={m:('development','held')[j%2] for j,m in enumerate(majors)}
    bank=set()
    token_banks=defaultdict(list)
    stop=set(spec['contents_stop_words'])
    titles={fold(t) for t in occ.values()}
    permutations={tuple(sorted(lexical(t))) for t in titles}
    for family in majors:
        code_subset=[c for c in occ if c[:2]==family]
        base=sorted({c[:7] for c in code_subset},key=lambda c: hash_bytes((spec['bank_hash_domain']+'\x1f'+family+'\x1f'+c).encode()))
        selected=set(base)-set(base[3::4])
        for code in code_subset:
            if code[:7] in selected:
                bank.add(code)
                token_banks[family].append(set(lexical(fold(occ[code])))-stop)
    scopes={p:{'present':defaultdict(set),'absent':defaultdict(set),'ambiguous':{}} for p in ('development','held')}
    cache={}
    for cue,owners in external.items():
        if any(c.isdecimal() for c in cue) or cue in titles or tuple(sorted(lexical(cue))) in permutations:
            continue
        values=[w for w in lexical(cue) if w not in stop]
        if len(values)<2:
            continue
        rp={role[c[:2]] for c in owners}
        if len(rp)!=1:
            continue
        phase,=rp
        group=scopes[phase]
        if len(owners)>1:
            if owners<=bank:
                group['ambiguous'][cue]=owners
            continue
        code,=owners
        major=code[:2]
        candidates=token_banks[major]
        if len(candidates)<=int(code in bank):
            continue
        vec=frozenset(values)
        key=major,vec
        if key not in cache:
            maximum=max(Fraction(len(vec & other),max(1,len(vec | other))) for other in candidates)
            cache[key]=next(i for i,cutoff in enumerate((0,Fraction(1,4),Fraction(1,2),1)) if maximum<=cutoff)
        group['present' if code in bank else 'absent'][code].add((len(values),cache[key]))
    report={}
    for phase,sc in scopes.items():
        got=check['phases'][phase]
        n,size,mass=components(sc['ambiguous'])
        matched,groups=distinct_max_matching(sc['present'],sc['absent'])
        assert len(sc['present'])==got['supported']['exact_codes'] and len(sc['absent'])==got['absent']['exact_codes']
        assert len(sc['ambiguous'])==got['ambiguous']['qualified_cues'] and n==got['ambiguous']['connected_owner_components']
        assert size==got['ambiguous']['largest_component_distinct_codes'] and matched==got['matched']['distinct_code_pairs']
        assert groups==got['matched']['majors']
        report[phase]={'whole_visible_ambiguity_cues':len(sc['ambiguous']),'independent_bfs_components':n,
                      'largest_component_exact_codes':size,'ambiguous_cues_in_largest_component':mass,
                      'independent_maximum_same_major_code_pairs':matched,'matched_major_groups':groups}
    assert check['all_source_gates_passed'] is False and not check['phases']['held']['gates']['whole_owner_ambiguity_capacity']
    return {'aggregate_verified_sha256':AGGREGATE,'publisher_source_record_count':58559,
            'official_record_owners_verified':1016,'raw_source_rows_or_cues_exported':0,
            'different_response_clocks_and_identical_body_hashes':True,'registered_gate_passed':False,
            'one_prespecified_held_ambiguity_component_gate_failed':True,'by_phase':report}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--source',required=True,type=Path);args=p.parse_args()
    print(json.dumps(verify(args.source),indent=2,sort_keys=True,allow_nan=False))
