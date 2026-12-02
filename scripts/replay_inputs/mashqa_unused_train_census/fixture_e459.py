"""Generated exact work for rank exclusions, role intervals, matching and old pair parity."""
from itertools import combinations
import json

from census_e459 import count, matchable, one_inventory, role_bounds
from count_mashqa_e443 import Document, Question, normalized_article


def choose_bruteforce(width,a,b):
    positions=[i for i in range(width) if i not in a|b]
    zone=lambda i:(5*i)//width
    first=[i for i in positions if any(zone(i)==zone(j) for j in a-b)]
    second=[i for i in positions if any(zone(i)==zone(j) for j in b-a)]
    return any(not set(left)&set(right) for left in combinations(first,2) for right in combinations(second,2))


def example(i):
    candidates=tuple(f'Unique generated sentence {i} at ordinal {j}.' for j in range(20))
    starts=[]
    position=0
    for line in candidates:
        starts.append((position,len(line)))
        position+=len(line)
    words=(f'Proposal {i}, use first exact control? ', f'Use other original evidence in generated group {i}?')
    supports=({0,1},{13})
    q=tuple(Question(('str',f'{i}-{j}'),normalized_article(w),frozenset(supports[j]),'mapped_answer','literal_join')
            for j,w in enumerate(words))
    return Document('train',i,None,''.join(candidates),tuple(starts),candidates,q),words


def verify():
    combos=0
    for width in (6,10,17):
        supports=list(map(frozenset,combinations(range(width),2)))
        for a,b in combinations(supports,2):
            assert matchable(width,a,b)==choose_bruteforce(width,a,b)
            combos+=1
    for size in range(8):
        for m in range(size+1):
            for s in range(size+1):
                observations=[s-len(set(g)&set(range(s))) for g in combinations(range(size),m)]
                assert role_bounds(s,size,m)==[min(observations),max(observations)]
    native=[]
    texts={}
    for i in range(5):
        n,w=example(i)
        native.append(n)
        texts[('train',i)]=w
    n=native[0]
    pairs=zip(n.q,texts[('train',0)],strict=True)
    source_rows=[(q,t,0,i) for i,(q,t) in enumerate(pairs)]
    summary=one_inventory(n.context,n.coordinates,n.sentences,source_rows)
    assert summary[2][1]==3 and summary[3] and summary[4] and summary[5]==1
    groups=[[i] for i in range(5)]
    # Ranks before a position are conservatively proven mixed only if actually unused.
    # With a zero cutoff all five unclassified include exactly two mixed components.
    zero={r:'0'*64 for r in ('fit','tuning')}
    used={r:set() for r in zero}
    result=count(native,groups,texts,b'\0'*32,used,zero,3)
    assert result['unclassified_components_inside_full_mixed_components']==2
    assert result['held_free_untouched_capacity_intervals']=={
        'strict_component_count':[3,3],'canonical_strict_pair_has_matched_controls':[3,3],
        'any_strict_pair_has_matched_controls':[3,3]}
    assert not result['minimum_250_matched_capacity_certified']
    print(json.dumps({'study':'kam-e459-generated-only-exact-fixture-v1','bruteforce_negative_match_cases':combos,
                       'exhaustive_intervals_through_7_components':True,'train_pair_predicate_exact':True,
                       'native_or_model_opened':False},sort_keys=True))


if __name__=='__main__':
    verify()
