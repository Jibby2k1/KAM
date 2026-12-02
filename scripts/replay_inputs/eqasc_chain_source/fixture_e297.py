"""Independent generated cases for the geometry and group census."""
from itertools import combinations, product
from audit_e297 import Question, canon, candidates, evaluate_pairs, key, partition, profile, shared_slot


def compare_geometry():
    atoms = ('A word', 'B word', 'Same atom', 'SAME ATOM', 'Two  words', 'One')
    chains = tuple(product(atoms, repeat=2))
    checked = 0
    for left, right in product(chains, repeat=2):
        left_id, right_id = [tuple(map(canon, chain)) for chain in (left, right)]
        common = [(i,j) for i,j in product(range(2), repeat=2) if left_id[i] == right_id[j]]
        expected = None
        if len(common) == 1 and left_id[0] != left_id[1] and right_id[0] != right_id[1]:
            a,b = common[0]
            if a == b and left[a] == right[b]:
                expected = a
        assert shared_slot(left, right) == expected
        checked += 1
    return checked


def groups_as_sets(source, subset=None):
    active = {i:{i} for i in range(len(source))}
    for i,j in combinations(range(len(source)),2):
        qi,qj=source[i],source[j]
        fi,fj = ((qi.all_facts,qj.all_facts) if subset is None else (subset.get(i, ()), subset.get(j, ())))
        if qi.qid==qj.qid or canon(qi.stem)==canon(qj.stem) or set(map(canon, fi)) & set(map(canon, fj)):
            merged=active[i]|active[j]
            for k in merged:
                active[k]=merged
    return {frozenset(v) for v in active.values()}


def check():
    first = Question('0','First?','answer',frozenset(['same one','red one','blue one','noise']),
        ((('same one','red one'),'yes'),(('same one','blue one'),'no'),(('same one','answer one'),'no'),
         (('same one','wildly longer line'),'no'),(('SAME ONE','quiet one'),'no'),(('same one','sad fact'),'?'),
         (('same one','longer choice'),'yes'),(('same one','longer choice'),'no')))
    bridge = Question('1','Middle?','answer',frozenset(['Noise!', 'join']),( ))
    last = Question('2','Other?','answer',frozenset(['JOIN', 'away all', 'ends one', 'ends two']),
        ((('ends one','away all'),'yes'),(('ends two','away all'),'no')))
    distinct = Question('3','Distinct?','answer',frozenset(['fresh item','aa fact','bb fact']),
        ((('fresh item','aa fact'),'yes'),(('fresh item','bb fact'),'no')))
    source = [first,bridge,last,distinct]
    registered = partition(source)
    got = {frozenset(j for j in range(len(source)) if registered[j]==head) for head in set(registered)}
    assert got == groups_as_sets(source) == {frozenset({0,1,2}),frozenset({3})}
    pairs, filters = candidates(source, lambda x: len(x.split()))
    assert len(pairs['strict'])==3 and len(pairs['release_sensitivity'])==5
    assert filters['excluded_conflicting_normalized_chain_groups']==1
    assert filters['strict_replaced_slot_answer_phrase_asymmetries']==1
    report=profile(source,lambda x:len(x.split()),{'ancestor':(set(),{key('noise')})})
    strict=report['panels']['strict']
    assert strict['conservative_before_prior_exclusions']['components']==2
    assert strict['conservative_after_prior_exclusions']['components']==1
    assert strict['pair_only_after_prior_exclusions']['components']==3
    assert report['primary_source_gate'] is False
    synthetic_bank=[(i,i%2,set()) for i in range(24)]
    split=evaluate_pairs(synthetic_bank,list(range(24)),set())
    assert split['components']==24 and split['six_per_slot_simultaneously']
    reuse=evaluate_pairs(synthetic_bank,[0]*24,set())
    assert reuse['components']==1 and not reuse['six_per_slot_simultaneously']
    return {'geometry_checks':compare_geometry(),'component_checks':6,'pair_checks':6,'passed':True}


if __name__ == '__main__':
    import json
    print(json.dumps(check(),sort_keys=True))
