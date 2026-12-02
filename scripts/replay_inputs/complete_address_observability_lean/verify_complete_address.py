"""Generated exhaustive comparison of partial maps and finite decoder optima."""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import combinations, product
import json


def compat(left, right):
    return all(x!=y or a==b for x,a in left for y,b in right)


def admissible(families, selected):
    return all(compat(families[i],families[i]) for i in selected) and all(
        compat(families[i],families[j]) for i,j in combinations(selected,2))


def compile_selected(families, selected, default):
    table={}
    for i in selected:
        for observable,address in families[i]:
            if observable in table and table[observable]!=address:
                return None
            table[observable]=address
    return lambda x:table.get(x,default)


def controls(families, decoder, weight):
    all_rows=[(observable,address) for panel in families for observable,address in panel]
    complete=[i for i,panel in enumerate(families)
              if all(decoder(observable)==address for observable,address in panel)]
    count=sum(decoder(observable)==address for observable,address in all_rows)
    assert len(families)-len(complete)<=len(all_rows)-count
    return len(complete),sum((weight[i] for i in complete),Q(0)),count


def brute_decoders(families):
    features=sorted({x for panel in families for x,_ in panel})
    return [lambda x,tab=dict(zip(features,address)):tab.get(x,0)
            for address in product((0,1),repeat=len(features))]


def exhaustive_panels():
    rows=list(product((0,1),repeat=2))
    possible=list(product(rows,repeat=2))
    # Cover vacuous and unequal-view scope separately.
    unknown_obs=-1
    panels=product(possible,repeat=3)
    subsets=[s for k in range(4) for s in combinations(range(3),k)]
    admitted=0
    checked=0
    objective_disagrees=0
    class_maxima_welded=0
    for families in panels:
        weight=(Q(0),Q(1,3),Q(5,7))
        brute=[controls(families,dec,weight) for dec in brute_decoders(families)]
        count=max(v[0] for v in brute)
        wmax=max(v[1] for v in brute)
        rmax=max(v[2] for v in brute)
        chosen=[]
        for s in subsets:
            good=admissible(families,s)
            compiled=compile_selected(families,s,default=1)
            assert good==(compiled is not None)
            if good:
                chosen.append((len(s),sum((weight[i] for i in s),Q(0))))
                assert all(compiled(x)==a for i in s for x,a in families[i])
                assert compiled(unknown_obs)==1
                admitted+=1
        assert max(k for k,_ in chosen)==count and max(s for _,s in chosen)==wmax
        freq=defaultdict(Counter)
        for panel in families:
            for x,a in panel:
                freq[x][a]+=1
        assert rmax==sum(max(v.values()) for v in freq.values())
        if max(v[0] for v in brute if v[2]==rmax)<count:
            objective_disagrees+=1
        group_ids=[0,0,1]
        tagged=[tuple(((group,x),a) for x,a in panel) for group,panel in zip(group_ids,families)]
        local_sum=Q(0)
        for g in (0,1):
            ix=[j for j,i in enumerate(group_ids) if i==g]
            cluster=[tagged[i] for i in ix]
            local_sum+=max(controls(cluster,dec,[weight[i] for i in ix])[1]
                           for dec in brute_decoders(cluster))
        assert max(controls(tagged,dec,weight)[1] for dec in brute_decoders(tagged))==local_sum
        class_maxima_welded+=1
        checked+=1
    return {"ordered_three_family_panels":checked,"admitted_subsets":admitted,
            "two_distinct_observable_classes_simultaneous_weighted_maxima":class_maxima_welded,
            "row_objective_strictly_preferred_lower_family_count_panels":objective_disagrees}


def finite_examples():
    r=999
    all_families=[[(0,1)]*r+[(0,0)] for _ in range(12)]
    rare=controls(all_families,lambda _:1,[Q(1)]*12)
    assert rare[0]==0 and Q(rare[2],12*(r+1))==Q(999,1000)
    assert not any(controls(all_families,dec,[Q(1)]*12)[0] for dec in brute_decoders(all_families))
    many=[([(False,f)]+[(True,0)]*r) for f in range(100)]
    assert all(compile_selected(many,[i],0) is not None for i in range(len(many)))
    assert all(not compat(a,b) for a,b in combinations(many,2))
    common=controls(many,lambda _:0,[Q(1)]*100)
    assert Q(common[0],100)==Q(1,100) and Q(common[2],100*(r+1))==Q(99_901,100_000)
    # Repeated demand favors a single long family at row level.
    reversed_optimum=[[(0,1)]*9,[(0,0)],[(0,0)]]
    assert all(compat(p,p) for p in reversed_optimum)
    assert controls(reversed_optimum,lambda _:1,[Q(1)]*3)==(1,1,9)
    assert controls(reversed_optimum,lambda _:0,[Q(1)]*3)==(2,2,2)
    # Negative weight breaks equality even with compatible one-row families.
    negative=[[(0,1)],[(0,1)]]
    assert admissible(negative,[0]) and max(controls(negative,d,[Q(1),Q(-2)])[1]
                                            for d in brute_decoders(negative))==0
    varied=[[],[(0,1)],[(0,0),(1,1),(1,1)]]
    assert admissible(varied,[0,2]) and not admissible(varied,[1,2])
    assert controls(varied,compile_selected(varied,[0,2],0),[Q(1)]*3)==(2,2,3)
    return {
        "rare_contradiction_complete_fraction":"0", "rare_contradiction_row_accuracy":"999/1000",
        "shared_conflict_complete_fraction":"1/100","shared_conflict_row_accuracy":"99901/100000",
        "row_optimizer_and_complete_optimizer_differ":True,
        "nonnegative_weight_premise_needed":True,
        "empty_and_unequal_view_sets_match_contract":True,
    }


if __name__=="__main__":
    print(json.dumps({"independent_generated_exhaustive":exhaustive_panels(),
                      "separate_exact_examples":finite_examples(),
                      "uses_model_or_source_assets":False},sort_keys=True,indent=2))
