"""Generated only. Independent ordered partitions and exact rational score crossings."""
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, product
from json import dumps


def feasible_interval(rows):
    lower = [(F(0),False)]
    upper = [(F(1),False)]
    for intercept,slope,strict in rows:
        if slope==0:
            if intercept<0 or (intercept==0 and strict):
                return None
        elif slope>0:
            lower.append((-F(intercept,slope),strict))
        else:
            upper.append((-F(intercept,slope),strict))
    lo=max(t for t,b in lower)
    hi=min(t for t,b in upper)
    l_open=any(t==lo and b for t,b in lower)
    u_open=any(t==hi and b for t,b in upper)
    return (lo,hi,l_open,u_open) if lo<hi or (lo==hi and not l_open and not u_open) else None


def inside(x, interval):
    if interval is None:
        return False
    lo,hi,l_open,u_open=interval
    return (x>lo or (not l_open and x==lo)) and (x<hi or (not u_open and x==hi))


def direct(rows,x):
    return 0<=x<=1 and all((a+b*x>0 if strict else a+b*x>=0) for a,b,strict in rows)


def all_cells(roots):
    boundaries=sorted(set(roots)|{F(0),F(1)})
    probes=sorted(set(boundaries)|{(a+b)/2 for a,b in zip(boundaries[:-1],boundaries[1:])})
    return boundaries,probes


def validate_solver():
    primitives=list(product((-2,-1,0,1,2),(-2,0,2),(False,True)))
    n=0
    singleton=empty=0
    for depth in (0,1,2,3):
        for rows in combinations_with_replacement(primitives,depth):
            n+=1
            claimed=feasible_interval(rows)
            roots={r for a,b,_ in rows if b and 0<=(r:=-F(a,b))<=1}
            boundaries,probes=all_cells(roots)
            assert all(inside(x,claimed)==direct(rows,x) for x in probes)
            observed=[x for x in probes if direct(rows,x)]
            assert bool(observed)==(claimed is not None)
            empty+=not observed
            singleton+=bool(observed) and claimed[0]==claimed[1]
    return {'affine_rosters':n,'empty_rosters':empty,'nonempty_singletons':singleton}


def crossing_roots(stock,common):
    for s in stock:
        for a,b in combinations(range(len(common)),2):
            slope=common[b]-common[a]
            if slope and 0<=(x:=-F(s[a]-s[b],slope))<=1:
                yield x


def ranked(stock,common,alpha):
    return tuple(sorted(range(len(common)),key=lambda k:(-stock[k]+alpha*common[k],k)))


def case(stock,common,gold,k,dose,exclusive=None):
    cut=tuple(frozenset(ranked(s,common,dose)[:k]) for s in stock)
    complete=all(t<=c for t,c in zip(gold,cut))
    strict=exclusive is None or all(stock[0][a]-stock[0][b]+dose*(common[b]-common[a])>0 and
                   stock[1][b]-stock[1][a]+dose*(common[a]-common[b])>0
                   for a,b in product(*exclusive))
    return cut,bool(complete),bool(strict)


def preservation_margins(stock,common,k):
    invariants=[]
    for field in stock:
        selected=ranked(field,common,F(0))[:k]
        lost=set(range(len(field)))-set(selected)
        invariants.extend((field[a]-field[b],common[b]-common[a],a>b) for a,b in product(selected,lost))
    return invariants


def example():
    s=((80,-20,0,0,0,0,120),(40,20,0,0,0,0,120))
    c=(60,0,0,0,0,0,120)
    gold=tuple(map(frozenset,((0,6),(1,6))))
    exclusive=tuple(map(frozenset,((0,),(1,))))
    both_margins=[(s[0][0]-s[0][1],c[1]-c[0],True),(s[1][1]-s[1][0],c[0]-c[1],True)]
    orig=case(s,c,gold,5,F(0),exclusive)[0]
    limits=feasible_interval(preservation_margins(s,c,5)+both_margins)
    assert limits==(F(1,3),F(2,3),True,False)
    boundaries,probes=all_cells(crossing_roots(s,c))
    for x in probes:
        current,complete,strict=case(s,c,gold,5,x,exclusive)
        assert (strict and current==orig)==inside(x,limits)
        assert (strict and complete)==(F(1,3)<x<1)
    out=[]
    for x in (F(0),F(1,3),F(1,2),F(2,3),F(3,4),F(1)):
        current,complete,strict=case(s,c,gold,5,x,exclusive)
        out.append({'alpha':str(x),'strict':strict,'both_complete_at_five':complete,
                    'both_original_top_five_sets_preserved':current==orig})
    # Alternative complete shortlist patterns can leave a disconnected feasible set.
    s=((0,F(-1,4),F(3,4)),)
    c=(0,-1,1)
    gold=(frozenset({0}),)
    limits2,probes2=all_cells(crossing_roots(s,c))
    assert all(case(s,c,gold,2,x)[1]==(x<=F(1,4) or x>=F(3,4)) for x in probes2)
    return {'full_arrangement_crossings':list(map(str,boundaries)), 'sample':out,
            'strict_and_fixed_shortlist_throughout':'(1/3,2/3]',
            'strict_and_evidence_complete_throughout':'(1/3,1)',
            'alternative_complete_sets_can_disconnect':'[0,1/4] union [3/4,1]'}


def main():
    print(dumps({'study':'kam-e477-exact-generated-center-dose-intervals-v1',
        'all_finite_intersection_fixture':validate_solver(),'example':example(),
        'native_scores_or_sources_opened':False},sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
