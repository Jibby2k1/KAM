"""Three-donor prefix vote and optional residual correction in plain Python.

Rows must be presented in a fixed order within each host. Use disjoint donor
and query material. Supply only the visible token IDs to the lookup function.
"""
from collections import Counter
from math import exp, fsum, log
from random import Random

def build_bank(rows, ordered_hosts):
    """Each row is (host, visible_prefix_ids, next_token)."""
    rank = {h:j for j,h in enumerate(ordered_hosts)}
    if len(rank) != len(ordered_hosts):
        raise ValueError("Duplicate host")
    first = {}
    for host, prefix, target in rows:
        if len(prefix) >= 3:
            first.setdefault(tuple(prefix[-2:]),{}).setdefault(rank[host],target)
    return {key:tuple(by_host[i] for i in sorted(by_host)[:3])
            for key,by_host in first.items() if len(by_host)>=3}

def retrieve(bank, prefix):
    return bank.get(tuple(prefix[-2:]),()) if len(prefix)>=3 else ()

def forecast(p, labels, original_forecasts=None):
    """Return the adjusted forecast given p and the selected donor labels."""
    if not labels:
        return list(p)
    if len(labels)!=3 or any(y<0 or y>=len(p) for y in labels):
        raise ValueError("Expected three in-vocabulary labels")
    frequencies = Counter(labels)
    adjustment = [frequencies[i]/3 for i in range(len(p))]
    if original_forecasts is not None:
        if len(original_forecasts)!=3 or any(len(f)!=len(p) for f in original_forecasts):
            raise ValueError("Expected three predictions over the same vocabulary")
        adjustment = [d-fsum(f[i] for f in original_forecasts)/3 for i,d in enumerate(adjustment)]
    masses = [u*exp(d) for u,d in zip(p,adjustment)]
    total = fsum(masses)
    return [x/total for x in masses]

def vote_saving(p, labels, target):
    """Sparse after-the-fact log gain. The target is used only for scoring."""
    if not labels:
        return 0.
    c = Counter(labels)
    normalizer = 1 + fsum(p[k]*(exp(n/3)-1) for k,n in c.items())
    return c[target]/3 - log(normalizer)

def self_test():
    bank=build_bank([('x',(0,3,2),1),('x',(0,3,2),0),('y',(8,9,3,2),1),
                     ('z',(5,3,2),2),('w',(0,3,2),0)], ['z','x','y','w'])
    assert retrieve(bank,(8,3,2))==(2,1,1)
    assert not retrieve(bank,(3,2)) and not retrieve(bank,(9,2,3))
    rng=Random(61031)
    for _ in range(100):
        v=[rng.random() for i in range(5)]
        p=[z/fsum(v) for z in v]
        for ids in [(),(2,2,2),(3,1,3),(0,4,1)]:
            q=forecast(p,ids)
            assert abs(fsum(q)-1)<1e-14
            for i in range(5):
                assert abs(log(q[i]/p[i])-vote_saving(p,ids,i))<2e-14
    print("Lookup and 2,000 sparse log-score cases checked.")

if __name__=='__main__':
    self_test()
