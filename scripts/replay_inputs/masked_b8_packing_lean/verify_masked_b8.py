"""Independent exact count and constructive schedule tests for masked B8 packing."""

from collections import deque
from itertools import product
import json
from random import Random


def theorem_formula(full, short):
    return max((full+short+7)//8, (full+6)//7)


def fill(full, short, batches):
    # Operational sequence independent of the prefix-difference implementation in Lean.
    f = [0] * batches
    remaining = full
    for i in range(batches):
        f[i] = min(7,remaining)
        remaining -= f[i]
    assert remaining == 0
    s = [0] * batches
    remaining = short
    for i in range(batches):
        s[i] = min(8-f[i],remaining)
        remaining -= s[i]
    assert remaining == 0
    d = [8-f_i-s_i for f_i,s_i in zip(f,s)]
    return list(zip(f,s,d))


def brute_oracle(limit):
    # BFS over every nonempty legal single-batch composition.
    options = [(f,s) for f in range(8) for s in range(9-f) if f+s>0]
    minima = {(0,0):0}
    queue = deque([(0,0)])
    while queue:
        f,s = queue.popleft()
        for a,b in options:
            key = f+a,s+b
            if max(key)<=limit and key not in minima:
                minima[key] = minima[f,s]+1
                queue.append(key)
    return minima


def verify(full, short):
    b = theorem_formula(full,short)
    plan = fill(full,short,b)
    assert sum(f for f,_,_ in plan)==full and sum(s for _,s,_ in plan)==short
    for f,s,d in plan:
        assert f <= 7 and f+s > 0 and 0 <= d
        assert f+s+d==8 and s+d>=1
    if b:
        assert full>7*(b-1) or full+short>8*(b-1)
    else:
        assert not (full or short)
    return sum(d for _,_,d in plan)


def main():
    maximum = 44
    minima = brute_oracle(maximum)
    assert len(minima)==(maximum+1)**2
    for (f,s), true_b in minima.items():
        assert theorem_formula(f,s)==true_b
    panel = 0
    for f,s in product(range(129),repeat=2):
        verify(f,s)
        panel+=1
    seed = Random(407119)
    for _ in range(512):
        verify(seed.randrange(2049),seed.randrange(2049))
        panel+=1
    cases = [(0,0),(0,8),(7,1),(8,0),(16,0),(56,0),(56,8)]
    results = [{"full":f,"short":s,"batches":theorem_formula(f,s),"short_dummies":verify(f,s)}
               for f,s in cases]
    print(json.dumps({"generated_only":True,"bfs_exact_small_minima":len(minima),
                      "constructive_panels":panel,"all_constructed_minimal_batches_contain_real_row":True,
                      "edge_cases":results},sort_keys=True,indent=2))


if __name__=="__main__":
    main()
