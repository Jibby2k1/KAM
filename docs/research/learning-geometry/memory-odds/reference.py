"""Standalone probability correction. Run with Python 3 for the identity check."""
from math import exp, log1p, isclose
from collections import Counter

def mix(p, prefix, t=1., g=1.):
    """Use a visible prefix ending at the current symbol, before the target."""
    assert all(x > 0 for x in p) and isclose(sum(p), 1.) and t >= 0
    counts = Counter(prefix[j+1] for j in range(1, len(prefix)-1)
                     if prefix[j-1:j+1] == prefix[-2:])
    if not counts:
        return list(p)
    total = sum(counts.values())
    masses = [x * exp(log1p(t * counts[i] / total / x**g))
              for i, x in enumerate(p)]
    return [m / sum(masses) for m in masses]

if __name__ == "__main__":
    p = [.01, .69, .3]
    # Previous occurrences of (1, 2) were followed by 0 and 1.
    result = mix(p, [1,2,0,1,2,1,1,2])
    assert all(isclose(a,b) for a,b in zip(result, [.255,.595,.15]))
    assert mix(p,[2,1]) == p
    print(result)
