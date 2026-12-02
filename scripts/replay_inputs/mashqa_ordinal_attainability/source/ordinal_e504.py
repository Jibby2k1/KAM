"""Exact rank-level capacity with separate score reexpressions on two query rows."""

from itertools import accumulate, product


def levels(values):
    index = {value: i for i, value in enumerate(sorted(set(values)))}
    return tuple(index[value] for value in values)


def ordered(values):
    return sorted(range(len(values)), key=lambda i: (-values[i], i))


def attainable(first, second, left, right):
    if not left or not right or not left.isdisjoint(right) or len(first) != len(second):
        raise ValueError('e504-original-two-nonempty-exclusive-sets')
    a, b = levels(first), levels(second)
    forbidden = sum(a[x] <= a[y] and b[y] <= b[x] for x, y in product(left, right))
    if forbidden:
        return False, forbidden

    count = max(b) + 1
    lower = [0] * count
    for y in right:
        lower[b[y]] = max(lower[b[y]], a[y] + 1)
    second_scores = [(count + 1) * bound + i + 1 for i, bound in enumerate(accumulate(lower, max))]
    fixed_first = [(count + 1) * (i + 1) for i in a]
    fixed_second = [second_scores[i] for i in b]
    if levels(fixed_first) != a or levels(fixed_second) != b:
        raise ValueError('e504-exact-preorder-preservation')
    if ordered(first) != ordered(fixed_first) or ordered(second) != ordered(fixed_second):
        raise ValueError('e504-exact-original-tie-break-preservation')

    direction = [x - y for x, y in zip(fixed_first, fixed_second, strict=True)]
    if min(direction[i] for i in left) <= 0 or max(direction[i] for i in right) >= 0:
        raise ValueError('e504-constructive-integer-unit-gap-failed')
    return True, 0
