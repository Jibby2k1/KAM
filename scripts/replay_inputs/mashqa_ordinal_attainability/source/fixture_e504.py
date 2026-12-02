"""Enumerate generated preorders and independently verify with a graph oracle."""

from itertools import product
import json

from ordinal_e504 import attainable


def acyclic(first, second, left, right):
    edges = set()
    for side, scores in enumerate((first, second)):
        states = sorted(set(scores))
        for a, b in zip(states[:-1], states[1:], strict=True):
            edges.add(((side, a), (side, b)))
    edges.update(((1, second[i]), (0, first[i])) for i in left)
    edges.update(((0, first[i]), (1, second[i])) for i in right)
    nodes = {(side, v) for side, scores in enumerate((first, second)) for v in scores}
    while nodes:
        freed = nodes - {stop for start, stop in edges}
        if not freed:
            return False
        nodes -= freed
        edges = {(start, stop) for start, stop in edges if start not in freed}
    return True


def main():
    counter = {'generated_only': True, 'finite_rosters': 0, 'acyclic': 0, 'forbidden': 0}
    left, right = {0, 1}, {2, 3}
    for row in product(range(3), repeat=8):
        a, b = row[:4], row[4:]
        expected = acyclic(a, b, left, right)
        accepted, obstruction = attainable(a, b, left, right)
        assert accepted == expected and bool(obstruction) != accepted
        counter['finite_rosters'] += 1
        counter['acyclic' if accepted else 'forbidden'] += 1
    assert attainable((1, -2, 0), (2, -1, 0), {0, 1}, {2}) == (True, 0)
    assert attainable((1, 1), (0, 0), {0}, {1}) == (False, 1)
    assert attainable((1, 1, 4), (3, 8, 7), {0}, {1}) == (True, 0)
    print(json.dumps(counter, sort_keys=True))


if __name__ == '__main__':
    main()
