"""Reconstruct point estimates from aggregate losses. Requires Python 3."""
import csv
import math
from pathlib import Path


def rows(name, count):
    with Path(__file__).with_name(name + '.csv').open() as f:
        data = list(csv.DictReader(f))
    assert len(data) == count
    return data


loss = {}
for r in rows('means', 192):
    x = float(r['NLL'])
    assert math.isclose(math.exp(x), float(r['PPL']))
    loss[r['panel'], r['axis'], r['arm']] = 1000*x
assert len(loss) == 192
for family, count in [('gates', 144), ('restore', 48)]:
    passed = []
    for r in rows(family, count):
        def score(k):
            return loss[r['panel'], r['axis'], k]

        def restore(k):
            return score(k+'t') - score(k)

        t = r['test']
        if family == 'restore':
            if t.startswith('difference'):
                value = restore('S'+t[-1]) - restore('R'+t[-1])
            else:
                value = restore(t)
                assert value > 0
                passed.append(int(r['sign']))
        elif t.startswith('depth'):
            a, b = {'SG': ('S{}', 'G'), 'RG': ('R{}', 'G'),
                    'SR': ('S{}', 'R{}'), 'off': ('S{}0', 'R{}0')}[t[6:]]
            value = sum(s*(score(a.format(i))-score(b.format(i)))
                        for i, s in [(1, 1), (2, -1)])
        else:
            a, b = t.split('-')
            value = score(a)-score(b)
        assert abs(value-float(r['mnat'])) < 1e-8, (t, value, r)
        if t in ('S1-R1', 'S2-R2', 'difference1', 'difference2') or t.startswith('depth'):
            assert int(r['sign']) == 0
    if family == 'restore':
        assert len(passed) == 32 and sum(passed) == 30

for r in rows('energy', 48):
    if r['arm'][0] in 'SR':
        assert float(r['probe_max_error']) <= 2e-6
        assert 0.9 <= float(r['held_min']) <= float(r['held_max']) <= 1.1
print('Checked 192 perplexities, 192 contrasts and response bounds.')
