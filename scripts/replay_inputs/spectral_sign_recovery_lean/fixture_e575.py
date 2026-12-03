"""Exact integer Gram checks and dated E567 starts represented as dyadics."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import json
import sys


E567_MANIFEST = '219cfe2c86e9ab4955e0e6f9cdc74f4c74599e599d6730cadc2051a2272ebdac'
E567_LOCAL = 'e593076b8ee3c7a5e5afb42add385d7713ab1484657930b86875ef172e99049b'


def transpose(matrix):
    return tuple(zip(*matrix, strict=True))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def multiply(a, b):
    return tuple(tuple(dot(row, col) for col in transpose(b)) for row in a)


def contents(matrix):
    return tuple(x for row in matrix for x in row)


def graph_cube_checks():
    rows = []
    edges = [(i, (i + offset) % 8) for i in range(8) for offset in range(4)]
    for bad_row, bad_col in edges:
        a = tuple(tuple(-1 if (i, j) == (bad_row, bad_col) else int((i, j) in edges)
                        for j in range(8)) for i in range(8))
        for bank, gram in (('left', multiply(a, transpose(a))), ('right', multiply(transpose(a), a))):
            value = min(contents(multiply(multiply(gram, gram), gram)))
            assert value == (88 if (bad_col - bad_row) % 8 in (0, 3) else 176)
            rows.append((bank, value))
    return {'single_error_positions': len(edges), 'left_right_cube_minimum': min(x[1] for x in rows),
            'strictly_positive_gram_cube_entries': len(rows) * 64}


def exact_start(source):
    manifest = (source / 'E567_STAGE.sha256').read_bytes()
    assert sha256(manifest).hexdigest() == E567_MANIFEST
    for line in manifest.decode().splitlines():
        digest, name = line.split('  ', 1)
        assert sha256((source / name).read_bytes()).hexdigest() == digest
    original = (source / 'generated-v1.safe.json').read_bytes()
    assert sha256(original).hexdigest() == E567_LOCAL
    parent = json.loads(original)
    sys.path.insert(0, str(source))
    old = import_module('noisy_e567')
    assert Path(old.__file__).resolve() == (source / 'noisy_e567.py').resolve()
    graphs, _ = old.geometry()
    starts, observed, truth = old.frozen_rows(graphs)
    assert old.digest_ordered(observed) == parent['observations_sha256']
    assert old.digest_ordered(starts) == parent['random_starts_sha256']
    matched_at, gauges = [], set()

    def correct(u, v, actual):
        computed = tuple((x > 0) - (x < 0) for x in u + v)
        products = {x * s for x, s in zip(computed, actual, strict=True)}
        return products in ({-1}, {1})

    edges = graphs['circulant']
    for seed, initial in starts.items():
        rationals = [float(x).as_integer_ratio() for x in initial[0]]
        denom = max(d for _, d in rationals)
        vector = tuple(num * (denom // d) for num, d in rationals)
        assert all(denom % d == 0 for _, d in rationals)
        for world, tape in enumerate(observed[seed, 'circulant', 'one_error']):
            dictionary = {edge: int(label) for edge, label in zip(edges, tape, strict=True)}
            m = tuple(tuple(dictionary.get((i, j), 0) for j in range(8)) for i in range(8))
            mt, u = transpose(m), vector
            g = multiply(m, mt)
            actual = tuple(map(int, truth[seed][world].ravel()))
            exact_flags = []
            for step in range(65):
                v = tuple(dot(row, u) for row in mt)
                exact_flags.append(correct(u, v, actual))
                if step < 64:
                    u = tuple(dot(row, u) for row in g)
            assert exact_flags[-1]
            gauges.add((1 if u[0] > 0 else -1) * actual[0])
            last_miss = max((k for k in range(65) if not exact_flags[k]), default=-1)
            matched_at.append(last_miss + 1)
    assert len(matched_at) == 48 and gauges == {-1, 1}
    return {'reused_generated_noisy_circulant_worlds': len(matched_at), 'all_factor_signs_at_64_up_to_joint_gauge': len(matched_at),
            'last_first_persistently_correct_saved_iteration': max(matched_at),
            'first_persistently_correct_saved_iteration': min(matched_at), 'recovered_both_possible_joint_gauges': True}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--e567-dir', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps({'generated_only': True, 'grams': graph_cube_checks(), 'starting_vectors': exact_start(a.e567_dir)},
                     sort_keys=True))


if __name__ == '__main__':
    main()
