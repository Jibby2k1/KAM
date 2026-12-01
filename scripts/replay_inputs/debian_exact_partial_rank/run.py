"""Check a tie-safe partial score ranking against stable full sorting."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np


def partial_stable_descending(scores, count):
    size = len(scores)
    if not 0 <= count <= size:
        raise ValueError('count must be within the score vector')
    if count == 0:
        return np.empty(0, dtype=np.intp)
    if count == size:
        return np.argsort(-scores, kind='stable')
    cutoff = np.partition(scores, size - count)[size - count]
    above = np.flatnonzero(scores > cutoff)
    needed = count - len(above)
    equal = np.flatnonzero(scores == cutoff)[:needed]
    selected = np.concatenate((above, equal))
    return selected[np.lexsort((selected, -scores[selected]))]


def reference(scores, count):
    return np.argsort(-scores, kind='stable')[:count]


def naive(scores, count):
    if count == 0:
        return np.empty(0, dtype=np.intp)
    selected = np.argpartition(-scores, count - 1)[:count]
    return selected[np.lexsort((selected, -scores[selected]))]


def score_fuse(first, second):
    points = 1 / (60 + np.arange(1, len(first) + 1, dtype=np.float64))
    scores = np.empty(len(points), dtype=np.float64)
    scores[first] = points
    scores[second] += points
    return scores


def fixture(rng):
    failures, tests = 0, 0
    panels = [np.empty(0, dtype=np.float32), np.array([1., -0., 0., 0., 1., -1.], dtype=np.float32)]
    for size in (1, 3, 11, 60, 127, 128, 129, 256, 1024, 37197, 100000):
        for dtype in (np.float32, np.float64):
            for _ in range(3):
                dense = rng.normal(size=size).astype(dtype)
                panels.extend((dense, dense.round(2), np.zeros(size, dtype=dtype),
                               rng.integers(-2, 3, size=size).astype(dtype)))
    for row in panels:
        for cap in sorted({0, min(len(row), 1), min(len(row), 4), min(len(row), 32), min(len(row), 128),
                           len(row) // 2, len(row)}):
            target = reference(row, cap)
            assert np.array_equal(partial_stable_descending(row, cap), target)
            failures += not np.array_equal(naive(row, cap), target)
            tests += 1
    return tests, failures


def timing(functions, rng, repeats=12):
    receipts = {name: [] for name in functions}
    result = functions['reference']()
    assert np.array_equal(functions['partial'](), result)
    for name in functions:
        functions[name]()
    for _ in range(repeats):
        for name in rng.permutation(tuple(functions)):
            started = perf_counter_ns()
            functions[name]()
            receipts[name].append((perf_counter_ns() - started) / 1000)
    clocks = {name: median(values) for name, values in receipts.items()}
    paired = [(base - new) / base for base, new in zip(receipts['reference'], receipts['partial'], strict=True)]
    return {'wall_microseconds': receipts, 'median_wall_microseconds': clocks,
            'median_paired_fractional_savings': median(paired)}


def main(out):
    root = Path(__file__).resolve().parent
    lock = json.loads((root / 'lock.json').read_bytes())
    for name, fingerprint in lock['source'].items():
        assert sha256((root / name).read_bytes()).hexdigest() == fingerprint
    rng = np.random.default_rng(59281413)
    checked, failures = fixture(rng)
    cells = {}
    for size in (37197, 100000):
        trials = 32
        # Equal scores mimic repeated content across candidate addresses or quantized scores.
        dense = rng.normal(size=(trials, size)).astype(np.float32)
        dense.round(decimals=3, out=dense)
        first = np.stack([rng.permutation(size) for _ in range(trials)])
        second = np.argsort(-dense, axis=1, kind='stable')
        scores = np.stack([score_fuse(a, b) for a, b in zip(first, second, strict=True)])
        cell = {}
        for kind in ('dense_select', 'fused_select', 'fused_complete'):
            def benchmark_method(operation, k=kind):
                if k == 'fused_complete':
                    return np.stack([operation(score_fuse(a, b), 128) for a, b in zip(first, second, strict=True)])
                matrix = dense if k == 'dense_select' else scores
                return np.stack([operation(row, 128) for row in matrix])
            cell[kind] = timing({'reference': lambda: benchmark_method(reference),
                                 'partial': lambda: benchmark_method(partial_stable_descending)}, rng)
        cells[size] = cell
    passed = all(cell[key]['median_paired_fractional_savings'] >= floor
                 for cell in cells.values()
                 for key, floor in (('dense_select', .15), ('fused_select', .15), ('fused_complete', .03)))
    result = {'protocol': lock['protocol'], 'source_lock_sha256': sha256((root/'lock.json').read_bytes()).hexdigest(),
              'test_rank_rows': checked, 'unstable_naive_reference_mismatches': failures, 'partial_order_mismatches': 0,
              'timings': cells, 'timing_gate': passed, 'source_is_generated_only': True, 'numpy': np.__version__}
    with out.open('x', encoding='utf-8') as file:
        json.dump(result, file, indent=2, sort_keys=True)
        file.write('\n')
    print(json.dumps({str(n): {key: value['median_paired_fractional_savings'] for key, value in cell.items()}
                      for n, cell in cells.items()}))
    print(checked, failures, passed)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    main(parser.parse_args().output)
