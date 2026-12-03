"""Independent Fraction and path-enumeration replay on generated causal masks."""

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import product
import json
import random


@dataclass(frozen=True)
class Layer:
    carry: tuple
    keys: tuple

    def without_key(self, source, destination):
        keep = tuple(tuple(k for k in readers if row != destination or k != source)
                     for row, readers in enumerate(self.keys))
        return Layer(self.carry, keep)

    def without_carry(self, at):
        return Layer(tuple(active and row != at for row, active in enumerate(self.carry)), self.keys)


def run(tape, start, initial, cell):
    history = [initial]
    for layer, mask in enumerate(tape, start=start):
        old = history[-1]
        history.append(tuple(cell(layer, dst, old[dst] if mask.carry[dst] else None,
                                  tuple((p, old[p]) for p in readers))
                             for dst, readers in enumerate(mask.keys)))
    return history


def uniform(_layer, _dst, own, keys):
    local = Q(0) if own is None else own
    return local + (sum(v for _, v in keys) / len(keys) if keys else 0)


def nonlinear(layer, row, own, keys):
    carry = 0 if own is None else own ** 2 + layer
    values = tuple((p + 1) * v for p, v in keys)
    kv = sum(values) - sum(x * y for x, y in zip(values, values[1:]))
    return carry + kv + row - len(keys)


def arc_mask(mask, source, destination):
    return ((source == destination and mask.carry[destination]) or source in mask.keys[destination])


def arc_value(mask, source, destination):
    readers = mask.keys[destination]
    return Q(int(source == destination and mask.carry[destination])) + (Q(1, len(readers)) if source in readers else 0)


def enumerate_paths(tape, n, source, sink):
    if not tape:
        return (Q(1),) if source == sink else ()
    weights = []
    for interior in product(range(n), repeat=len(tape) - 1):
        path = (source, *interior, sink)
        weight = Q(1)
        for layer, tail, head in zip(tape, path[:-1], path[1:], strict=True):
            if not arc_mask(layer, tail, head):
                break
            weight *= arc_value(layer, tail, head)
        else:
            weights.append(weight)
    return weights


def all_two_rows():
    for bits in product((False, True), repeat=5):
        yield Layer(bits[:2], (tuple(i for i in (0,) if bits[2]),
                              tuple(i for i, enabled in enumerate(bits[3:]) if enabled)))


def random_tape(rng, n, depth):
    return tuple(Layer(tuple(bool(rng.getrandbits(1)) for _ in range(n)),
                       tuple(tuple(p for p in range(dst + 1) if rng.random() < .42) for dst in range(n)))
                 for _ in range(depth))


def pulse(n, source):
    return tuple(Q(int(row == source)) for row in range(n))


def audit_tape(tape, n, stats):
    stats['layer_tapes'] += 1
    zero = (Q(0),) * n
    identity = tuple(Q(i - 2) for i in range(n))
    offset = 3
    ordinary = run(tape, offset, identity, nonlinear)
    assert all(x == zero for x in run(tape, offset, zero, uniform))
    for source in range(n):
        response = run(tape, offset, pulse(n, source), uniform)
        edited = tuple(v + int(row == source) for row, v in enumerate(identity))
        changed_run = run(tape, offset, edited, nonlinear)
        for depth in range(len(tape) + 1):
            for sink in range(n):
                weights = enumerate_paths(tape[:depth], n, source, sink)
                assert sum(weights) == response[depth][sink]
                assert bool(weights) == (response[depth][sink] > 0)
                assert not weights or source <= sink
                stats['exact_weighted_source_sink_checks'] += 1
                if not weights:
                    assert ordinary[depth][sink] == changed_run[depth][sink]
                    stats['nonlinear_off_path_equalities'] += 1
    for cut_at, layer in enumerate(tape):
        x = ordinary[cut_at]
        for dst in range(n):
            edits = (layer.without_carry(dst), *(layer.without_key(src, dst) for src in layer.keys[dst]))
            for edited in edits:
                assert all(not arc_mask(edited, tail, head) or arc_mask(layer, tail, head)
                           for tail, head in product(range(n), repeat=2))
                truncated = (edited, *tape[cut_at + 1:])
                observed = run(truncated, offset + cut_at, x, nonlinear)
                assert all(observed[1][row] == ordinary[cut_at + 1][row] for row in range(n) if row != dst)
                for sink in range(n):
                    stats['single_cut_locality_checks'] += 1
                    future = enumerate_paths(tape[cut_at + 1:], n, dst, sink)
                    if not future:
                        assert observed[-1][sink] == ordinary[-1][sink]
                        stats['blocked_cut_equalities'] += 1


def exact_witnesses():
    full = (Layer((True,) * 3, ((), (0,), ())), Layer((True,) * 3, ((), (), (0, 1))))
    after_direct_cut = (full[0], full[1].without_key(0, 2))
    after_both = (after_direct_cut[0], after_direct_cut[1].without_key(1, 2))
    x = pulse(3, 0)
    direct = tuple(run(tape, 0, x, uniform)[-1][2] for tape in (full, after_direct_cut, after_both))
    assert direct == (Q(1), Q(1), Q(0))
    assert len(enumerate_paths(full, 3, 0, 2)) == 2
    assert len(enumerate_paths(after_direct_cut, 3, 0, 2)) == 1
    assert not enumerate_paths(after_both, 3, 0, 2)

    renormalized = (Layer((True,) * 3, ((), (), (0, 1))),)
    row = tuple(run(tape, 0, x, uniform)[-1][2] for tape in
                (renormalized, (renormalized[0].without_key(1, 2),)))
    assert row == (Q(1, 2), Q(1))

    parallel = Layer((True,), ((0,),))
    self_values = tuple(run((m,), 0, (Q(1),), uniform)[-1][0] for m in
                        (parallel, parallel.without_carry(0), parallel.without_key(0, 0),
                         parallel.without_carry(0).without_key(0, 0)))
    assert self_values == (Q(2), Q(1), Q(1), Q(0))

    cancellation = (Layer((True,) * 4, ((), (0,), (0,), ())),
                    Layer((True,) * 4, ((), (), (), (1, 2))))

    def signed(layer, dst, own, keys):
        if layer == 1 and dst == 3:
            return (own or Q(0)) + sum(value if key == 1 else -value for key, value in keys)
        return uniform(layer, dst, own, keys)

    assert len(enumerate_paths(cancellation, 4, 0, 3)) == 2
    assert run(cancellation, 0, pulse(4, 0), uniform)[-1][3] == 1
    assert run(cancellation, 0, pulse(4, 0), signed)[-1][3] == 0
    assert run(cancellation, 0, (Q(0),) * 4, signed)[-1][3] == 0
    return {'relay_full_direct_cut_both_cut': list(map(str, direct)),
            'deleting_zero_influence_key_renormalizes': list(map(str, row)),
            'self_parallel_carry_then_read_then_both_removed': list(map(str, self_values)),
            'signed_two_path_cancellation': '0'}


def main():
    rng = random.Random(557041)
    stats = dict.fromkeys(('layer_tapes', 'exact_weighted_source_sink_checks', 'nonlinear_off_path_equalities',
                          'single_cut_locality_checks', 'blocked_cut_equalities'), 0)
    for tape in product(all_two_rows(), repeat=2):
        audit_tape(tape, 2, stats)
    for i in range(192):
        n = 3 + i % 2
        audit_tape(random_tape(rng, n, 1 + i % 4), n, stats)
    print(json.dumps({'exact_fraction': True, 'native_access': False, 'counts': stats,
                      'explicit_witnesses': exact_witnesses()}, sort_keys=True))


if __name__ == '__main__':
    main()
