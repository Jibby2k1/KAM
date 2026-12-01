"""Generated exact rational witness for padded/compacted fixed-mask sequences."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import json
from random import Random


@dataclass(frozen=True)
class Row:
    position: int
    state: Fraction


def eligibility(query, key, layer):
    return key <= query and (query == key or (query + 2 * key + layer) % (layer + 3) != 0)


def update(row, keys, layer):
    # Integer powers of two are unnormalized softmax weights for scores k log 2.
    weights = [1 << ((row.position - v.position + row.state.numerator +
                      v.state.numerator + index + layer) % 4) for index, v in enumerate(keys)]
    attention = (sum((w * v.state for w, v in zip(weights, keys)), Fraction()) / sum(weights)
                 if weights else Fraction())
    pointwise = Fraction(row.state.numerator % 5 + row.position % 3, 11)
    return Row(row.position, row.state + attention + pointwise)


def full_layer(padded, visible, depth):
    rows = []
    audit = {}
    for row in padded:
        if row is None:
            rows.append(None)
            continue
        keys = tuple(v for v in padded if v is not None and v.position in visible and
                     eligibility(row.position, v.position, depth))
        audit[row.position] = keys
        rows.append(update(row, keys, depth))
    return rows, audit


def compact_layer(rows, depth):
    result, audit = [], {}
    for i, row in enumerate(rows):
        # A physical prefix implementation on the already ordered compact carrier.
        keys = tuple(v for v in rows[:i + 1] if eligibility(row.position, v.position, depth))
        audit[row.position] = keys
        result.append(update(row, keys, depth))
    return result, audit


def preserve(padded, visible):
    return [r for r in padded if r is not None and r.position in visible]


def make_case(rng, limit):
    contexts = rng.randint(35, limit - 4)
    targets = rng.randint(1, 4)
    length = contexts + targets - 1
    first = rng.randint(0, 40)
    real_tags = sorted(rng.sample(range(first, first + 2 * length), length))
    rows = [Row(p, Fraction(rng.randint(-20, 20), rng.randint(1, 5))) for p in real_tags]
    assert len(real_tags) == len({r.position for r in rows})
    left = [None] * (limit - length)
    last = frozenset(r.position for r in rows[contexts - 32:])
    n_extra = min(contexts - 32, rng.randint(1, 2))
    but_pair = rng.sample(range(contexts - 32), n_extra)
    added_keys = frozenset(rows[i].position for i in but_pair)
    assert last.isdisjoint(added_keys) and len(added_keys) == n_extra
    scored = set(real_tags[contexts - 1:])
    assert len(scored) == targets and scored <= last
    return left + rows, last, added_keys, scored


def exercise():
    rng = Random(604417)
    totals = Counter()
    for width, batch_size in [(48, 2), (64, 3), (80, 4), (96, 5), (112, 6)]:
        for _ in range(batch_size):
            padded, local, added, scored = make_case(rng, width)
            totals['ragged_cases'] += 1
            totals['left_padding_slots'] += sum(x is None for x in padded)
            totals['scored_predecessor_rows'] += len(scored)
            totals['all_addback_slots'] += len(added)
            for keep in (frozenset(), local, local | added,
                         frozenset(x.position for x in padded if x is not None)):
                totals['matched_fixed_mask_runs'] += 1
                full = list(padded)
                compact = preserve(full, keep)
                initial_ids = [r.position for r in compact]
                assert initial_ids == sorted(keep)
                for layer in range(4):
                    full, full_keys = full_layer(full, keep, layer)
                    compact, compact_keys = compact_layer(compact, layer)
                    assert preserve(full, keep) == compact
                    assert [r.position for r in compact] == initial_ids
                    assert all(full_keys[i] == compact_keys[i] for i in keep)
                    totals['matched_layer_pairs'] += 1
                    totals['ordered_visible_predecessor_lists_checked'] += len(keep)
                    if keep:
                        by_position = {r.position: r.state for r in compact}
                        full_by_position = {r.position: r.state for r in full if r is not None}
                        assert [by_position[i] for i in sorted(scored)] == [full_by_position[i] for i in sorted(scored)]
                        totals['matched_scored_position_readout_checks'] += len(scored)
                    else:
                        assert compact == []
                        totals['empty_compacted_layer_checks'] += 1
            # A naturally different readout rule shows the absolute-position premise is material.
            first_last = preserve(padded, local | added)
            renumbered = [Row(i, x.state) for i, x in enumerate(first_last)]
            old_gap = first_last[-1].position - first_last[0].position
            renumbered_gap = renumbered[-1].position - renumbered[0].position
            if old_gap != renumbered_gap:
                totals['renumbered_relative_lag_mismatches'] += 1
    assert totals['matched_fixed_mask_runs'] == totals['ragged_cases'] * 4 == 80
    assert totals['matched_layer_pairs'] == 320 and totals['empty_compacted_layer_checks'] == 80
    assert totals['renumbered_relative_lag_mismatches'] == totals['ragged_cases'] == 20
    return {
        **totals, 'generated_rng_seed': 604417, 'arithmetic': 'Python Fraction, weights 2**integer',
        'position_rule': 'original tags with positive gaps, left padding stripped, varying per-layer eligibility',
        'native_model_or_corpus_inputs': 0, 'hpg_jobs': 0,
    }


if __name__ == '__main__':
    print(json.dumps(exercise(), sort_keys=True, indent=2, allow_nan=False))
