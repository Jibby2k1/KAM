"""Independent exhaustive finite-grid and binary32 encoding fixtures for E065."""

from itertools import product
import json
import random
import struct

POS_ZERO = 0x00000000
NEG_ZERO = 0x80000000
SIGN = 0x80000000
MAGNITUDE = 0x7FFFFFFF
EXPONENT = 0x7F800000
FRACTION = 0x007FFFFF
LEAST = 0x00000001
NEG_LEAST = 0x80000001
LARGEST = 0x7F7FFFFF


def toy_add(accumulator, contribution):
    if accumulator is None:
        return None
    if accumulator == "-0" and contribution == "-0":
        return "-0"
    kept = (-4, -2, -1, 0, 1, 2, 4)
    total = int(accumulator) + int(contribution)
    if abs(total) > 4:
        return None
    return min(kept, key=lambda candidate: (abs(candidate - total), candidate & 1, candidate))


def fold(sequence, combine, initial):
    state = initial
    for event in sequence:
        state = combine(state, event)
    return state


def exhaustive_toy():
    alphabet = (-4, -2, -1, "-0", 0, 1, 2, 4)
    starts = (None, -4, -2, -1, 0, 1, 2, 4)
    count = 0
    overflow = 0
    for length in range(6):
        for seq in product(alphabet, repeat=length):
            filtered = tuple(word for word in seq if int(word) != 0)
            for initial in starts:
                exact = fold(seq, toy_add, initial)
                assert exact == fold(filtered, toy_add, initial)
                assert exact != "-0"
                count += 1
                overflow += exact is None and initial is not None
    assert fold([0], toy_add, "-0") != fold([], toy_add, "-0")
    return {
        "distinct_input_sequences_up_to_length_five": sum(len(alphabet) ** i for i in range(6)),
        "ordered_fold_comparisons": count,
        "failed_finite_traces_compared": overflow,
        "negative_zero_start_counterexample": True,
    }


def decode_units(bits):
    exponent = (bits & EXPONENT) >> 23
    fraction = bits & FRACTION
    if exponent == 255:
        raise ValueError("nonfinite input outside the fixture domain")
    magnitude = fraction if exponent == 0 else (fraction + (1 << 23)) << (exponent - 1)
    return -magnitude if bits & SIGN else magnitude


def encode_nearest_even(units):
    magnitude = abs(units)
    sign = SIGN if units < 0 else 0
    shift = max(0, magnitude.bit_length() - 24)
    step = 1 << shift
    quotient, remainder = divmod(magnitude, step)
    if remainder * 2 > step or (remainder * 2 == step and quotient & 1):
        quotient += 1
    if quotient == 1 << 24:
        quotient >>= 1
        shift += 1
    if shift > 253:
        return None
    if quotient < 1 << 23:
        assert shift == 0
        return sign | quotient
    return sign | ((shift + 1) << 23) | (quotient - (1 << 23))


def integer_binary32_add(left, right):
    if left is None:
        return None
    if left == right == NEG_ZERO:
        return NEG_ZERO
    return encode_nearest_even(decode_units(left) + decode_units(right))


def host_binary32_add(left, right):
    def native(bits):
        return struct.unpack("<f", struct.pack("<I", bits))[0]

    total = native(left) + native(right)
    try:
        answer = struct.unpack("<I", struct.pack("<f", total))[0]
    except OverflowError:
        return None
    return None if (answer & EXPONENT) == EXPONENT else answer


def boundaries():
    return (
        (NEG_ZERO, NEG_ZERO, NEG_ZERO), (NEG_ZERO, POS_ZERO, POS_ZERO),
        (POS_ZERO, NEG_ZERO, POS_ZERO), (POS_ZERO, POS_ZERO, POS_ZERO),
        (LEAST, NEG_ZERO, LEAST), (NEG_LEAST, NEG_ZERO, NEG_LEAST),
        (NEG_LEAST, LEAST, POS_ZERO), (0x007FFFFF, LEAST, 0x00800000),
        (0x00800000, NEG_LEAST, 0x007FFFFF),
        (0x3F800000, 0x33800000, 0x3F800000),
        (0x3F800001, 0x33800000, 0x3F800002),
        (LARGEST, LEAST, LARGEST), (LARGEST, LARGEST, None),
        (LARGEST | SIGN, LARGEST | SIGN, None),
        (LARGEST, LARGEST | SIGN, POS_ZERO),
    )


def random_finite(randomizer):
    while True:
        bits = randomizer.getrandbits(32)
        if (bits & EXPONENT) != EXPONENT:
            return bits


def verify_raw_words(randomizer):
    fixed = boundaries()
    for left, right, expected in fixed:
        assert integer_binary32_add(left, right) == expected == host_binary32_add(left, right)
    random_count = 30000
    random_failures = 0
    for _ in range(random_count):
        left = random_finite(randomizer)
        right = random_finite(randomizer)
        exact = decode_units(left) + decode_units(right)
        outcome = integer_binary32_add(left, right)
        assert outcome == host_binary32_add(left, right)
        if outcome is None:
            random_failures += 1
        else:
            assert (decode_units(outcome) == 0) == (exact == 0)
            assert outcome != NEG_ZERO
    for bits in (0x7F800000, 0xFF800000, 0x7FC00001):
        try:
            decode_units(bits)
        except ValueError:
            continue
        raise AssertionError("nonfinite encoded operand entered the lattice")
    return {"explicit_boundary_pairs": len(fixed), "random_finite_input_pairs": random_count,
            "random_pairs_exiting_finite_scope": random_failures, "rejected_nonfinite_operands": 3,
            "matches_independent_host_binary32_packing": True}


def baseline_routes(records, banks, features):
    return [
        tuple(fold((vector[feature] for support, vector in records if support == target),
                   integer_binary32_add, POS_ZERO) for feature in range(features))
        for target in range(banks)
    ]


def masked_routes(records, drop, banks, features):
    assert len(records) == len(drop)
    staged = [(banks if omitted else support, index, vector)
              for index, ((support, vector), omitted) in enumerate(zip(records, drop))]
    staged.sort(key=lambda entry: entry[0])
    accumulators = [[POS_ZERO] * features for _ in range(banks)]
    order = [[] for _ in range(banks)]
    for route, index, vector in staged:
        if route == banks:
            continue
        order[route].append(index)
        for feature, value in enumerate(vector):
            accumulators[route][feature] = integer_binary32_add(accumulators[route][feature], value)
    return [tuple(cells) for cells in accumulators], order


def verify_routes(randomizer):
    banks, features = 4, 3
    checked = 0
    removed = 0
    routes_with_failure = 0
    edge = (LEAST, NEG_LEAST, 0x00800000, 0x807FFFFF,
            0x4C000000, 0xCC000000, LARGEST, LARGEST | SIGN)
    for case_number in range(768):
        rows = []
        for _ in range(randomizer.randrange(65)):
            if randomizer.random() < .60:
                vector = tuple(randomizer.choice((POS_ZERO, NEG_ZERO)) for _ in range(features))
            else:
                vector = tuple(randomizer.choice(edge) if case_number % 3 else random_finite(randomizer)
                               for _ in range(features))
            rows.append((randomizer.randrange(banks), vector))
        drop = [all((bits & MAGNITUDE) == 0 for bits in values) for _, values in rows]
        removed += sum(drop)
        expected = baseline_routes(rows, banks, features)
        observed, order = masked_routes(rows, drop, banks, features)
        for target in range(banks):
            assert order[target] == [index for index, (route, _) in enumerate(rows)
                                     if route == target and not drop[index]]
        assert observed == expected
        routes_with_failure += sum(any(cell is None for cell in part) for part in expected)
        checked += banks * features

    wrong_rows = [(0, (NEG_ZERO,)), (0, (LEAST,))]
    correct, _ = masked_routes(wrong_rows, [True, False], 1, 1)
    mispositioned, _ = masked_routes(wrong_rows, [False, True], 1, 1)
    assert correct != mispositioned
    terms = [0x4C000000, 0x3F800000, 0xCC000000]
    assert fold(terms, integer_binary32_add, POS_ZERO) != fold(
        [terms[0], terms[2], terms[1]], integer_binary32_add, POS_ZERO)
    assert fold([POS_ZERO], integer_binary32_add, NEG_ZERO) != NEG_ZERO
    return {"generated_route_cases": 768, "support_feature_folds": checked,
            "zero_rows_omitted": removed, "failed_finite_support_vectors_compared": routes_with_failure,
            "negative_zero_start_false_mask_and_reorder_witnesses": 3}


def main():
    randomizer = random.Random(65024023)
    result = {"study": "E065-generated-ordered-zero-fold",
              "generated_only": True,
              "small_finite_grid": exhaustive_toy(),
              "binary32_scalar": verify_raw_words(randomizer),
              "binary32_routes": verify_routes(randomizer),
              "cuda_or_triton_executed": False}
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
