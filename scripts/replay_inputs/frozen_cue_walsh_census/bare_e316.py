"""Exact no-response E316 input census and binary sign characters."""

from hashlib import sha256
from itertools import product
from math import gcd
from struct import Struct

LEVELS = 9
SIGNS = tuple(product((0, 1), repeat=4))
MASKS = tuple(range(16))
TEACHER = (3, 12)
FLIPS = (1, 2, 4, 8, 3, 12)
SCALAR_COUNT = LEVELS**4
CENSUS_ROWS = SCALAR_COUNT * len(SIGNS)
TUPLES_PER_BATCH = 18
PHYSICAL_BATCH_ROWS = TUPLES_PER_BATCH * len(SIGNS)
PACK_ROW = Struct("<9q")


def sign_character(bit_row, mask):
    value = 1
    for position, bit in enumerate(bit_row):
        if mask & (1 << position):
            value *= 2 * bit - 1
    return value


def center(level_ids):
    return tuple(x - 4 for x in level_ids)


def ray(centered):
    factor = gcd(*(abs(v) for v in centered))
    return tuple(v // factor for v in centered) if factor else centered


def scalar_tuples():
    return product(range(LEVELS), repeat=4)


def bare_worlds(level_ids):
    tokens = tuple(value + 2 for value in level_ids) + (11,)
    return tuple(signs + tokens for signs in SIGNS)


def independent_row_id(row):
    if len(row) != 9 or row[-1] != 11:
        raise ValueError("wrong width or fixed read token")
    if any(v not in (0, 1) for v in row[:4]) or any(not 2 <= v <= 10 for v in row[4:8]):
        raise ValueError("unexpected token alphabet")
    world_bits = sum(value << (3 - idx) for idx, value in enumerate(row[:4]))
    digits = 0
    for token in row[4:8]:
        digits = 9 * digits + token - 2
    return world_bits * SCALAR_COUNT + digits


def wire_census():
    logical = sha256()
    physical = sha256()
    rows_seen = set()
    pads_seen = set()
    pad_list = []
    counts = {}
    rays = {}
    for idx, scalar in enumerate(scalar_tuples()):
        centered = center(scalar)
        q = sum(v * v for v in centered)
        bound = next(hi for hi in (0, 4, 16, 32, 64) if q <= hi)
        counts[str(bound)] = counts.get(str(bound), 0) + 1
        if q > 0:
            r = ray(centered)
            rays[r] = rays.get(r, 0) + 1
        for world, row in enumerate(bare_worlds(scalar)):
            code = independent_row_id(row)
            if code != world * SCALAR_COUNT + idx or code in rows_seen:
                raise ValueError("not a complete ordered bijection")
            rows_seen.add(code)
            raw = PACK_ROW.pack(*row)
            logical.update(raw)
            physical.update(raw)
            if idx < (-SCALAR_COUNT) % TUPLES_PER_BATCH:
                pad_list.append(raw)
                pads_seen.add(code)
    if rows_seen != set(range(CENSUS_ROWS)) or len(pads_seen) != len(pad_list):
        raise ValueError("missing logical row or duplicated pad tag")
    tag = sha256()
    for row in pad_list:
        physical.update(row)
        tag.update(row)
    p = len(pad_list)
    padded_decision = sha256(b"\x01" * CENSUS_ROWS + b"\x00" * p)
    return {
        "logical_sha256_i64le": logical.hexdigest(),
        "physical_sha256_i64le": physical.hexdigest(),
        "physical_census_flags_sha256": padded_decision.hexdigest(),
        "duplicate_pad_rows_sha256_i64le": tag.hexdigest(),
        "logical_rows": CENSUS_ROWS,
        "physical_rows": CENSUS_ROWS + p,
        "physical_batches": (CENSUS_ROWS + p) // PHYSICAL_BATCH_ROWS,
        "physical_batch_rows": PHYSICAL_BATCH_ROWS,
        "physical_pad_rows_excluded": p,
        "rows_seen_unique": len(rows_seen),
        "scalar_tuples": SCALAR_COUNT,
        "worlds_per_tuple": len(SIGNS),
        "scalar_q_upper_bin_counts": counts,
        "nonzero_primitive_signed_rays": len(rays),
        "repeated_nonzero_rays": sum(v >= 2 for v in rays.values()),
        "repeated_nonzero_ray_tuples": sum(v for v in rays.values() if v >= 2),
        "no_responses_generated_or_loaded": True,
    }
