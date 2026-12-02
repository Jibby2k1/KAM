"""Independent exact integer trials and a local BF16 rounding witness."""
from itertools import product
from struct import pack, unpack
import json


def bf16(value):
    bits = unpack(">I", pack(">f", value))[0]
    return unpack(">f", pack(">I", (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000))[0]


def rounded_add(a, b):
    return bf16(a + b)


def row_schedule(values, add):
    a, b, c, d = values
    return add(add(a, b), add(c, d))


integer_checks = 0
for values in product(range(-3, 4), repeat=4):
    expectation = sum(values)
    assert row_schedule(values, int.__add__) == expectation
    receiver = (123, 0, *values, -77)
    assert row_schedule(receiver[2:6], int.__add__) == expectation
    assert sum(t for group in (values[:1], values[1:3], values[3:]) for t in group) == expectation
    integer_checks += 3

left = rounded_add(rounded_add(256, 1), -256)
right = rounded_add(256, rounded_add(1, -256))
assert (left, right) == (0, 1)
assert rounded_add(-256, -1) == -256
print(json.dumps({"integer_layout_and_partition_checks": integer_checks,
                  "bf16_tie_example": {"left_grouping": left, "right_grouping": right,
                                       "negative_first_tie": -256.0}},
                 sort_keys=True, separators=(",", ":")))
