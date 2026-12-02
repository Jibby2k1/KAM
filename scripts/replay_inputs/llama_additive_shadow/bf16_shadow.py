"""Round the exact additive shadow of three BF16 activation states."""

from bisect import bisect_left
from dataclasses import dataclass
from math import ldexp, sqrt

import torch


SCALE_POWER = 133
STACK_CAP = 64_000
MAX_POSITIVE_WORD = 0x7f7f


def units(word):
    """Exact coefficient at unit 2**-133 for the represented finite BF16."""
    sign = -1 if word & 0x8000 else 1
    exponent = (word >> 7) & 255
    fraction = word & 127
    if not 0 <= word <= 0xffff or exponent == 255:
        raise ValueError('e517-nonfinite-or-invalid-bf16')
    magnitude = fraction if exponent == 0 else (128 + fraction) << (exponent - 1)
    return sign * magnitude


POSITIVE_GRID = tuple(units(i) for i in range(MAX_POSITIVE_WORD + 1))


def brackets(n):
    """Three IEEE bit words, ordered down/nearest-even/up in real value."""
    if type(n) is not int or abs(n) > POSITIVE_GRID[-1]:
        raise ValueError('e517-exact-shadow-outside-finite-BF16-bracket')
    absolute = abs(n)
    i = bisect_left(POSITIVE_GRID, absolute)
    if POSITIVE_GRID[i] == absolute:
        word = i | (0x8000 if n < 0 else 0)
        return word, word, word
    lower = i - 1
    left = absolute - POSITIVE_GRID[lower]
    right = POSITIVE_GRID[i] - absolute
    nearest = lower if left < right or (left == right and lower % 2 == 0) else i
    if n >= 0:
        return lower, nearest, i
    return i | 0x8000, nearest | 0x8000, lower | 0x8000


def words(tensor):
    return [value & 0xffff for value in tensor.contiguous().view(torch.int16).flatten().cpu().tolist()]


def tensor_from_words(rows, reference):
    signed = [word - 0x10000 if word >= 0x8000 else word for word in rows]
    return torch.tensor(signed, dtype=torch.int16, device=reference.device).view(torch.bfloat16).reshape(reference.shape)


@dataclass(frozen=True)
class Shadow:
    down: torch.Tensor
    nearest: torch.Tensor
    up: torch.Tensor
    summary: dict


def magnitude(squared, maximum):
    return {'squared_frobenius_integer': str(squared), 'squared_unit_exponent': -2 * SCALE_POWER,
            'frobenius_approx': ldexp(sqrt(squared), -SCALE_POWER),
            'maximum_coordinate_integer': str(maximum), 'maximum_unit_exponent': -SCALE_POWER,
            'maximum_coordinate_approx': ldexp(float(maximum), -SCALE_POWER)}


def additive_shadow(x00, x10, x01, x11):
    """Bitwise exact rounding, with no FP32/64 shadow arithmetic before quantization."""
    states = (x00, x10, x01, x11)
    if not (x00.ndim == 3 and 0 < x00.numel() <= STACK_CAP and
            all(t.shape == x00.shape and t.dtype == torch.bfloat16 and t.device == x00.device for t in states)):
        raise ValueError('e517-bounded-matching-native-shadow-states')
    variants = [[], [], []]
    squared = [0, 0, 0, 0]
    maximum = [0, 0, 0, 0]
    nonzero = [0, 0, 0, 0]
    ties = 0
    zero = 0
    local_edges = [0, 0]
    activations = [0, 0, 0, 0]
    for positions in zip(*(words(t) for t in states), strict=True):
        base, key, val, both = map(units, positions)
        z = key + val - base
        down, center, up = brackets(z)
        z_down, z_center, z_up = map(units, (down, center, up))
        assert z_down <= z <= z_up and abs(z_center-z) <= min(z-z_down, z_up-z)
        if z_down < z_up and z-z_down == z_up-z:
            assert center & 1 == 0
            ties += 1
        zero += int(z == 0)
        local_edges[0] += (key-base)**2
        local_edges[1] += (val-base)**2
        for cell, activation in enumerate((base, key, val, both)):
            activations[cell] += activation*activation
        for slot, code in enumerate((down, center, up)):
            variants[slot].append(code)
        for slot, delta in enumerate((z_down-z, z_center-z, z_up-z, both-z)):
            squared[slot] += delta * delta
            maximum[slot] = max(maximum[slot], abs(delta))
            nonzero[slot] += int(delta != 0)
    stats = {label: {**magnitude(squared[i], maximum[i]), 'nonzero_coordinates': nonzero[i]}
             for i, label in enumerate(('down', 'nearest', 'up', 'local_mixed'))}
    report = {'coordinates': x00.numel(), 'exact_zero_coordinates': zero, 'inexact_halfway_ties': ties,
              'displacements': stats, 'key_edge_squared_integer': str(local_edges[0]),
              'value_edge_squared_integer': str(local_edges[1]), 'edge_squared_unit_exponent': -2 * SCALE_POWER,
              'cell_activation_squared_integer': dict(zip(('00','10','01','11'),map(str,activations),strict=True))}
    return Shadow(*(tensor_from_words(v, x00) for v in variants), report)
