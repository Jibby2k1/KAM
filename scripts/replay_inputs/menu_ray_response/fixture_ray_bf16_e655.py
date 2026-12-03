"""Invented exact arithmetic and counterexamples for the fixed-ray prospect."""
from bisect import bisect_left, bisect_right
from fractions import Fraction as Q
import json
import random
import struct

from ray_bf16_e655 import interpolate, jitter_radius_squared, measure, midpoint_pair, unit_value


def independent_decode(word):
    # Independent real-space dyadic definition instead of integer exponent bands.
    sign = (-1)**(word >> 15)
    fraction = Q(word & 127, 128)
    exponent = (word & 0x7f80) >> 7
    if exponent == 255:
        raise ValueError("nonfinite")
    if exponent == 0:
        return sign * fraction * Q(2)**-126
    return sign * (1 + fraction) * Q(2)**(exponent-127)


def float32(value):
    return struct.unpack(">f", struct.pack(">f", value))[0]


def inherited_mixed_renderer(h, d, alpha):
    # Independently emulate a split FP32 pipeline and BF16 tie-to-even.
    h = float(independent_decode(h))
    d = float(independent_decode(d))
    x = float32(h + float32(float32(d-h)*float32(alpha)))
    raw32 = struct.unpack(">I", struct.pack(">f", x))[0]
    return (raw32 + 0x7fff + ((raw32 >> 16) & 1)) >> 16


def independent_catalog():
    scale = 1 << 133
    return {int(independent_decode(word)*scale): word for word in range(65536)
            if ((word & 0x7f80) >> 7) != 255 and word != 0x8000}


def independent_nearest_pair(oracle, ordered, h, d):
    low, high = sorted([unit_value(h),unit_value(d)])
    total = low+high
    upper = bisect_right(ordered, total//2)
    lower = bisect_left(ordered, low)
    for index in range(upper-1, lower-1, -1):
        x = ordered[index]
        if total-x in oracle:
            return x,total-x
    raise AssertionError("endpoints supply a pair")


def independent_nearest(oracle, ordered, h, d, level):
    target = (Q(1)-level)*unit_value(h) + level*unit_value(d)
    pos = bisect_left(ordered, target)
    options = ordered[max(0, pos-1):pos+1]
    best = min(options, key=lambda x: (abs(target-x),oracle[x] & 1))
    return 0x8000 if target < 0 and best == 0 else oracle[best]


def math_examples():
    # The two coordinates have the same raw donor difference but opposite
    # interior RNE choices because their endpoint significands differ in parity.
    h = (0x3f80,0x3f81)
    d = (0x3f81,0x3f82)
    middle = tuple(interpolate(a,b,2) for a,b in zip(h,d,strict=True))
    assert middle == (0x3f80,0x3f82)
    diagnostics = measure(h,d,middle,Q(1,2))
    assert diagnostics.projected_dose == Q(1,2)
    assert diagnostics.normal_squared == Q(diagnostics.raw_squared,4)
    assert diagnostics.point_error_squared == diagnostics.normal_squared

    a, b = (midpoint_pair(x,y) for x,y in zip(h,d,strict=True))
    # Use opposing coordinate orientations in the balanced stencil.
    plus, minus = (a[0],b[1]),(a[1],b[0])
    assert jitter_radius_squared(h,d,plus,minus) == Q(diagnostics.raw_squared,4)

    origin = tuple(map(independent_decode,h))

    def coordinates(z):
        return tuple(x-y for x,y in zip(map(independent_decode,z), origin, strict=True))

    def affine(z):
        x,y = coordinates(z)
        return 128*(x-y)

    def true_curve(z):
        x,y = coordinates(z)
        return (64*(x+y))**2

    def transverse_only(z):
        return affine(z)**2

    def chord_single(f):
        return Q(1,2)*f(d)-f(middle)

    def chord_balanced(f):
        return Q(1,2)*(f(d)-f(plus)-f(minus))

    # The nominal affine ray is identically zero, but represented single-round
    # mid-dosing produces a nonzero result even at exact projected dose 1/2.
    assert affine(h) == affine(d) == 0 and chord_single(affine) == 1
    assert chord_balanced(affine) == 0
    # Radius is perpendicular to the donor ray in this toy, so the true
    # quadratic ray curve is exactly measured by the balanced stencil.
    assert chord_balanced(true_curve) == Q(1,4)
    # The same stencil can reject affine behavior from transverse curvature
    # alone. The true nominal ray of this last function is identically zero.
    assert transverse_only(h) == transverse_only(d) == 0 and chord_balanced(transverse_only) == -1

    assert interpolate(0x8001,0x3f81,3) == 0x3f41
    assert inherited_mixed_renderer(0x8001,0x3f81,Q(3,4)) == 0x3f42
    assert interpolate(0x8000,0x8000,1) == 0x8000
    assert interpolate(0x8001,0x0000,3) == 0x8000
    assert interpolate(0x8000,0x0000,0) == 0x8000
    assert interpolate(0x8000,0x0000,4) == 0x0000
    assert measure((0x8000,),(0x0000,),(0x0000,),Q(1)).signed_zero_only_mismatch
    return {
        "affine_projected_half_dose_exact_but_naive_chord": str(chord_single(affine)),
        "affine_balanced_chord": str(chord_balanced(affine)),
        "quadratic_along_ray_balanced_chord": str(chord_balanced(true_curve)),
        "linear_ray_with_nonlinear_transverse_balanced_chord": str(chord_balanced(transverse_only)),
        "fp32_legacy_double_rounding_witness": True,
        "signed_zero_and_underflow_witnesses": True,
    }


def verify():
    oracle = independent_catalog()
    scale = 1 << 133
    ordered = tuple(sorted(oracle))
    assert len(ordered) == 65279
    assert all(unit_value(word) == independent_decode(word)*scale for word in oracle.values())
    rng = random.Random(655019)
    special = (0,1,2,126,127,128,129,255,256,0x7f7f,0x8000,0x8001,0xbf80,0x3f80,0xff7f)
    pairs = [(a,b) for a in special for b in special]
    pairs.extend((rng.choice(tuple_words),rng.choice(tuple_words)) for tuple_words in
                 [tuple(oracle.values())]*768)
    for h,d in pairs:
        nearest = midpoint_pair(h,d)
        assert sorted(map(unit_value,nearest)) == list(independent_nearest_pair(oracle,ordered,h,d))
        candidate_path = [interpolate(h,d,k) for k in range(5)]
        assert (candidate_path[0],candidate_path[-1]) == (h,d)
        units = [unit_value(word) for word in candidate_path]
        assert units == sorted(units, reverse=units[0]>units[-1])
        for numerator in (1,2,3):
            reference = h if h == d else independent_nearest(oracle,ordered,h,d,Q(numerator,4))
            assert reference == candidate_path[numerator]
        actual = measure((h,),(d,),(candidate_path[2],),Q(1,2))
        assert actual.normal_squared in (None,0)
    for invalid in (0x7f80,0x7f81,0xff80,-1,65536,True):
        try:
            unit_value(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid encoding accepted")
    cases = math_examples()
    return {"study":"kam-e655-ray-bf16-generated-v1",
            "no_model_or_role_opened": True,
            "finite_representable_real_values_replayed": len(ordered),
            "independent_nearest_balanced_brute_cases": len(pairs),
            "independent_interior_nearest_even_comparisons": 3*len(pairs),
            **cases}


if __name__ == "__main__":
    print(json.dumps(verify(), sort_keys=True, separators=(",", ":")))
