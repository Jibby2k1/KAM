"""Designed analytic controls and independent tests for exact E677 solving."""

from fractions import Fraction as F
from itertools import combinations
import json

import common_e677 as model
import fit_e677 as fit


def direct_2d_inverse(a, b, c, x, y, multiplier):
    # Eliminate x instead of expanding the symmetric inverse.
    y_fit = (y - b*x/(a+multiplier)) / (c+multiplier-b*b/(a+multiplier))
    return (x-b*y_fit)/(a+multiplier), y_fit


def verify_normalization_control():
    h = ((4, 3), (4, 2), (-4, 1), (-4, 0))
    signed = {
        s: tuple(sum(row[k] if i in s else -row[k] for i, row in enumerate(h)) for k in (0, 1))
        for s in combinations(range(4), 2)
    }
    raw = max(signed, key=lambda i: signed[i][1])
    assert signed[raw] == (16, 4) and signed[(0, 2)] == (0, 2)
    raw_squared = F(4*4**2, 16**2+4**2)
    alternative_squared = F(4*2**2, 2**2)
    assert raw_squared == F(4, 17) < alternative_squared == 4
    return [str(raw_squared), str(alternative_squared)]


def verify_shear_boundary():
    a, b, c = model.CURVATURE["rotated"]
    d = (F(2), F(1))
    assert a+c == 5 and a*c-b*b == 4
    threshold = b*d[0]/d[1] - a
    point = direct_2d_inverse(a, b, c, *d, threshold)
    assert threshold == F(4, 5) and point == (F(25, 36), F(0))
    signs = []
    radii = (F(1, 4), F(25, 36), F(2))
    for r in radii:
        got = model.trust_region((a, b, c), d, r)
        cert = got.value(model.AXIS)
        if model.known_affine_zero((a, b, c), d, r, got, model.AXIS, F(0)):
            signs.append("zero")
        else:
            signs.append(cert.sign())
        assert (r <= F(25, 36)) == got.active
    assert tuple(signs) == ("positive", "zero", "negative")
    return {"lambda": str(threshold), "radius": str(point[0]), "certified_signs": signs}


def verify_numeric_enclosures():
    witness = 0
    for a, b, c in model.CURVATURE.values():
        for x, y in ((0, 0), (F(1, 9), F(1, 8)), (F(3, 4), F(-1, 3)), (-2, 1)):
            for r in (F(1, 2048), F(1, 32), F(1), F(4)):
                d = (F(x), F(y))
                h = (a, b, c)
                fit = model.trust_region(h, d, r)
                lo, hi = fit.lower_lambda, fit.upper_lambda
                solution_at = lambda lam: direct_2d_inverse(a, b, c, *d, lam)
                if fit.active:
                    assert sum(u*u for u in solution_at(lo)) >= r*r
                    assert sum(u*u for u in solution_at(hi)) <= r*r
                else:
                    assert sum(u*u for u in solution_at(lo)) <= r*r
                for lam in (lo, (lo+hi)/2, hi):
                    w = solution_at(lam)
                    err = sum((v-u)**2 for u, v in zip(w, fit.center, strict=True))
                    assert err <= fit.error**2
                witness += 1
    return witness


def verify_matched_actual_edges():
    g = (F(13, 1024), F(-5, 1024))
    directions = fit.weighted_edges(g)
    for w in ((F(0), F(0)), (F(1, 3), F(1, 9)), (F(3), F(-4))):
        evaluated = [sum((1-model.dot(w, f))**2/4 for f in row) for row in directions]
        assert evaluated[1]-evaluated[0] == 2*model.dot(w, g)
    count = 0
    for panel in range(model.PANEL_COUNT):
        for c in model.COMMON.values():
            for h in model.CURVATURE.values():
                left, right = fit.reconstruct_objective(fit.gadgets(panel), c, h)
                assert left > 0 and right > 0
                count += 1
    return count


if __name__ == "__main__":
    print(json.dumps({
        "status": "generated-mathematical-controls-pass",
        "isotropic_capped_squared_projected_contrast": verify_normalization_control(),
        "fixed_curvature_sign_boundary": verify_shear_boundary(),
        "independent_kkt_enclosures": verify_numeric_enclosures(),
        "all_panel_objective_and_anchor_checks": verify_matched_actual_edges(),
    }, indent=2, sort_keys=True))
