"""Construct fixed-radius interventions at one frozen reader boundary."""

from dataclasses import dataclass
import math

import torch

from age_dose_planner import NORM_TOLERANCE, _nearest, _rms
from reader_metric_physical import audit_pair, represented_components
from reader_metric_statistics import HOSTS, require

ARMS = ("natural_x", "learned_u", "projected_x", "projected_u", "random_span",
        "oracle_span", "oracle_full")
IN_SPAN = ("projected_x", "projected_u", "random_span", "oracle_span")
GENERATED = ARMS[2:]
MAX_ROUNDING_LEAK = 0.10
MIN_RELATIVE_NORM = 1e-10


@dataclass(frozen=True, repr=False)
class RaySet:
    unit_rays: dict
    covector: torch.Tensor
    covector_in_span: torch.Tensor
    random_seed: int


def _tensor(x):
    require(isinstance(x, torch.Tensor) and x.ndim == 2 and min(x.shape) > 0
            and x.device.type == "cpu" and x.is_floating_point() and bool(torch.isfinite(x).all()),
            "expected a finite floating CPU row matrix")
    return x.double()


def _norm(x):
    return float(torch.linalg.vector_norm(x))


def _dot(a, b):
    return float((a * b).sum())


def _project(x, basis):
    return (x @ basis) @ basis.T


def _unit(x, reference):
    length = _norm(x)
    if not length > MIN_RELATIVE_NORM * reference:
        return None
    return x / length


def shared_rays(basis, gradients, natural_x, learned_u, random_seed):
    """Each bank has one common ray over the ordinal rows of both stock hosts."""
    require(type(gradients) is dict and set(gradients) == set(HOSTS), "unexpected host roster")
    x, u = _tensor(natural_x), _tensor(learned_u)
    g_r, g_s = (_tensor(gradients[host]) for host in HOSTS)
    require(x.shape == u.shape == g_r.shape == g_s.shape, "unaligned host or donor rows")
    basis = _tensor(basis)
    require(basis.shape[0] == x.shape[1], "basis lies in a different residual space")
    gram = basis.T @ basis
    eye = torch.eye(basis.shape[1], dtype=torch.float64)
    require(torch.allclose(gram, eye, rtol=1e-10, atol=1e-10), "basis is not orthonormal")
    require(type(random_seed) is int and 0 <= random_seed < 2**63, "unregistered random seed")
    rng = torch.Generator(device="cpu").manual_seed(random_seed)
    random_up = torch.randn((x.shape[0], basis.shape[1]), generator=rng, dtype=torch.float64) @ basis.T
    average = (g_r + g_s) * .5
    projection = _project(average, basis)
    shared_control = max(_norm(g_r), _norm(g_s))
    rays = {
        "natural_x": _unit(x, 0.), "learned_u": _unit(u, 0.),
        "projected_x": _unit(_project(x, basis), _norm(x)),
        "projected_u": _unit(_project(u, basis), _norm(u)),
        "random_span": _unit(random_up, 0.),
        "oracle_span": _unit(projection, shared_control),
        "oracle_full": _unit(average, shared_control),
    }
    for arm in IN_SPAN:
        ray = rays[arm]
        require(ray is None or _norm(ray - _project(ray, basis)) <= 1e-9,
                "nominal span ray has an out-of-span component")
    return RaySet(rays, average, projection, random_seed)


def direction_summary(plan, basis, dose):
    """Ideal gain, available fraction, and signed alignment at bank RMS dose."""
    g, p = plan.covector, plan.covector_in_span
    radius = math.sqrt(g.shape[0]) * dose
    all_norm, span_norm = _norm(g), _norm(p)
    require(span_norm <= all_norm + 1e-11 * max(1., all_norm), "projection exceeds full norm")
    rays = plan.unit_rays
    if rays["oracle_full"] is not None:
        require(math.isclose(_dot(g, rays["oracle_full"]), all_norm, abs_tol=1e-12, rel_tol=1e-10),
                "full ray does not attain its theoretical slope")
    if rays["oracle_span"] is not None:
        require(math.isclose(_dot(g, rays["oracle_span"]), span_norm, abs_tol=1e-12, rel_tol=1e-10),
                "span ray does not attain its theoretical slope")
    u = rays["learned_u"]
    u_in_span = _project(u, basis) if u is not None else None
    u_alignment = (_dot(p, u_in_span) / (span_norm * _norm(u_in_span))
                   if u_in_span is not None and span_norm and _norm(u_in_span) else None)
    return {
        "ideal_full_gain": radius * all_norm,
        "ideal_span_gain": radius * span_norm,
        "same_radius_span_fraction": span_norm / all_norm if all_norm else None,
        "shared_gradient_norm": all_norm,
        "shared_projected_gradient_norm": span_norm,
        "signed_projected_u_alignment": u_alignment,
        "ideal_signed_by_arm": {name: radius * _dot(g, v) if v is not None else None for name, v in rays.items()},
    }


def _endpoint_cell(stock, endpoints, direction, target, arm, basis, *, high):
    plus, minus = (endpoints[sign] for sign in ("plus", "minus"))
    check = audit_pair(stock, plus, minus, direction, target, high=high)
    odd, _ = represented_components(stock, plus, minus)
    off = _norm(odd - _project(odd, basis)) / _norm(odd) if _norm(odd) else None
    failures = set(check["reason_codes"])
    if arm in IN_SPAN and (off is None or off > MAX_ROUNDING_LEAK):
        failures.add("issued_odd_outside_nominal_span")
    return {**check, "off_span_odd_fraction": off, "reason_codes": tuple(sorted(failures))}


def plan_endpoints(rays, basis, stock_by_host, old, target, *, high):
    """Existing X/U endpoints remain locked. New rays use the same BF16 geometry."""
    require(type(target) is float and math.isfinite(target) and target > 0., "invalid inherited dose")
    require(set(stock_by_host) == set(HOSTS) and set(old) == {"natural_x", "learned_u"},
            "unexpected baseline endpoint authority")
    values, geometry, failures = {}, {}, set()
    reached = []
    for arm, direction in rays.unit_rays.items():
        values[arm], geometry[arm] = {}, {}
        if direction is None:
            failures.add(f"{arm}_nominal_degeneracy")
            continue
        direction = direction / _rms(direction) * target
        for host in HOSTS:
            stock = stock_by_host[host]
            if arm in old:
                endpoints = old[arm][host]
            else:
                endpoints = {}
                for sign, sense in (("plus", 1), ("minus", -1)):
                    word, check = _nearest(stock, sense * direction, target, high=high)
                    endpoints[sign] = word
                    failures.update(check["reason_codes"])
                if any(word is None for word in endpoints.values()):
                    continue
            cell = _endpoint_cell(stock, endpoints, direction, target, arm, basis, high=high)
            failures.update(cell["reason_codes"])
            reached.extend(item["achieved_rms"] for item in cell["signs"].values())
            values[arm][host], geometry[arm][host] = endpoints, cell
    expected = len(ARMS) * len(HOSTS) * 2
    spread = (max(reached) - min(reached)) / target if len(reached) == expected else None
    if spread is None or spread > NORM_TOLERANCE:
        failures.add("bank_common_dose_mismatch")
    return values if not failures else {}, geometry, tuple(sorted(failures)), reached
