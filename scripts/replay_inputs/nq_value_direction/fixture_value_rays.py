"""Invented algebra and BF16 support tests; no source inputs."""

import math

import torch

from reader_metric_statistics import HOSTS
from value_rays import ARMS, IN_SPAN, direction_summary, plan_endpoints, shared_rays


def endpoints(x, u, stocks, target):
    old = {}
    for arm, v in (("natural_x", x), ("learned_u", u)):
        scaled = v * target * math.sqrt(v.shape[0]) / torch.linalg.vector_norm(v)
        old[arm] = {h: {"plus": (z.double() + scaled).bfloat16(),
                        "minus": (z.double() - scaled).bfloat16()} for h, z in stocks.items()}
    return old


def main():
    basis = torch.eye(4, dtype=torch.float64)[:, :2]
    e = torch.eye(4, dtype=torch.float64)
    x = torch.stack((e[0] + e[2], e[0] + e[2]))
    u = torch.stack((e[1], e[1]))
    g = {HOSTS[0]: x + torch.stack((e[3], e[3])), HOSTS[1]: x - torch.stack((e[3], e[3]))}
    rays = shared_rays(basis, g, x, u, 14)
    assert torch.equal(rays.covector, x)
    summary = direction_summary(rays, basis, .5)
    assert math.isclose(summary["ideal_full_gain"], math.sqrt(2) / 1.)
    assert math.isclose(summary["ideal_span_gain"], 1.)
    assert math.isclose(summary["same_radius_span_fraction"], 1. / math.sqrt(2))
    assert summary["signed_projected_u_alignment"] == 0.
    assert math.isclose(summary["ideal_signed_by_arm"]["projected_x"], 1.)
    assert summary["ideal_signed_by_arm"]["projected_u"] == 0.
    assert torch.equal(rays.unit_rays["random_span"], shared_rays(basis, g, x, u, 14).unit_rays["random_span"])
    assert not torch.equal(rays.unit_rays["random_span"], shared_rays(basis, g, x, u, 15).unit_rays["random_span"])
    assert all(torch.allclose(ray[:, 2:], torch.zeros_like(ray[:, 2:]), atol=1e-12, rtol=0.)
               for arm, ray in rays.unit_rays.items() if arm in IN_SPAN)
    stocks = dict(zip(HOSTS, (torch.ones_like(x).bfloat16(), torch.full_like(x, 1.5).bfloat16()), strict=True))
    old = endpoints(x, u, stocks, .5)
    words, geometry, failures, reached = plan_endpoints(rays, basis, stocks, old, .5, high=False)
    assert not failures and len(reached) == 4 * len(ARMS)
    assert set(words) == set(geometry) == set(ARMS)
    assert words["natural_x"] is not old["natural_x"] and words["natural_x"][HOSTS[0]] is old["natural_x"][HOSTS[0]]
    cancel = dict(zip(HOSTS, (x, -x), strict=True))
    degenerate = shared_rays(basis, cancel, x, u, 14)
    assert degenerate.unit_rays["oracle_full"] is degenerate.unit_rays["oracle_span"] is None
    assert direction_summary(degenerate, basis, .5)["same_radius_span_fraction"] is None
    rejected, _, reasons, _ = plan_endpoints(degenerate, basis, stocks, old, .5, high=False)
    assert not rejected and "oracle_full_nominal_degeneracy" in reasons and "oracle_span_nominal_degeneracy" in reasons
    print("invented shared-host optimum, signed capacity, fixed random ray, and exact BF16 geometry passed")


if __name__ == "__main__":
    main()
