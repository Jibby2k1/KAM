"""Compare one latent audit channel under paired and separate verification."""
from itertools import product
from pathlib import Path
import json

import numpy as np
from source import CROSSED, TYPE_R, draw


ERROR = (.10, .25)
HIDDEN = np.asarray(list(product((0,1), repeat=3)), dtype=np.int8)
R = np.asarray(TYPE_R)[HIDDEN[:, :2]]
E = np.asarray(ERROR)[HIDDEN[:, 2]]


def draw_pair(seed, n, width, cells=CROSSED, copy_error=0.):
    src = draw((550271, seed), n, width, cells)
    rng = np.random.default_rng(np.random.SeedSequence((59681, seed)))
    audit_type = rng.integers(0, 2, n)
    e = np.asarray(ERROR)[audit_type, None]
    audit_truth = src["outcome"] > 0
    true_r = np.take_along_axis(src["reliabilities"], src["audit"], axis=1)
    other_audit_truth = rng.random(audit_truth.shape) < true_r
    audit_seen = src["outcome"] != 0
    u = rng.random((2, n, width))
    first = audit_truth ^ (u[0] < e)
    follow = rng.random(audit_truth.shape) < copy_error
    paired = audit_truth ^ np.where(follow, u[0] < e, u[1] < e)
    separate = other_audit_truth ^ (u[1] < e)
    common = {**src, "audit_seen": audit_seen, "first": first,
              "audit_type": audit_type}
    return {key: {**common, "second": val} for key, val in (("paired", paired), ("separate", separate))}


def forecast(panel, paired, copy_error=0.):
    badge = .5 + .3 * panel["badges"]
    prior = .5 * np.prod(np.where(HIDDEN[:, :2][None, :, :], badge[:, None, :],
                                  1 - badge[:, None, :]), axis=2)
    w = np.broadcast_to(prior[:, :, None] * .5, (*prior.shape,2)).copy()
    h = panel["hazard"][:, None, None]
    f, auditors = [], []
    things = ("source","report","audit","audit_seen","first","second")
    for s, y, a, seen, f1, f2 in zip(*(panel[k].T for k in things), strict=True):
        correct = R[:, a].T
        y1 = np.where(f1[:, None], 1-E, E)
        y2 = np.where(f2[:, None], 1-E, E)
        if paired:
            independent = correct * y1 * y2 + (1 - correct) * (1 - y1) * (1 - y2)
            copied = (f1 == f2)[:, None] * (correct * y1 + (1 - correct) * (1 - y1))
            a_prob = (1 - copy_error) * independent + copy_error * copied
        else:
            a_prob = ((correct * y1 + (1 - correct) * (1 - y1)) *
                      (correct * y2 + (1 - correct) * (1 - y2)))
        w *= np.where(seen[:, None], a_prob, 1.)[:, :, None]
        confidence = R[:, s].T
        w *= np.where((y[:, None] == np.arange(2)[None, :])[:, None, :],
                      confidence[:, :, None], 1 - confidence[:, :, None])
        w /= w.sum((1,2), keepdims=True)
        auditors.append(w[:, HIDDEN[:, 2] == 1].sum((1,2)))
        w = w * (1 - h) + w[..., ::-1] * h
        f.append(w[:, :, 1].sum(1))
    return np.stack(f,1), np.stack(auditors,1)


def enumerate_one(p, paired, width, copy_error=0.):
    q, t = 0., 0.
    all_mass = 0.
    b = .5 + .3 * p["badges"][0]
    h = p["hazard"][0]
    for s0, s1, auditor in HIDDEN:
        r = np.asarray(TYPE_R)[[s0,s1]]
        e = ERROR[auditor]
        prior = .5 * np.prod(np.where([s0,s1], b, 1-b))
        for path in product((0,1), repeat=width+1):
            w = .5 * prior
            for z in range(width):
                s = p["source"][0,z]
                a = p["audit"][0,z]
                if p["audit_seen"][0,z]:
                    ua, ub = (1-e if p[k][0,z] else e for k in ("first","second"))
                    if paired:
                        independent = r[a] * ua * ub + (1-r[a])*(1-ua)*(1-ub)
                        copied = (p["first"][0,z] == p["second"][0,z]) * (r[a]*ua+(1-r[a])*(1-ua))
                        w *= (1-copy_error)*independent + copy_error*copied
                    else:
                        w *= (r[a]*ua+(1-r[a])*(1-ua))*(r[a]*ub+(1-r[a])*(1-ub))
                w *= r[s] if p["report"][0,z] == path[z] else 1-r[s]
                w *= h if path[z]!=path[z+1] else 1-h
            all_mass += w
            q += w * path[-1]
            t += w * auditor
    return q / all_mass, t / all_mass


def fixture():
    for j in range(12):
        for k,p in draw_pair(j,1,5).items():
            fa, au = forecast(p, k == "paired")
            for z in range(1,6):
                q,t = enumerate_one(p, k == "paired", z)
                np.testing.assert_allclose([fa[0,z-1],au[0,z-1]], [q,t], atol=3e-15, rtol=0)
    for j in range(8):
        panel = draw_pair(j,1,5,copy_error=.52)["paired"]
        fa, au = forecast(panel, True, .52)
        np.testing.assert_allclose([fa[0,-1],au[0,-1]], enumerate_one(panel,True,5,.52),
                                   atol=3e-15,rtol=0)


def main():
    fixture()
    keeps = {}
    for lane,p in draw_pair(60673,8192,32).items():
        q, t = forecast(p, lane == "paired")
        allowed = p["audit_seen"].sum(1)
        # The fact and auditor targets are separately verified by the generator.
        truth = p["target"]
        auditor = p["audit_type"]
        keeps[lane] = {"sampled_fact_nll": float(-(truth*np.log(q)+(1-truth)*np.log1p(-q)).mean()),
                       "expected_fact_nll_given_observed":float(-(q*np.log(q)+(1-q)*np.log1p(-q)).mean()),
                       "terminal_audit_accuracy":float(((t[:, -1] >= .5) == auditor).mean()),
                       "terminal_audit_brier":float(np.square(t[:, -1]-auditor).mean()),
                       "average_audited_events": float(allowed.mean())}
    Path("oracle-pilot.safe.json").write_text(json.dumps(keeps,sort_keys=True,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
