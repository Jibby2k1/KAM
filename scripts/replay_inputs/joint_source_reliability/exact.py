"""Controlled shared-error forecasting test with two independent exact recursions."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class World:
    truth_flip: float = .07
    keep_orientation: float = .90
    bad_orientation: float = .22
    truth_audit: float = .18
    orientation_audit: float = .26


NOMINAL = World()
SHIFT = World(keep_orientation=.97, bad_orientation=.32)
INDEPENDENT = World(keep_orientation=0., bad_orientation=0.)
SIGNS = np.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])


def draw(seed, batch, length, world, badges=None):
    rng = np.random.default_rng(seed)
    if badges is None:
        badges = rng.choice((-1., 1.), size=(batch, 2))
    else:
        badges = np.broadcast_to(np.asarray(badges), (batch, 2))
    badge_tape = np.broadcast_to(badges[:, None, :], (batch, length, 2))
    types = rng.choice((-1., 1.), size=(batch, length, 2))
    skill = np.where(badge_tape == types, .87, .67)
    truth = rng.choice((-1., 1.), size=batch)
    orient = np.where(rng.random(batch) < world.bad_orientation, -1., 1.)
    signs = rng.random((batch, length, 5))
    xt = np.zeros((batch, length, 8))
    yt = np.zeros((batch, length))
    for i in range(length):
        if i:
            truth *= np.where(signs[:, i, 0] < world.truth_flip, -1., 1.)
            carry = signs[:, i, 1] < world.keep_orientation
            redraw = np.where(rng.random(batch) < world.bad_orientation, -1., 1.)
            orient = np.where(carry, orient, redraw)
        reports = (truth * orient)[:, None] * np.where(rng.random((batch, 2)) < skill[:, i], 1., -1.)
        t = np.where(signs[:, i, 2] < world.truth_audit,
                     truth * np.where(rng.random(batch) < .92, 1., -1.), 0.)
        c = np.where(signs[:, i, 3] < world.orientation_audit,
                     orient * np.where(signs[:, i, 4] < .88, 1., -1.), 0.)
        xt[:, i] = np.column_stack((reports, badges, types[:, i], t, c))
        yt[:, i] = (truth + 1) / 2
    return xt, yt


def effects(x):
    r1, r2, b1, b2, d1, d2, t, c = x.T
    return (r1*np.where(b1 == d1, .74, .34), r2*np.where(b2 == d2, .74, .34),
            .84*t, .76*c)


def active_tilt(x, y, z, evidence):
    normalizer = 1 + evidence*x
    return ((x+evidence)/normalizer, (y+evidence*z)/normalizer, (z+evidence*y)/normalizer)


def moment_filter(x, world, project=False):
    batch, length, _ = x.shape
    truth, orient, coupling = np.zeros(batch), np.full(batch, 1-2*world.bad_orientation), np.zeros(batch)
    keep_t = 1 - 2*world.truth_flip
    keep_c = world.keep_orientation
    innovation = (1-keep_c)*(1-2*world.bad_orientation)
    posterior = np.empty((batch, length, 3))
    removed = np.empty((batch, length))
    before = np.empty((batch, length, 3))
    for idx in range(length):
        if idx:
            coupling = keep_t * (keep_c*coupling + innovation*truth)
            truth *= keep_t
            orient = keep_c*orient + innovation
        e1, e2, et, ec = effects(x[:, idx])
        for e in (e1, e2):
            coupling, truth, orient = active_tilt(coupling, truth, orient, e)
        truth, orient, coupling = active_tilt(truth, orient, coupling, et)
        before[:, idx] = np.column_stack((truth, orient, coupling))
        removed[:, idx] = truth
        orient, truth, coupling = active_tilt(orient, truth, coupling, ec)
        posterior[:, idx] = np.column_stack((truth, orient, coupling))
        if project:
            coupling = truth * orient
    return posterior, removed, before


def forward(x, world):
    """Explicit transition and emission tables, independent of moment code."""
    t, c = SIGNS.T
    tc = t*c
    b, steps, _ = x.shape
    prior = np.broadcast_to(np.where(c > 0, (1-world.bad_orientation)/2, world.bad_orientation/2), (b, 4))
    transition = np.zeros((4, 4))
    for i, (old_t, old_c) in enumerate(SIGNS):
        for j, (new_t, new_c) in enumerate(SIGNS):
            pt = 1-world.truth_flip if new_t == old_t else world.truth_flip
            pc = (world.keep_orientation*(new_c == old_c)
                  + (1-world.keep_orientation)*(world.bad_orientation if new_c < 0 else 1-world.bad_orientation))
            transition[i, j] = pt*pc
    result = np.empty((b, steps, 3))
    for i in range(steps):
        if i:
            prior = prior @ transition
        r1, r2, b1, b2, d1, d2, obs_t, obs_c = x[:, i].T
        likelihood = np.ones((b, 4))
        for r, badge, dtype in ((r1, b1, d1), (r2, b2, d2)):
            accurate = np.where(badge == dtype, .87, .67)
            likelihood *= np.where(r[:, None] == tc, accurate[:, None], 1-accurate[:, None])
        likelihood *= np.where(obs_t[:, None] == 0, 1., np.where(obs_t[:, None] == t, .92, .08))
        likelihood *= np.where(obs_c[:, None] == 0, 1., np.where(obs_c[:, None] == c, .88, .12))
        prior = prior*likelihood
        prior = prior/prior.sum(axis=1, keepdims=True)
        result[:, i] = prior @ np.column_stack((t, c, tc))
    return result


def scalar_filter(x, world, conditional):
    batch, length, _ = x.shape
    truth = np.zeros(batch)
    pred = np.empty((batch, length))
    for i in range(length):
        truth *= 1 - 2*world.truth_flip
        e1, e2, et, _ = effects(x[:, i])
        if not conditional:
            e1, e2 = .54*x[:, i, 0], .54*x[:, i, 1]
        for e in (e1*(1-2*world.bad_orientation), e2*(1-2*world.bad_orientation), et):
            truth = (truth+e)/(1+truth*e)
        pred[:, i] = truth
    return pred


def score(prob, target):
    p = np.clip(prob, 1e-12, 1-1e-12)
    return -target*np.log(p) - (1.0-target)*np.log1p(-p)


def confidence(prob, y):
    conf = np.maximum(prob, 1-prob)
    correct = np.where(prob > .5, y, np.where(prob < .5, 1-y, .5))
    rows = []
    for a, b in zip(np.linspace(.5, .9, 5), np.linspace(.6, 1., 5)):
        mask = (a <= conf) & (conf < b)
        if mask.any():
            rows.append([int(mask.sum()), float(conf[mask].mean()), float(correct[mask].mean())])
    return rows


def mean_ci(effects):
    estimates = np.asarray(effects)
    avg = estimates.mean()
    radius = 1.96 * estimates.std(ddof=1)/np.sqrt(len(estimates))
    return [float(avg), float(avg-radius), float(avg+radius)]


def suite(seed, world, length):
    x, y = draw(seed, 8192, length, world)
    joint, removed, before = moment_filter(x, world)
    reference = forward(x, world)
    max_diff = np.max(np.abs(joint-reference))
    assert max_diff < 1e-12, max_diff
    truth = (joint[:, :, 0]+1)/2
    pred = {"joint": truth, "factorized": (1+moment_filter(x, world, True)[0][:, :, 0])/2,
            "independent_conditional": (1+scalar_filter(x, world, True))/2,
            "independent_average": (1+scalar_filter(x, world, False))/2,
            "uniform": np.broadcast_to(.5, truth.shape)}
    oracle_loss = score(truth, truth)
    models = {name: dict(sample_nll=float(score(prob, y).mean()),
                         regret=mean_ci((score(prob, truth)-oracle_loss).mean(axis=1)),
                         calibration=confidence(prob, y))
              for name, prob in pred.items()}
    c = x[:, :, 7] != 0
    victim = (removed+1)/2
    np.testing.assert_array_equal(joint[:, :, 0][~c], removed[~c])
    cov = before[:, :, 2]-before[:, :, 0]*before[:, :, 1]
    ec = .76*x[:, :, 7]
    np.testing.assert_allclose(joint[:, :, 0]-removed, ec*cov/(1+ec*before[:, :, 1]), atol=5e-15)
    audit_penalty = (score(victim, truth)-oracle_loss)
    if world.bad_orientation == 0.:
        np.testing.assert_allclose(truth, pred["factorized"], atol=1e-12, rtol=0.)
    return dict(episodes=len(x), steps=length, max_forward_error=float(max_diff), models=models,
                audit_steps=int(c.sum()), audit_probability_move=float(abs(truth-victim)[c].mean()),
                odds_removal_penalty_per_step=mean_ci(audit_penalty.mean(axis=1)),
                no_audit_sham_max_move=float(abs(truth-victim)[~c].max()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = dict(nominal=suite(180111, NOMINAL, 24), shifted=suite(180112, SHIFT, 48),
                  independent=suite(180113, INDEPENDENT, 24))
    report["advance"] = (report["nominal"]["models"]["factorized"]["regret"][0] >= .01
                         and report["nominal"]["models"]["factorized"]["regret"][1] > 0
                         and report["shifted"]["models"]["factorized"]["regret"][1] > 0)
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, sort_keys=True, indent=2, allow_nan=False)+"\n")
