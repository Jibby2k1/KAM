"""Replay the selected Adam movement schedule on all five directions, without retuning."""
import hashlib

import numpy as np
import optim as o

MAX_ABS_LOGIT = 600.
MAX_SOLVES = 80
RATE_TOL = 1e-6
COEF_TOL = 1e-9
TARGET_TOL = 1e-5


def solve(ray, shift, target):
    """Use the local metric only as an initial estimate. Fail closed beyond the ray."""
    if not np.isfinite(target) or target <= 0:
        raise ValueError("nonpositive or nonfinite archived movement")
    q = float(ray.fi["token"] @ (shift**2) / ray.B.n)
    if not (np.isfinite(q) and q > 0):
        raise ValueError("flat movement direction")
    if np.max(abs(ray.t)) >= MAX_ABS_LOGIT:
        raise ValueError("current logit outside safe range")
    # All-negative shifts can saturate at the native endpoint with finite forward KL.
    if not (shift > 0).any():
        active = shift < 0
        mask = active[ray.B.row]
        inside = ray.q[mask] @ np.log(ray.q[mask]/ray.B.p[mask])
        outside = (ray.c[active]*ray.B.bo[active]) @ np.log(ray.c[active])
        ceiling = float((inside+outside)/ray.B.n)
        if target >= ceiling:
            raise ValueError(f"movement {target} at or above saturation ceiling {ceiling}")
    bounds = np.where(shift > 0, MAX_ABS_LOGIT-ray.t, MAX_ABS_LOGIT+ray.t)
    limit = float(np.min(bounds[shift != 0] / abs(shift[shift != 0])))
    lo, hi = 0., np.inf
    length = min(limit, np.sqrt(2*target/q))
    for iteration in range(1, MAX_SOLVES+1):
        value, deriv = ray.cost(shift, length)
        if not (np.isfinite(value) and np.isfinite(deriv) and deriv >= 0):
            raise ValueError("nonfinite or nonmonotone KL")
        if abs(value/target-1) <= 2e-9:
            return float(length), value, iteration
        if value < target:
            if length == limit:
                raise ValueError(f"logit ceiling reached with KL {value} below {target}")
            lo = length
        else:
            hi = length
        eta = length + (target-value)/deriv if deriv > 0 else np.inf
        if not lo < eta < min(hi, 2*length, limit):
            eta = (lo+hi)*.5 if np.isfinite(hi) else min(2*length, limit)
        length = eta
    raise ValueError("could not recover the step target")


def train(fit_tape, cal_tape, prior):
    f, stats = o.dataset(fit_tape)
    c, _ = o.dataset(cal_tape, stats)
    assert stats == prior["stats"] and o.identity(f) == prior["fit"] and o.identity(c) == prior["calibrate"]
    assert not np.intersect1d(f["host"], c["host"]).size
    csr = o.check_csr(fit_tape, f)
    assert csr["entries"] == prior["csr"]["entries"]
    perm = np.random.Generator(np.random.PCG64(o.ORDER_SEED)).permutation(np.flatnonzero(f["valid"]))
    assert hashlib.sha256(perm.astype("<i8").tobytes()).hexdigest() == prior["order_hash"]
    selected = prior["selected"]
    assert selected in o.RATES and prior["setup"]["rates"] == o.RATES
    assert len(prior["trace"]) == o.STEPS
    locked_rate = o.RATES[selected]
    coefs, first, second, shadow = [{k:np.zeros(14) for k in o.MATCHED} for _ in range(4)]
    trace, checkpoints = [], {}
    drift = dict(coefficients=0., risk=0., step_summaries=0., relative_rate=0.)

    def checkpoint(j):
        rows = {name:dict(beta=v.tolist(), fit=float(o.forecast(f,v)[0].mean()),
                          calibrate=float(o.forecast(c,v)[0].mean())) for name,v in coefs.items()}
        original = prior["checkpoints"][str(j)][selected]
        beta_diff = float(np.max(abs(coefs["batch"]-original["beta"])))
        risk_diff = max(abs(rows["batch"][k]-original[k]) for k in ("fit","calibrate"))
        assert beta_diff <= COEF_TOL and risk_diff <= 1e-10
        drift["coefficients"] = max(drift["coefficients"], beta_diff)
        drift["risk"] = max(drift["risk"], risk_diff)
        checkpoints[str(j)] = rows

    checkpoint(0)
    for step, idx in enumerate(np.array_split(perm, o.STEPS), 1):
        B = o.Batch(f, fit_tape, idx)
        stamp = prior["trace"][step-1]
        assert (stamp["step"], stamp["size"]) == (step, B.n)
        original = stamp["arms"][selected]
        assert original["scale"] == locked_rate
        target = original["kl"]
        record = {}
        for name in o.MATCHED:
            beta = coefs[name]
            grad, score, t, g, complement = B.update_inputs(beta)
            ray = o.Ray(B, t, g, complement)
            feeds = dict(batch=grad**2, empirical=B.X2.T @ (score**2)/B.n)
            feeds.update({k:B.X2.T @ v/B.n for k,v in ray.fi.items()})
            first[name] = o.B1*first[name]+(1-o.B1)*grad
            second[name] = o.B2*second[name]+(1-o.B2)*feeds[name]
            m = first[name]/(1-o.B1**step)
            direction = -m/(np.sqrt(second[name]/(1-o.B2**step))+o.EPS)
            if name == "batch":
                shared = {}
                for alt in o.MATCHED:
                    shadow[alt] = o.B2*shadow[alt]+(1-o.B2)*feeds[alt]
                    shared[alt] = -m/(np.sqrt(shadow[alt]/(1-o.B2**step))+o.EPS)
                token = shared["token"]
                angles = {k:float(np.degrees(np.arccos(np.clip(
                    (d @ token)/(np.linalg.norm(d)*np.linalg.norm(token)), -1., 1.))))
                    for k,d in shared.items() if k != "token"}
                assert np.isfinite(list(angles.values())).all()
            shift = B.X @ direction
            try:
                solved, stable, steps = solve(ray, shift, target)
            except ValueError as error:
                raise ValueError(f"step {step}, arm {name}: {error}") from error
            if name == "batch":
                rate_error = abs(solved/locked_rate-1)
                assert rate_error < RATE_TOL, (rate_error, solved, locked_rate)
                drift["relative_rate"] = max(drift["relative_rate"], rate_error)
                rate = locked_rate
            else:
                rate = solved
            delta = rate*direction
            beta += delta
            post = B.offset + B.X @ beta
            assert np.isfinite(beta).all() and np.max(abs(post)) <= MAX_ABS_LOGIT+1e-9
            actual = ray.direct(post-t, 1.)
            residual = abs(actual/target-1)
            assert residual <= TARGET_TOL and abs(actual-stable) <= 1e-12+1e-8*target, (step,name,residual)
            summary = dict(grad_norm=float(np.linalg.norm(grad)), parameter_step=float(np.linalg.norm(delta)),
                logit_rms=float(rate*np.sqrt(np.mean(shift**2))), gradient_dot_step=float(grad@delta))
            if name == "batch":
                err = max(abs(summary[k]-original[k]) for k in summary)
                assert err < 1e-9
                drift["step_summaries"] = max(drift["step_summaries"], err)
            record[name] = dict(**summary, estimated_scale=solved, scale=rate, kl=actual,
                residual=residual, iterations=steps, max_logit=float(np.max(abs(post))),
                **{k:float(v.mean()) for k,v in ray.fi.items()})
        trace.append(dict(step=step, size=B.n, target=target, arms=record, angle_to_token_degrees=angles))
        if step in o.AGES:
            checkpoint(step)
    return dict(selected=selected, stats=stats, order_hash=prior["order_hash"],
                checkpoints=checkpoints, trace=trace, drift=drift, csr=csr)


def evaluate(tape, frozen, old):
    r, _ = o.dataset(tape, frozen["stats"])
    assert o.identity(r) == old["diagnostic"]
    _, ids = np.unique(r["host"], return_inverse=True)
    ids = ids.reshape(-1)
    def sums(x):
        return np.bincount(ids, weights=x).tolist()
    hit = r["hit"]
    counts = {k:list(map(int,sums(v))) for k,v in
              (("all",np.ones_like(hit)),("hit",hit),("miss",~hit),("valid",r["valid"]))}
    result, drift = {}, 0.
    for step in o.AGES:
        key = str(step)
        prev = old["scores"][key]
        assert counts == prev["counts"]
        losses = {}
        for name in o.MATCHED:
            beta = np.asarray(frozen["checkpoints"][key][name]["beta"])
            token, event, mass = o.forecast(r, beta)
            losses[name] = dict(token=sums(token), event=sums(event), conditional=sums(token-event),
                hit=sums(token*hit), miss=sums(token*(~hit)), brier=sums((mass-hit)**2))
        for metric, value in losses["batch"].items():
            gap = np.subtract(value,prev["losses"]["tuned"][metric])/counts["all"]
            drift = max(drift,float(np.max(abs(gap))))
        assert drift <= 1e-9
        result[key] = dict(counts=counts, losses=losses)
    return result, drift
