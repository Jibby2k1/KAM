"""CPU optimizer pilot for a frozen two-component token law. All computations in float64."""
import hashlib

import numpy as np
from scipy.special import expit, logit
import matched_gate as gate

MATCHED = ("batch", "empirical", "event", "complete", "token")
RATES = {"adam003": .003, "adam010": .01, "adam030": .03, "adam100": .1}
ARMS = (*MATCHED, *RATES)
AGES = (0, 8, 32, 128)
STEPS, ORDER_SEED = 128, 731940
TARGET, REL_TOL = 2e-6, 1e-5
B1, B2, EPS = .9, .999, 1e-8


def dataset(tape, stats=None):
    r = gate._read(tape)
    ok = r["valid"]
    host = r["host"] = np.asarray(tape["host"])
    assert host.shape == ok.shape and host.dtype.kind in "iu" and ok.any()
    if stats is None:
        raw = gate._raw({k: r[k][ok] for k in ("z", "x")})
        stats = dict(mean=raw.mean(0).tolist(), scale=raw.std(0).clip(min=1e-6).tolist())
    r["X"] = np.ascontiguousarray(gate._design(r, stats))
    r["offset"] = logit(np.where(ok, r["a0"], .5))
    r["outside"] = expit(-r["x"][:, 0])
    return r, stats


def identity(r):
    h = hashlib.sha256()
    for key in ("host", "valid", "hit"):
        h.update(np.asarray(r[key], dtype="<i8").tobytes())
    return dict(rows=len(r["host"]), hosts=len(np.unique(r["host"])),
                eligible=int(r["valid"].sum()), role_digest=h.hexdigest())


def check_csr(tape, f):
    ptr, p, h = (tape[k] for k in ("rowptr", "pin", "hin"))
    assert ptr.dtype == np.int64 and p.dtype == h.dtype == np.float64
    assert ptr.shape == (len(f["b"])+1,) and p.shape == h.shape == (ptr[-1],)
    assert ptr[0] == 0 and (np.diff(ptr) >= 0).all() and (np.diff(ptr)[f["valid"]] > 0).all()
    assert (p > 0).all() and (h > 0).all() and np.isfinite(p).all() and np.isfinite(h).all()
    nonempty = np.diff(ptr) > 0
    p_total = np.add.reduceat(p, ptr[:-1][nonempty])
    h_total = np.add.reduceat(h, ptr[:-1][nonempty])
    np.testing.assert_allclose(p_total, f["b"][nonempty], atol=1e-10, rtol=0)
    np.testing.assert_allclose(h_total, 1., atol=1e-10, rtol=0)
    return dict(entries=len(p), bytes=ptr.nbytes+p.nbytes+h.nbytes, max_native_error=float(abs(p_total-f["b"][nonempty]).max()),
                max_inside_error=float(abs(h_total-1).max()))


class Batch:
    """Gather a sparse shuffled batch once and share it across all candidate directions."""
    def __init__(self, f, tape, idx):
        start, stop = tape["rowptr"][idx], tape["rowptr"][idx+1]
        lengths = stop-start
        assert (lengths > 0).all() and f["valid"][idx].all()
        self.begin = np.cumsum(lengths)-lengths
        self.row = np.repeat(np.arange(len(idx)), lengths)
        pos = np.arange(len(self.row)) + (start-self.begin)[self.row]
        self.p, self.h = tape["pin"][pos], tape["hin"][pos]
        self.diff = self.h-self.p
        self.X = f["X"][idx]
        self.X2 = self.X**2
        self.b, self.bo = f["b"][idx], f["outside"][idx]
        self.offset = f["offset"][idx]
        self.py, self.hy = f["p"][idx], f["h"][idx]
        self.n = len(idx)
        assert np.allclose(self.b+self.bo, 1., atol=2e-12, rtol=0)

    def pool(self, values):
        return np.add.reduceat(values, self.begin)

    def update_inputs(self, beta):
        t = self.offset + self.X @ beta
        g, c = expit(t), expit(-t)
        score = g - g*self.hy/(c*self.py+g*self.hy)
        return (self.X.T @ score)/self.n, score, t, g, c


class Ray:
    """Full-law Fisher and KL along a direction. Only the support needs per-word work."""
    def __init__(self, batch, t, g, c):
        B = self.B = batch
        self.t, self.g, self.c = t, g, c
        self.q = c[B.row]*B.p + g[B.row]*B.h
        self.rho = B.diff/self.q
        self.energy = B.diff*self.rho
        complete = g*c
        event = g*g*c*B.bo/(g+c*B.b)
        token = complete**2*B.pool(self.energy) + g*g*c*B.bo
        assert (event >= 0).all() and (event <= token+1e-10).all() and (token <= complete+1e-10).all()
        self.fi = dict(event=event, complete=complete, token=token)

    def cost(self, shift, length):
        """Exact KL and derivative. Linear terms in d-log1p(d) cancel by normalization."""
        B = self.B
        t = self.t + length*shift
        g, c = expit(t), expit(-t)
        dg = np.where(self.t > 0, self.c-c, g-self.g)
        d = dg[B.row]*self.rho
        ratio = 1+d
        if ratio.min() < 1e-7:
            # Resolve near cancellation by recomputing these ratios from positive laws.
            near = ratio < 1e-7
            i = B.row[near]
            ratio[near] = (c[i]*B.p[near]+g[i]*B.h[near])/self.q[near]
            with np.errstate(divide="ignore", invalid="ignore"):
                phi = d - np.log1p(d)
            phi[near] = ratio[near]-1-np.log(ratio[near])
        else:
            phi = d - np.log1p(d)
        log_ratio_out = np.logaddexp(0., self.t) - np.logaddexp(0., t)
        outside = self.c*B.bo*(np.expm1(log_ratio_out)-log_ratio_out)
        value = (self.q @ phi + outside.sum())/B.n
        speed = dg * g * shift
        derivative = (speed @ (c*B.pool(self.energy/ratio) + B.bo))/B.n
        return float(value), float(derivative)

    def direct(self, shift, length):
        """Independent ordinary KL sum for the accepted step."""
        B = self.B
        logit_new = self.t + length*shift
        qnew = expit(-logit_new)[B.row]*B.p + expit(logit_new)[B.row]*B.h
        old_out, new_out = self.c*B.bo, expit(-logit_new)*B.bo
        return float((self.q @ np.log(self.q/qnew) + old_out @ np.log(old_out/new_out))/B.n)

    def match(self, shift):
        quadratic = float(self.fi["token"] @ (shift**2)/self.B.n)
        assert quadratic > 0 and np.isfinite(quadratic)
        lo, hi = 0., np.inf
        length = np.sqrt(2*TARGET/quadratic)
        for i in range(1, 61):
            kl, slope = self.cost(shift, length)
            assert np.isfinite(kl) and np.isfinite(slope) and slope >= 0
            if abs(kl/TARGET-1) < REL_TOL/10:
                direct = self.direct(shift, length)
                assert abs(direct/TARGET-1) < REL_TOL and abs(direct-kl) < 1e-12
                return float(length), dict(kl=direct, residual=abs(direct/TARGET-1),
                    stable_discrepancy=abs(direct-kl), iterations=i, quadratic=quadratic)
            if kl < TARGET:
                lo = length
            else:
                hi = length
            upper = min(hi, 2*length)
            proposal = length + (TARGET-kl)/slope if slope > 0 else np.inf
            length = proposal if lo < proposal < upper else ((lo+hi)/2 if np.isfinite(hi) else upper)
        raise RuntimeError("could not match the KL budget")


def forecast(r, beta):
    # No deployment clipping or shrinkage. Degenerate supports retain stock.
    ok = r["valid"]
    t = r["offset"] + r["X"] @ beta
    g, c = expit(t), expit(-t)
    prob = np.where(ok, c*r["p"] + g*r["h"], r["stock"])
    mass = np.where(ok, g + c*r["b"], r["s"])
    event = np.where(ok, np.where(r["hit"], mass, c*r["outside"]), 1.)
    assert ((prob > 0) & (event > 0) & (prob <= event + 2e-12)).all()
    return -np.log(prob), -np.log(event), mass


def train(fit_tape, cal_tape):
    f, stats = dataset(fit_tape)
    c, _ = dataset(cal_tape, stats)
    assert not np.intersect1d(f["host"], c["host"]).size
    csr = check_csr(fit_tape, f)
    perm = np.random.Generator(np.random.PCG64(ORDER_SEED)).permutation(np.flatnonzero(f["valid"]))
    assert len(perm) >= STEPS
    coefs, first, second = [{a: np.zeros(14) for a in ARMS} for _ in range(3)]
    checkpoints, trace = {}, []
    shadow = {a: np.zeros(14) for a in MATCHED}

    def checkpoint(j):
        checkpoints[str(j)] = {
            name: dict(beta=v.tolist(), fit=float(forecast(f,v)[0].mean()),
                       calibrate=float(forecast(c,v)[0].mean())) for name,v in coefs.items()}

    checkpoint(0)
    for step, idx in enumerate(np.array_split(perm, STEPS), 1):
        B = Batch(f, fit_tape, idx)
        record = {}
        for arm in ARMS:
            beta = coefs[arm]
            grad, score, t, g, complement = B.update_inputs(beta)
            ray = Ray(B, t, g, complement)
            feeds = dict(batch=grad**2, empirical=B.X2.T @ (score**2)/B.n)
            for key in ("event", "complete", "token"):
                feeds[key] = B.X2.T @ ray.fi[key] / B.n
            feed = feeds[arm] if arm in MATCHED else feeds["batch"]
            first[arm] = B1*first[arm] + (1-B1)*grad
            second[arm] = B2*second[arm] + (1-B2)*feed
            m, v = first[arm]/(1-B1**step), second[arm]/(1-B2**step)
            direction = -m/(np.sqrt(v)+EPS)
            if arm == "batch":
                shared = {}
                for name in MATCHED:
                    shadow[name] = B2*shadow[name] + (1-B2)*feeds[name]
                    shared[name] = -m / (np.sqrt(shadow[name]/(1-B2**step)) + EPS)
                np.testing.assert_array_equal(direction, shared["batch"])
                def angle(u, w):
                    cosine = (u @ w) / (np.linalg.norm(u) * np.linalg.norm(w))
                    return float(np.degrees(np.arccos(np.clip(cosine, -1., 1.))))
                angles = {a:angle(shared[a], shared["token"]) for a in MATCHED if a != "token"}
            shift = B.X @ direction
            if arm in MATCHED:
                rate, info = ray.match(shift)
            else:
                rate, info = RATES[arm], {}
            delta = rate * direction
            beta += delta
            assert np.isfinite(beta).all()
            # Test movement again using the post-update parameters.
            post = B.offset + B.X @ beta
            realized = ray.direct(post-t, 1.)
            assert np.isfinite(realized) and realized >= -1e-13
            if arm in MATCHED:
                assert abs(realized/TARGET-1) <= REL_TOL and abs(realized-info["kl"]) < 1e-12
                info.update(residual=abs(realized/TARGET-1))
            info.update(kl=realized, **{k:float(val.mean()) for k,val in ray.fi.items()})
            posterior = g - score
            curvature = ray.fi["complete"] - posterior*(1-posterior)
            eps_fraction = EPS/(np.sqrt(v)+EPS)
            record[arm] = dict(**info, scale=rate, grad_norm=float(np.linalg.norm(grad)),
                parameter_step=float(np.linalg.norm(delta)), logit_rms=float(rate*np.sqrt(np.mean(shift**2))),
                gradient_dot_step=float(grad @ delta), feed_mean=float(feed.mean()),
                empirical_score2=float(np.mean(score**2)), negative=float(np.mean(curvature < 0)),
                eps_fraction_max=float(eps_fraction.max()), observed_curvature=float(curvature.mean()))
        trace.append(dict(step=step, size=B.n, arms=record, angle_to_token_degrees=angles))
        if step in AGES:
            checkpoint(step)
    selected = min(RATES, key=lambda a: checkpoints[str(STEPS)][a]["calibrate"])
    return dict(order_hash=hashlib.sha256(perm.astype("<i8").tobytes()).hexdigest(),
        setup=dict(order_seed=ORDER_SEED, steps=STEPS, target=TARGET, rel_tol=REL_TOL,
                   beta1=B1, beta2=B2, epsilon=EPS, rates=RATES),
        fit=identity(f), calibrate=identity(c), stats=stats, csr=csr, selected=selected,
        checkpoints=checkpoints, trace=trace)


def evaluate(tape, frozen):
    r, _ = dataset(tape, frozen["stats"])
    _, ids = np.unique(r["host"], return_inverse=True)
    ids = ids.reshape(-1)
    def sums(v):
        return np.bincount(ids, weights=v).tolist()
    hit = r["hit"]
    counts = {k: list(map(int, sums(arr))) for k,arr in
              [("all", np.ones_like(hit)), ("hit", hit), ("miss", ~hit), ("valid", r["valid"])]}
    scores = {}
    for step in AGES:
        weights = frozen["checkpoints"][str(step)]
        losses = {}
        for arm in ARMS:
            loss, event, mass = forecast(r, np.asarray(weights[arm]["beta"]))
            losses[arm] = dict(token=sums(loss), event=sums(event), conditional=sums(loss-event),
                hit=sums(loss*hit), miss=sums(loss*(~hit)), brier=sums((mass-hit)**2))
        losses["tuned"] = losses[frozen["selected"]]
        scores[str(step)] = dict(counts=counts, losses=losses)
    return scores, identity(r)
