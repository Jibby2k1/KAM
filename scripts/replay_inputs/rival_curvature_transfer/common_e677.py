"""Exact rational score geometry and bounded interval helpers for E677."""

from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path


STUDY = "kam-e677-rival-transfer-v1"
PANEL_COUNT = 12
GADGETS = 8
COMMON = {"zero": (F(0), F(0)), "shared": (F(1, 16), F(0))}
CURVATURE = {
    "isotropic": (F(1), F(0), F(1)),
    "aligned": (F(1), F(0), F(4)),
    "rotated": (F(52, 25), F(36, 25), F(73, 25)),
}
CAPS = {"tight": F(1, 2048), "middle": F(1, 32), "wide": F(1)}
METHODS = ("gradient", "normalized", "inverse", "hash", "fitted-oracle")
ROLES = ("plus", "complement")
TOLERANCE = F(1, 1 << 40)
ZERO = (F(0), F(0))
AXIS = (F(0), F(1))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def add(x, y):
    return x[0] + y[0], x[1] + y[1]


def sub(x, y):
    return x[0] - y[0], x[1] - y[1]


def scale(c, x):
    return c*x[0], c*x[1]


def dot(x, y):
    return x[0]*y[0] + x[1]*y[1]


def norm_sq(x):
    return dot(x, x)


def norm_one(x):
    return abs(x[0]) + abs(x[1])


def solve_mat(h, d, lam=F(0)):
    a, b, c = h
    a, c = a + lam, c + lam
    div = a*c - b*b
    x, y = d
    return ((c*x - b*y) / div, (a*y - b*x) / div)


def mul_mat(h, x):
    a, b, c = h
    return a*x[0] + b*x[1], b*x[0] + c*x[1]


def outer(x):
    return x[0]*x[0], x[0]*x[1], x[1]*x[1]


def draw(domain, panel, index, field):
    wire = f"kam-e677-v1|{domain}|{panel}|{index}|{field}".encode("ascii")
    return int.from_bytes(sha256(wire).digest()[:8], "big")


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(raw):
    return sha256(raw).hexdigest()


def read_json(path, expected=None):
    data = path.read_bytes()
    if expected is not None:
        require(digest(data) == expected, "artifact SHA mismatch")
    obj = json.loads(data)
    require(data == canonical(obj), "noncanonical artifact")
    return obj


def stage(expected):
    folder = Path(__file__).resolve().parent
    manifest = (folder / "E677_STAGE.sha256").read_bytes()
    require(digest(manifest) == expected, "stage SHA mismatch")
    names = ("PROSPECTIVE_E677.md", "common_e677.py", "fit_e677.py",
             "held_e677.py", "fixture_e677.py", "check.sh")
    rows = [row.split("  ", 1) for row in manifest.decode("ascii").splitlines()]
    require(tuple(name for _, name in rows) == names, "stage roster mismatch")
    for sha, name in rows:
        require(digest((folder / name).read_bytes()) == sha, "stage member mismatch")
    return rows[0][0]


@dataclass(frozen=True)
class Interval:
    lo: F
    hi: F

    def plus(self, other):
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def minus(self, other):
        return Interval(self.lo - other.hi, self.hi - other.lo)

    def mul(self, scalar):
        a, b = self.lo*scalar, self.hi*scalar
        return Interval(min(a, b), max(a, b))

    def sign(self):
        if self.lo > 0:
            return "positive"
        if self.hi < 0:
            return "negative"
        if self.lo == self.hi == 0:
            return "zero"
        return "uncertain"

    def view(self):
        low = round_down(self.lo)
        high = -round_down(-self.hi)
        return [str(low), str(high)]


def point(x):
    return Interval(x, x)


def round_down(x):
    return F(x * (1 << 40) // 1, 1 << 40)


def enclose_rounded(x):
    return Interval(round_down(x.lo), -round_down(-x.hi))


def sqrt_enclosure(x, bits=80):
    require(x >= 0, "negative square root")
    p, q = isqrt(x.numerator), isqrt(x.denominator)
    if p*p == x.numerator and q*q == x.denominator:
        return point(F(p, q))
    scale_factor = 1 << bits
    t = isqrt((x.numerator * scale_factor**2) // x.denominator)
    return Interval(F(t, scale_factor), F(t+1, scale_factor))


def radial_projection(d, r=F(1)):
    if d == ZERO:
        return (point(F(0)), point(F(0)))
    v = sqrt_enclosure(norm_sq(d))
    require(v.lo > 0, "normalized zero enclosure")
    reciprocal = Interval(r/v.hi, r/v.lo)
    return tuple(reciprocal.mul(x) for x in d)


def radial_solve_distance(solved, initial):
    """Euclidean radius-normalized initial versus exact fit, outward enclosure."""
    delta = tuple(point(x).minus(y) for x, y in zip(solved.center, initial, strict=True))
    # Anchor at the midpoint of the normalized initial coordinate brackets.
    mid = tuple((v.lo + v.hi) / 2 for v in delta)
    initial_error = sum((v.hi - v.lo) / 2 for v in delta)
    approx = sqrt_enclosure(norm_sq(mid))
    error = solved.error + initial_error
    return Interval(max(F(0), approx.lo-error), approx.hi+error)


@dataclass(frozen=True)
class Solution:
    lower_lambda: F
    upper_lambda: F
    center: tuple
    error: F

    @property
    def active(self):
        return self.upper_lambda > 0

    def value(self, direction, offset=F(0)):
        v = dot(direction, self.center) + offset
        e = norm_one(direction) * self.error
        return Interval(v-e, v+e)

    def wire(self):
        return {
            "lambda": [str(self.lower_lambda), str(self.upper_lambda)],
            "center": [str(x) for x in self.center],
            "euclidean_error": str(self.error),
        }


def certificate(h, d, r, lo, hi):
    require(F(0) <= lo <= hi, "cap root interval invalid")
    if lo == hi == 0:
        w = solve_mat(h, d)
        require(norm_sq(w) <= r*r, "false interior")
        require(mul_mat(h, w) == d, "inverse mismatch")
        return Solution(lo, hi, w, F(0))
    require(norm_sq(solve_mat(h, d, lo)) >= r*r >= norm_sq(solve_mat(h, d, hi)),
            "false active cap bracket")
    mid = (hi+lo)/2
    w = solve_mat(h, d, mid)
    require(add(mul_mat(h, w), scale(mid, w)) == d, "inverse mismatch")
    # ||(H+lambda I)^-1|| <= 1/(1+lo) and ||w||_2 <= ||w||_1.
    error = ((hi-lo)/2) * norm_one(w) / (1+lo)
    return Solution(lo, hi, w, error)


def trust_region(h, d, r):
    if norm_sq(solve_mat(h, d)) <= r*r:
        return certificate(h, d, r, F(0), F(0))
    lo, hi = F(0), norm_one(d)/r + 1
    for _ in range(56):
        mid = (lo+hi)/2
        excess = norm_sq(solve_mat(h, d, mid)) - r*r
        if excess == 0:
            return certificate(h, d, r, mid, mid)
        if excess > 0:
            lo = mid
        else:
            hi = mid
    return certificate(h, d, r, lo, hi)


def known_affine_zero(h, d, r, cert, direction, offset):
    if cert.value(direction, offset).sign() == "zero":
        return True
    if not cert.active:
        return False
    a, b, c = h
    dx, dy = d
    x, y = direction
    k = x*(c*dx-b*dy) + y*(a*dy-b*dx) + offset*(a*c-b*b)
    l = x*dx + y*dy + offset*(a+c)
    q = offset
    if q == l == k == 0:
        return True
    if q:
        discriminant = l*l - 4*q*k
        if discriminant < 0:
            return False
        root = sqrt_enclosure(discriminant)
        if root.lo != root.hi:
            return False
        candidates = ((-l+root.lo)/(2*q), (-l-root.lo)/(2*q))
    elif l:
        candidates = (-k/l,)
    else:
        return False
    return any(cert.lower_lambda <= t <= cert.upper_lambda
               and norm_sq(solve_mat(h, d, t)) == r*r for t in candidates)


def sum_intervals(values):
    low, high = F(0), F(0)
    for val in values:
        rounded = enclose_rounded(val)
        low += rounded.lo
        high += rounded.hi
    return Interval(low, high)
