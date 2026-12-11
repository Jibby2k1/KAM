"""Detached affine candidate heads with exact support-conditional predictive KL."""
import torch

ADAM = {'adam03': .03, 'adam01': .01, 'adam10': .10}
SOLVES = ('full', 'diagonal', 'permuted')
ARMS = (*ADAM, *SOLVES)
DIM = 6
TOL = 1e-5


def scatter(value, rows, count):
    return value.new_zeros((count, *value.shape[1:])).index_add(0, rows, value)


def tilted(prob, shift, row, n):
    """Return conditional probabilities and log normalizers, including empty rows."""
    maxima = shift.new_full((n,), -torch.inf).scatter_reduce_(0, row, shift, reduce='amax')
    maxima = torch.where(torch.isfinite(maxima), maxima, 0.)
    value = prob * torch.exp(shift - maxima[row])
    totals = scatter(value, row, n)
    return value / totals[row], maxima + torch.where(totals > 0, totals, 1.).log()


class Batch:
    def __init__(self, panel):
        self.data = panel
        self.x = panel.features[:, :DIM].detach().double()
        self.n, self.row = len(panel.mass), panel.row
        self.mass = panel.mass.detach()
        self.base = panel.corrected.detach() / self.mass[self.row]
        assert torch.isfinite(self.x).all() and (self.base > 0).all()
        torch.testing.assert_close(scatter(self.base, self.row, self.n),
                                   (self.mass > 0).double(), rtol=0, atol=2e-12)

    def conditional(self, theta):
        return tilted(self.base, self.x @ theta, self.row, self.n)[0]

    def gold(self, theta):
        p = self.data
        q = self.conditional(theta)
        value = torch.where(p.hit, self.mass * q[p.gold_index], p.gold_base)
        assert torch.equal(value[~p.hit], p.native[~p.hit])
        assert torch.isfinite(value).all() and (value > 0).all()
        return value

    def geometry(self, q):
        means = scatter(self.x * q[:, None], self.row, self.n)
        hits = self.data.hit
        grad = (means[hits] - self.x[self.data.gold_index[hits]]).sum(0) / self.n
        residual = self.x - means[self.row]
        weights = q * self.mass[self.row]
        fisher = residual.T @ (residual * weights[:, None]) / self.n
        return grad, fisher

    def movement(self, q, direction):
        s = self.x @ direction
        expected = scatter(q * s, self.row, self.n)
        def kl(scale):
            log_z = tilted(q, scale * s, self.row, self.n)[1]
            return ((log_z - scale * expected) * self.mass).mean()
        return kl

    def match(self, q, direction, fisher, target):
        # Positive-ray KL of an exponential tilt is convex. Its derivative at 0 vanishes.
        predicted = (direction @ fisher @ direction) * .5
        assert predicted > 0 and target > 0
        shift = direction * (target / predicted).sqrt()
        kl = self.movement(q, shift)
        lo, hi = target.new_zeros(()), target.new_tensor(2.)
        for _ in range(12):
            if kl(hi) >= target:
                break
            hi = hi * 2
        else:
            raise RuntimeError("Unable to bracket the Adam KL")
        for _ in range(24):
            mid = (lo + hi) / 2
            low = kl(mid) < target
            lo, hi = torch.where(low, mid, lo), torch.where(low, hi, mid)
        return shift * ((lo + hi) / 2)


class Heads:
    def __init__(self, device):
        self.theta = {k: torch.zeros(DIM, device=device, dtype=torch.float64) for k in ARMS}
        self.m = {k: torch.zeros_like(t) for k,t in self.theta.items()}
        self.v = {k: torch.zeros_like(t) for k,t in self.theta.items()}
        self.age = 0

    @torch.no_grad()
    def step(self, data):
        self.age += 1
        record = {}
        for k, t in self.theta.items():
            q = data.conditional(t)
            grad, f = data.geometry(q)
            self.m[k].mul_(.9).add_(grad, alpha=.1)
            first = self.m[k] / (1 - .9 ** self.age)
            if k in ADAM:
                self.v[k].mul_(.999).addcmul_(grad, grad, value=.001)
                second = self.v[k] / (1 - .999 ** self.age)
                update = -ADAM[k] * first / (second.sqrt() + 1e-8)
            else:
                perm = f.roll((1,1), (0,1))
                mat = {'full':f, 'diagonal':f.diag().diag(), 'permuted':perm}[k]
                damp = .01 * f.diag().mean() + 1e-8
                direction = torch.linalg.solve(mat + damp * torch.eye(
                    DIM, device=t.device, dtype=t.dtype), -first)
                update = data.match(q, direction, f, target)
            # Recompute the realized shift, including floating-point addition.
            nxt = t + update
            actual = data.movement(q, nxt - t)(1.)
            assert torch.isfinite(actual) and actual > 0
            if k == 'adam03':
                target = actual
            if k in SOLVES:
                assert (actual / target - 1).abs() <= TOL, (k, actual, target)
            record[k] = float(actual)
            self.theta[k] = nxt
        return record
