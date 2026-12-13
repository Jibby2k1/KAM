"""Frozen prefix gate. Both inputs must be calibrated causal log distributions.

Cache features per chunk on dev along with the two true-token log probabilities.
Only fit() reads those labels. Apply the returned ten numbers unchanged on each
panel. The shifted control must be fit separately with shift(X) on development
only. Evaluate both gates on the same aligned features for each prefix.
"""
import math
import numpy as np
import torch as t
from torch.nn.functional import logsigmoid

L2 = 1e-3
FLOOR = 1e-6


def _check(logneural, logcount):
    if (logneural.shape != logcount.shape or logneural.ndim < 2 or
            logneural.shape[-1] < 2 or logneural.device != logcount.device):
        raise ValueError("Expected matching [..., vocabulary] log probabilities")


@t.no_grad()
def features(logneural, logcount):
    """Nats, ordered H(neural), H(count), Jensen-Shannon divergence.

    Reduce only the vocabulary axis. No pooling across positions or windows.
    Use finite full-support log probabilities, as in the smoothed count model.
    """
    _check(logneural, logcount)
    n, c = logneural.double(), logcount.double()
    def entropy(u):
        p = u.exp()
        if not ((p.sum(-1) - 1).abs() <= (1e-10 if original64 else 1e-5)).all():
            raise ValueError("Expected normalized log probabilities")
        return -(p * u).sum(-1)
    original64 = logneural.dtype == logcount.dtype == t.float64
    hn, hc = entropy(n), entropy(c)
    js = entropy(t.logaddexp(n, c) - math.log(2)) - .5 * (hn + hc)
    X = t.stack([hn, hc, js], dim=-1)
    if not t.isfinite(X).all():
        raise ValueError("Non-finite log probabilities")
    return X


def shift(X):
    """Move each feature vector to the next window at the same position.

    Blocks are anchored at window zero. Call on the dev set or aligned
    batches of 32 windows. A final shorter block must have at least two rows.
    Never shift labels, token distributions or individual timesteps.
    """
    if X.ndim != 3 or X.shape[-1] != 3 or len(X) < 2 or len(X) % 32 == 1:
        raise ValueError("Need [windows, time, 3] without singleton blocks")
    if isinstance(X, t.Tensor):
        return t.cat([u.roll(1, 0) for u in X.split(32)], 0)
    return np.concatenate([np.roll(X[i:i+32], 1, axis=0)
                           for i in range(0, len(X), 32)], axis=0)


def _objective(b, A, n, c, derivatives=True):
    # Gradient in log-odds is gate probability minus posterior responsibility.
    z = A @ b
    loss = -np.logaddexp(n - np.logaddexp(0., -z), c - np.logaddexp(0., z)).mean()
    loss += .5 * L2 * (b @ b)
    if not derivatives:
        return loss
    w = np.exp(-np.logaddexp(0., -z))
    r = np.exp(-np.logaddexp(0., -(z + (n - c))))
    grad = (A.T @ (w-r)) / len(A) + L2*b
    h = w*(1-w) - r*(1-r)
    hess = (A.T @ (h[:, None] * A)) / len(A) + L2*np.eye(4)
    return loss, grad, hess


def fit(X, neural_y, count_y):
    """Fit on cached dev arrays [...,3], [...], [...]. No full vocab needed.

    Return [mean(3), population scale(3), intercept, slopes(3)] in float64.
    Minimize mean mixture NLL plus 0.0005 times squared coefficient norm,
    including intercept. Zero start, damped Newton with Armijo backtracking.
    This loss need not be convex. The solver checks stationarity, not global
    optimality. No hyperparameter choice or tuning on evaluation inputs.
    """
    X, n, c = (np.asarray(v, dtype=np.float64) for v in (X, neural_y, count_y))
    if not n.size or n.shape != c.shape or X.shape != (*n.shape, 3):
        raise ValueError("Expected matching dev arrays")
    if (not all(np.isfinite(v).all() for v in (X,n,c))
            or max(n.max(),c.max()) > 1e-6):
        raise ValueError("Invalid dev features or target log probabilities")
    X = X.reshape(-1, 3)
    n, c = n.ravel(), c.ravel()
    mean = X.mean(0)
    scale = np.maximum(X.std(0), FLOOR)
    A = np.column_stack((np.ones(len(n)), (X - mean) / scale))
    b = np.zeros(4)
    for _ in range(100):
        value, g, H = _objective(b, A, n, c)
        if np.max(np.abs(g)) <= 1e-8:
            return np.concatenate((mean, scale, b))
        ridge = max(0., L2 - np.linalg.eigvalsh(H)[0])
        d = np.linalg.solve(H + ridge*np.eye(4), g)
        for j in range(50):
            step = 2.**(-j)
            trial = b - step*d
            if _objective(trial, A, n, c, False) <= value - 1e-4*step*(g @ d):
                b = trial
                break
        else:
            raise RuntimeError("Gate line search failed")
    raise RuntimeError("Gate did not reach gradient tolerance")


def _odds(X, model):
    X = t.as_tensor(X, dtype=t.float64)
    m = t.as_tensor(model, dtype=t.float64, device=X.device)
    if X.shape[-1] != 3 or m.shape != (10,) or not (m[3:6] >= FLOOR).all():
        raise ValueError("Expected three features and one frozen gate")
    z = m[6] + (((X - m[:3]) / m[3:6]) * m[7:]).sum(-1)
    if not t.isfinite(z).all():
        raise ValueError("Invalid gate parameters or features")
    return z


@t.no_grad()
def weight(X, model):
    """Neural probability weight per prefix. Use logmix for actual scoring."""
    return _odds(X, model).sigmoid()


@t.no_grad()
def logmix(logneural, logcount, X, model):
    """Normalized log mixture, retaining small components even at extreme odds."""
    _check(logneural, logcount)
    z = _odds(X, model).to(logneural.device)
    if z.shape != logneural.shape[:-1]:
        raise ValueError("Features must match every prefix")
    return t.logaddexp(logneural.double() + logsigmoid(z)[..., None],
                       logcount.double() + logsigmoid(-z)[..., None])
