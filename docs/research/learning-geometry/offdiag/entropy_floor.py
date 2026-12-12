"""Information lost when the rotated score has zero sign contrast, in millinats.

The pointwise bound applies even if the score can choose a separate model at
each magnitude pair. Pooling across pairs also gives the optimum in the
restricted polynomial class for the exchangeable native training law.
"""
import numpy as np


def entropy(p):
    return -p*np.log(p) - (1-p)*np.log1p(-p)


def bounds(order):
    # Conditional entropy is identical at h = ±1 by complement symmetry.
    nodes, weights = np.polynomial.legendre.leggauss(order)
    w = np.outer(weights, weights)/4
    xy = np.multiply.outer(1+.5*nodes, 1+.5*nodes)
    p = 1/(1+np.exp(-.6-xy))
    n = 1/(1+np.exp(-.6+xy))
    m = (p+n)/2
    bayes = np.sum(w*(entropy(p)+entropy(n))/2)
    by_rectangle = np.sum(w*entropy(m))
    mean = np.sum(w*m)
    pooled = entropy(mean)
    np.testing.assert_allclose(np.sum(w*(m-mean)), 0, atol=1e-13)
    # Exchange symmetry cancels the remaining uv term after sign averaging.
    sq = (1+.5*nodes)**2
    uv = (sq[None,:]-sq[:,None])/2
    np.testing.assert_allclose(np.sum(w*(m-mean)*uv), 0, atol=1e-13)
    return np.array([1000*(by_rectangle-bayes), 1000*(pooled-bayes), mean])


if __name__ == "__main__":
    low, high = bounds(12), bounds(48)
    np.testing.assert_allclose(low, high, rtol=1e-11, atol=1e-11)
    print("Sign information, pooled floor (millinats) and pooled probability at history +1")
    print(high)
