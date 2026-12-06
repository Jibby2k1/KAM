"""Independent numerical fixture for a binary signal with fixed cache dose."""
from math import isclose, log

BACKGROUND = .2
DOSE = .6


def loss(p, r):
    return -p * log(r) - (1 - p) * log(1 - r)


def predicted_share(p):
    total = 2 * BACKGROUND + DOSE
    proposed = (p * total - BACKGROUND) / DOSE
    w = min(1., max(0., proposed))
    return (BACKGROUND + DOSE * w) / total


def test():
    lower, upper = predicted_share(0.), predicted_share(1.)
    for p in (.05, .2, .33, .5, .67, .8, .95):
        best = predicted_share(p)
        assert all(loss(p, best) <= loss(p, lower + (upper - lower) * i / 500) + 1e-14
                   for i in range(501))
    h = .8
    constant = loss(.5, .5)
    oracle = loss(h, predicted_share(h))
    gains = []
    for accuracy in (.5, .6, .75, 1.):
        posterior = accuracy * h + (1 - accuracy) * (1 - h)
        calibrated = predicted_share(posterior)
        gain = constant - loss(posterior, calibrated)
        gains.append(gain)
        print(f"signal accuracy {accuracy:.2f}, conditional target share {posterior:.2f}, "
              f"log loss saved {gain:.6f} nats")
    assert gains[0] == 0. and gains == sorted(gains)
    assert isclose(gains[-1], constant - oracle, abs_tol=1e-14)


if __name__ == "__main__":
    test()
