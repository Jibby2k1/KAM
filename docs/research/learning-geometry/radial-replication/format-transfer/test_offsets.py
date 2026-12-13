"""CPU fixture against direct softmax scores and the earlier binary calibration."""
import numpy as np
import torch as t
import offsets
from train import make

t.set_num_threads(1)
t.use_deterministic_algorithms(True)
t.manual_seed(726)
cnt = np.load("freq.npy")
rare = cnt < 10
sham = np.zeros(2046, bool)
sham[np.random.default_rng(48617).choice(2046, size=208, replace=False)] = True
f = np.stack((rare, sham, 1 - np.log1p(cnt) / np.log1p(cnt.max())))
features = t.from_numpy(f)
w = t.randint(2046, (67, 9))
a = w[:, 1:] % 3 == 0
y = w[:, 1:]
beta = 1.127
for arch in ("dot", "radial"):
    m = make(192, arch, 12, "cpu")
    m.flag = t.nn.Parameter(t.randn(192))
    probe = t.nn.Linear(192, 1)
    state = t.get_rng_state()
    out, diag = offsets.fit(m, probe, (w, a), beta)
    assert out.dtype == t.float64 and out.shape == (4, 2046)
    assert diag.shape == (3, 4)
    assert t.equal(state, t.get_rng_state())
    assert t.count_nonzero(out[0]) == 0
    prev = {}
    offsets.partition.measure(m, probe, [], (w, a), beta, prev, 2048)
    np.testing.assert_array_equal(diag[0], prev["bias2048"])
    with t.no_grad():
        z = t.cat([(offsets.forward(m, probe, v, b)[1] * beta).double()
                   for v, b in zip(w.split(64), a.split(64))])
    for i, feature in enumerate(features):
        coef, obs, before, after = diag[i]
        assert -10 < coef < 10
        t.testing.assert_close(out[i+1], coef * feature, atol=1e-13, rtol=0)
        direct = lambda v: ((z + v * feature).softmax(-1) * feature).sum(-1).mean().item()
        np.testing.assert_allclose([obs, before, after],
                                   [feature[y].mean().item(), direct(0), direct(coef)],
                                   rtol=0, atol=1e-12)
        assert abs(after - obs) < 1e-10
    print(arch, "Exact R replay, all direct feature means, offset order and RNG passed.")
for target, value in [(1., 10.), (0., -10.)]:
    diag = offsets.continuous(t.ones(2, 2, dtype=t.double)/2, t.arange(2, dtype=t.double), target)
    assert diag[0] == value
print("Both continuous endpoints passed.")
