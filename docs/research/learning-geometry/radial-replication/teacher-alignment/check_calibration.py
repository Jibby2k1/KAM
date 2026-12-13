"""CPU-only checks for calibration.py, including replay against archived raw evaluator."""
import math
import numpy as np
import torch as t
from calibration import evaluate, solve
from base import evaluate_arm, make, digest

t.set_num_threads(1)
t.use_deterministic_algorithms(True)
def binary(k):
    y = t.zeros(2,50,dtype=t.long)
    y.flatten()[:k] = 1
    return solve(t.tensor([0.,1.],dtype=t.double).expand(2,50,2), y)
assert binary(25)[0] == .5 and binary(95)[0] == 2.
d = binary(75)
assert abs(d[0] - math.log(3)) <= .75 / 4096
assert d[4] < 0 < d[5] and d[2] < d[1]
assert abs(d[3] - (1 / (1 + math.exp(-d[0])) - .75)) < 1e-12
assert solve(t.zeros(2,2,2),t.zeros(2,2,dtype=t.long))[0] == 1
print("Analytic binary interior optimum, derivative, endpoints and flat case passed.")
t.manual_seed(48012)
w = t.randint(0,2046,(128,17))
a = w[:,:-1] % 2 == 0
for arch in ("dot","radial"):
    m = make(192, arch, 47011, "cpu")
    m.flag = t.nn.Parameter(t.randn(192))
    probe = t.nn.Linear(192,1)
    before = digest(m.parameters())
    rng = t.get_rng_state()
    r = evaluate(m, probe, [(w,a)], (w.flip(0), a.flip(0)))
    assert t.equal(rng, t.get_rng_state()) and before == digest(m.parameters())
    np.testing.assert_array_equal(r["eval_0"],evaluate_arm(m,probe,[w,a,a,a],"L"))
    np.testing.assert_array_equal(r["eval_0"][:,1:4],r["cal_0"][:,1:4])
    ent, rms, peak, npeak, gap, ent2, peak2, npeak2 = r["stats_0"].T
    assert (ent >= 0).all() and (ent <= math.log(2046)).all()
    assert (gap >= 0).all() and (rms > 0).all()
    assert (peak >= 1 / 2046).all() and (peak <= 1).all()
    for v, key in [(npeak+gap,"eval_0"),(npeak2+r["scale"]*gap,"cal_0")]:
        np.testing.assert_allclose(v.reshape(-1,32).mean(1), r[key][:,0]/512, rtol=0, atol=1e-6)
    print(arch, "exact raw replay, NLL identities, ranking, moments, RNG and parameters passed.")
