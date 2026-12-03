from types import SimpleNamespace
import json

import numpy as np

from operator_e753 import principal_roles

p = np.full(4, .25)
keys = np.array([[-1.], [-1.], [1.], [1.]])
orthogonal = np.array([-1., 1., -1., 1.])
invisible = np.array([-1., 1., 1., -1.])
v = np.column_stack((2 * keys[:, 0], 3 * orthogonal))
chart = SimpleNamespace(scores=keys, query_lifts=np.ones((1, 1)))
directions, norms = principal_roles(keys, p, v, np.eye(2), .5, chart, invisible)
assert np.allclose(norms, [1., 1.5, 0.], atol=1e-12)
assert np.allclose((directions**2) @ p, 1.)
for index in range(2):
    d = directions[index]
    z = 1e-6 * d
    plus, minus = p * np.exp(z), p * np.exp(-z)
    finite = .5 * (plus / plus.sum() - minus / minus.sum()) @ v / (2e-6)
    assert np.isclose(np.linalg.norm(finite), norms[index], atol=1e-9)
print(json.dumps({"non_affine_null_energy_has_transmissive_peer":True,"symmetric_physical_tangent_check":True},
                 separators=(",", ":"), sort_keys=True))
