"""Generated finite probability and independent paired-analysis checks."""
import json
import numpy as np
from run_e727 import decompose, pooled_report

rng = np.random.default_rng(72707)
stock = rng.normal(0, 1, size=(6, 128, 256)).astype("<f4")
labels = rng.integers(0, 256, size=128, dtype="u1")
edited = np.broadcast_to(stock[:, None], (6, 2, 128, 256)).copy()
edited[:, 0, np.arange(128), labels] += np.float32(.25)
edited[:, 1, np.arange(128), labels] -= np.float32(.125)
edited[:, :, 0] = stock[:, None, 0]
correction, cost, gain, osc, residual = decompose(stock, edited, labels)
assert np.all(gain[:, 0, 1:] > 0) and np.all(gain[:, 1, 1:] < 0)
assert np.all(cost[:, :, 1:] > 0)
assert np.all(osc[:, 0, 1:] > .24) and np.all(osc[:, 1, 1:] > .12)
# Independently compute gains using an original stock softmax denominator and target tilt.
direct = np.zeros_like(gain)
for m, a, s in np.ndindex(6, 2, 128):
    base = stock[m, s].astype(np.float64)
    alt = edited[m, a, s].astype(np.float64)
    movement = alt[labels[s]] - base[labels[s]]
    direct[m, a, s] = movement - np.log(np.exp(alt).sum() / np.exp(base).sum())
assert np.max(np.abs(direct - gain)) <= 5e-14
parent_effects = np.stack((direct[:, 1] - direct[:, 0], direct[:, 1]), axis=-1).mean(axis=0)
indices = np.random.Generator(np.random.PCG64(716119)).integers(0, 128, size=(20_000, 128))
parent = {
    name: {"mean_gain_nats_per_byte": float(np.mean(parent_effects[:, j])),
           "adjusted_interval": np.quantile(parent_effects[indices, j].mean(axis=1),
                                           [.0125, .9875], method="inverted_cdf").tolist()}
    for j, name in enumerate(("affine_minus_residual_nll", "stock_minus_residual_nll"))
}
report = pooled_report(stock, edited, labels, parent)
assert len(report["secondary"]) == 6 and report["stories"] == 128
constant = np.broadcast_to(stock[:, None], edited.shape).astype(np.float64).copy() + 16.
for array in decompose(stock, constant, labels)[:4]:
    assert np.max(np.abs(array)) <= 1e-13
print(json.dumps({"generated_rows": 768, "identity_residual_under_2e_12": residual <= 2e-12,
                  "opposite_gains_and_strict_costs": True, "constant_and_exact_stock_controls": True,
                  "independent_absolute_gain_and_paired_intervals": True},
                 sort_keys=True, separators=(",", ":")))
