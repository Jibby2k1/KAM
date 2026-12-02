"""Generated known-template truncation fixture with an exact diagonal reference."""
import numpy as np
from geometry_e445 import WIDTHS, scores, tables

weights = np.arange(17, 0, -1, dtype=np.float32)
beta = np.zeros((17, 384), dtype=np.float32)
beta[:, :17] = np.diag(weights)
reduced, report = tables(beta)
for r in WIDTHS:
    expected = beta.copy()
    expected[r:] = 0
    assert np.array_equal(reduced[r], expected)
    assert np.linalg.matrix_rank(reduced[r]) == r
    assert report['width_diagnostics'][str(r)]['max_row_l2_shift'] == (17 - r)
query = np.eye(384)[:2]
key = np.eye(384)[:17]
offset = np.array([0, 2, 4])
shape = (query, key, np.array([0, 1]), np.array([0, 1, 16, 0]), offset, np.array([0, 16]))
assert scores(*shape, reduced[17]).tolist() == [360, 0, 20, 0]
assert scores(*shape, reduced[16]).tolist() == [360, 0, 0, 0]
assert scores(*shape, reduced[16])[2] - scores(*shape, reduced[17])[2] == -20
print('PASS E445 diagonal optimal tails, normalized-key effect and exact scoring')
