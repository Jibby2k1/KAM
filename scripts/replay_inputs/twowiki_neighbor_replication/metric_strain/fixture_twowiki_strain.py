"""Generated joined 2Wiki shape test without opening a source capsule."""

import numpy as np

from grade_twowiki_strain import analyze

rng = np.random.default_rng(720)
profiles = np.broadcast_to(rng.uniform(.2, .7, (167, 32)), (3, 2, 4, 167, 32)).copy()
profiles[:, :, -1] += .025
strata = np.array([1] * 148 + [0] * 19, dtype=np.uint8)
result = analyze(profiles, strata)
assert result["shared_similarity_transfer"] and result["families_per_fold"] == [74, 74]
for fit in result["by_fit"].values():
    for arm in fit["arms"].values():
        late = arm["192-256"]
        assert abs(late["motion"]["rms"] - .025) < 1e-15
        assert late["pooled_held_strain"] < 1e-13
wrong = strata.copy()
wrong[-1] = 1
try:
    analyze(profiles, wrong)
except ValueError as error:
    assert "source counts" in str(error)
else:
    raise AssertionError("changed source roster accepted")
print("Generated source-fold, exact translation and roster guard passed.")
