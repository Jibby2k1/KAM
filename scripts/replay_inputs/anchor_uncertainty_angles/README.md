# Certify an anchor ranking under vector uncertainty

An anchor ranker compares a product of two signed factors, the query's anchor dot product and the candidate key-difference anchor dot product. If the sign of each factor remains fixed, the output choice remains fixed. For an observed vector $x$ and anchor $a$, with independent Euclidean uncertainty radii $r_x,r_a$, a direct error allowance for their observed dot product is

$$
\lVert x\rVert r_a+\lVert a\rVert r_x+r_xr_a.
$$

A strict difference above the allowance preserves the sign. Candidate perturbations can cancel before this test. An equal additive shift of both keys leaves their difference exact. [Lean direct bound and common-error cancellation](../anchor_margin_stability/README.md)

For nonzero observed vectors with radii below their norms, each uncertainty ball restricts possible directions to a spherical cap of half-angle $\arcsin(r_x/\lVert x\rVert)$ or $\arcsin(r_a/\lVert a\rVert)$. The observed angle's distance to $90^\circ$ is the available margin. If the two cap half-angles form a smaller sum, every admissible dot product keeps its sign. In dimension at least two, when their sum reaches that margin, the directions can meet at orthogonality. Rotate within the plane spanned by the observed directions and use the Euclidean closest point on each rotated ray. For collinear inputs one can use any plane through the common direction. If a radius reaches a vector's norm, a zero vector already gives a tie. The numerical replay checks this exact construction on selected rejected factors.

## Generated comparison

Report selective coverage at the registered 16-dimensional operating point with nominal noise scale **0.4**. The same generator compares six seeds and 3,072 presentations per mode at this operating point. The radius model is provided by the simulation. Recovery below is the proportion whose choice is certified.

| Perturbation mode | Direct bound | Angular bound | Naive correctness |
| --- | ---: | ---: | ---: |
| Isotropic perturbations | 69.53% | 97.53% | 100.00% |
| Axis-adverse perturbations | 0.00% | 0.00% | 100.00% |
| Shared key noise, treated as independent | 0.00% | 0.00% | 100.00% |
| Shared key noise, cancellation known | 69.53% | 97.53% | 100.00% |

The angular rule gains **27.99 points** in the registered isotropic cell and meets the ten-point gate. The axis-adverse case has correct nominal decisions, while valid alternative points in the declared balls can produce a tie. Across **221,184** generated presentations spanning all three dimensions, eight scales, and three modes, both budgets yield zero incorrect certified choices. The replay constructs **9,973** feasible zero-dot witnesses inside the tested balls of rejected factors. Generalizing this behavior to text requires defensible estimates of the uncertainty radii and knowledge of any shared candidate error. [Frozen comparison](protocol.json) · [Verified aggregate](../../../results/general_benchmarks_evidence_loss/ld-generated-anchor-angle-certificate.json.gz)

~~~sh
python3.11 -B scripts/replay_inputs/anchor_uncertainty_angles/verify_public.py
OPENBLAS_NUM_THREADS=1 python3.11 -B scripts/replay_inputs/anchor_uncertainty_angles/run.py "$OUTPUT"
~~~

Both original Python hash settings reproduced the full scalar aggregate byte for byte on the same numerical stack.
