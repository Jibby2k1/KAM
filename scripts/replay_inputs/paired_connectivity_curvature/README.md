# Certified suboptimal minima after rank-one retrieval training

The generated connected observation graph determines every held sign and admits an exact global squared-ridge objective of \(255/32768\). Its fixed rank-one Adam fit nevertheless leaves several observed labels wrong. This follow-up replays all frozen final training states and checks which are near demonstrably inferior local minima of the same objective. It uses only the observed edge labels.

For each edge the exact Hessian entries are \(v_j^2\), \(u_i^2\), and \(2u_i v_j-y_{ij}\) before averaging. A floating-point eigensolver proposes a change of basis. Exact rational arithmetic evaluates Hessian and Gram quadratic forms in that basis and certifies a lower bound via row sums. Around any positive-Hessian point, a conservative bound on Hessian movement fixes a small ball in the same sign region. If the gradient is sufficiently small relative to the lower curvature and radius, the whole boundary has larger loss than the center. The unique local minimum is then strictly interior. Its objective bound can be compared to the exact global optimum.

| Observation topology | Positive curvature at original state | Suboptimal minima certified at original state | Suboptimal minima certified after fixed local refinement |
| --- | ---: | ---: | ---: |
| Connected | 24 / 24 | 8 / 24 | **24 / 24** |
| Disconnected | 24 / 24 | 4 / 24 | **24 / 24** |

All **12** connected seeds have certificates in both generated worlds. The largest connected Newton displacement is **0.00562** in factor norm. Each certified connected minimum retains **two to six** erroneous observed signs and has objective at least **0.05230**, compared with **0.007782** globally. The disconnected worlds are duplicate training problems by construction and are reported as paired rows. Neighborhood refinement diagnoses the original fits and leaves the original training and held results intact.

Use Python 3.11 with the same NumPy/runtime that reproduces the original E524 commitments. The floating-point basis may vary across compatible environments, and the outcome relies on the subsequent exact proof. Each proof covers a neighborhood of a particular generated state. [Frozen protocol](PROSPECTIVE_E527.md) · [Exact-validation results](receipts/aggregate.safe.json) · [Original fitted experiment](../paired_connectivity/RESULT_E524.md)

```sh
shasum -a 256 -c E527_STAGE.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B curvature_e527.py --fixture
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B curvature_e527.py \
  --parent /absolute/paired_connectivity --output /absolute/fresh-result.safe.json
```
