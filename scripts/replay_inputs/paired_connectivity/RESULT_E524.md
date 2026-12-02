# E524 · Connectivity, exact identification and finite learning

Both observed designs hit all 16 query and 16 key axes at degree two. Each has 32 distinct lifted coordinate observations and exactly balanced mirrored presentations. The two-edge swap reduces the number of observed components from two to one. Both designs use the same 96 within-block and 126 cross-block held edges.

| Method | Disconnected within | Connected within | Disconnected cross | Connected cross |
| --- | ---: | ---: | ---: | ---: |
| Exact sign propagation | 100% | 100% | 0% strict, 50% fair tie | 100% |
| Unstructured ridge | 0% strict, 50% fair tie | 0% strict, 50% fair tie | 0% strict, 50% fair tie | 0% strict, 50% fair tie |
| Random-initialized rank one, 2,000 updates | 58.33% | 57.38% | 50.00% | 50.79% |

Disconnected training inputs and optimization traces are bitwise identical in both worlds, while every held cross label reverses. A deterministic signed prediction can score in exactly one world on each cross case. The exact oracle abstains there and is strictly correct on every identifiable held edge. This comparison isolates graph connectivity even with full query and key marginal coverage and the same ambient observed feature rank.

The preregistered learned cross improvement was **+0.79 percentage points**, paired seed percentile interval **[−1.46, +3.17]**, with **7 of 12** favorable seeds. It missed the practical gate. The fixed Adam run reached 87.76% connected and 87.50% disconnected training strict accuracy. No seed fit every training sign in both worlds. By age 200 the strict results were already at their final values. Final mean losses were 0.100945 and 0.101581, respectively, although the exact shared attainable optimum for either graph is 0.007782. Thus the connected model had enough sign information and the rank-one family could express the target. The prescribed optimization failed to recover that optimum.

The uncertainty conditions on the registered two graph topologies and paired hidden gauges. It reflects variation in teacher signs and optimizer initialization across 12 independent paired seeds. This result concerns a generated rank-one scorer with noiseless signs, and provides no comparative architecture or natural retrieval result. See the [objective audit](OPTIMUM_E524.md), [registered study](PROSPECTIVE_E524.md) and [aggregate](generated-run-v1.safe.json).
