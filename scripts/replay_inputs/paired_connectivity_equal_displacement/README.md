# Alignment at matched factor displacement

The prior weak initialization comparison matched the nominal input bias and final norms. This fresh generated replication also matches the actual displacement. For each factor side \(x\) of norm \(r\), project the proposed direction onto the tangent of the unit direction \(x/r\), and normalize it to \(t\). Set \(x'=r[(29/32)x/r+\sqrt{1-(29/32)^2}\,t]\). The two directions give exactly the same radius and relative chord length \(\sqrt{3/16}\). Lean verifies six exact equalities and a nondegeneracy condition. The largest recorded aligned–permuted dose difference is **1.67 × 10⁻¹⁶** on 384 paired factor-side checks. [Exact geometry measurements](receipts/geometry.safe.json)

| Connected topology | Held cross-group starting accuracy | After 2,000 updates | Final training objective |
| --- | ---: | ---: | ---: |
| Weak permuted direction | 50.05% | 51.60% | 0.10438 |
| Weak observed-sign direction | 59.95% | **86.21%** | 0.03773 |
| Full sign alignment | 100% | 100% | 0.00778 |

Over 24 new paired seeds, the aligned-minus-permuted held contrast is **+34.61 [30.59, 38.82] percentage points** at the final update. It grows **+24.70 [20.65, 29.01] points** beyond the application-time contrast. All seeds favor alignment on both measures. The same rank-one objective and fixed Adam schedule run in both arms. Paired cross-group accuracy stays at exactly 50% for each disconnected arm. This confirms an orientation effect at matched displacement for the generated task and optimizer. [Exact results](receipts/learning.safe.json) · [Independent regrade](receipts/independent-verification.safe.json) · [Sealed source and detached replay](E534_SOURCE.tar.gz) · [Lean verification](lean-audit.txt)
