# Preserve an old read while updating shared expert values

The control stores 32 values and uses two fixed top-eight uniform normalized reads. Let $a,b$ be their coefficient vectors, with common squared norm $s$ and overlap correlation $\rho=\langle a,b\rangle/s$. The stored vector initially gives the old read +1. Then fit a different read to −1, with identical value capacity and plain gradient descent. The numerical study uses six independent support permutations at each overlap. [Frozen protocol](protocol.json)

Removing the old-read component from the new gradient direction gives

$$
 p=b-\frac{\langle a,b\rangle}{\lVert a\rVert^2}a,
 \qquad \langle a,p\rangle=0,
 \qquad \langle b,p\rangle=s(1-\rho^2).
$$

The new residual contracts by $1-\eta s(1-\rho^2)$ under the projected direction, compared with $1-\eta s(1-\rho)$ when every old address is frozen. The old read stays fixed under both. Under uniform positive routing weights, $\rho$ is the fraction of shared rows. The projection changes some old addresses while canceling their effect on the protected read.

| Strategy with seven of eight shared rows | Updates to 1% of initial new residual | Largest old-read drift |
| --- | ---: | ---: |
| Frozen old addresses | 44 | 0 |
| Projected direction, equal step size | 23 | $7.77\times10^{-16}$ |
| Projected direction, equal update norm | 10 | $5.56\times10^{-16}$ |
| Projected direction, equal new residual rate | 3 | $3.34\times10^{-16}$ |
| Native update | 3 | 1.640625 |

Recovering the native contraction under projection requires a larger update norm, by $1/\sqrt{1-\rho^2}$ at the same residual. If both reads coincide with opposite targets, exact retention and new fit cannot both hold. A separate signed-coefficient control has overlapping addresses and orthogonal reads. In that control the native update preserves the old read as the inner-product formula predicts. The signed case lies outside positive normalized routing.

All direct and analytic trajectories agreed to **6.22 × 10⁻¹⁵** maximum absolute error. This concerns fixed scalar reads and plain gradient descent. Additional old reads, evolving supports, changed read weights and optimizer moments need independent checks. [Full generated trajectories and costs](../../../results/general_benchmarks_evidence_loss/ld-generated-overlapping-fixed-read-updates.json.gz) · [Prior exact optimizer-state retention study](../generated_reserved_expert_capacity/README.md)

Run `python3.11 -B scripts/replay_inputs/overlapping_fixed_reads/verify_public.py` for source and receipt checks. `run.py` reproduces the aggregate with one fresh output path and NumPy 2.4.6. The independent run used a different Python hash seed and reproduced the aggregate byte for byte.
