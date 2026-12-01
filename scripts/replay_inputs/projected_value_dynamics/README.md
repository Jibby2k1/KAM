# Prediction convergence and value convergence can differ

A fixed new read observes the first component of a two-dimensional value vector and targets one. At every step the update travels on a unit line perpendicular to the current old read. Write the direction as $p_t=(a_t,b_t)$, choose its first component so $\eta a_t^2=\alpha_t$, and use $\eta=0.8$. Our two-coordinate replay checks the full value update, its orthogonality, and the exact scalar residual envelopes already verified in Lean. [Scheduled residual theorem](../scheduled_projected_read/README.md)

| Effective strength after $t$ updates | New residual at 262,144 | Orthogonal value at 262,144 | Exact limit of the residual |
| --- | ---: | ---: | --- |
| Constant $0.025$ | $2.11\times10^{-15}$ | 5.56776 | Zero |
| Harmonic $0.25/(t+1)$ | 0.03606 | 31.78280 | Zero |
| Summable $0.25/(t+1)^2$ | 0.63662 | 3.84966 | Positive |

For the harmonic rule the residual $e_t$ converges by the exact product bound, while its lower envelope gives $e_t\ge c(t+1)^{-1/3}$ for a fixed $c>0$. The positive increment in the other value is $\eta a_t b_t e_t$. Since $a_t$ scales as $(t+1)^{-1/2}$ and $b_t$ is bounded below, those increments are at least a constant times $(t+1)^{-5/6}$. Their sum diverges. For the summable rule the residual stays above a positive floor, and the second increment is bounded below by a multiple of $1/(t+1)$. The constant-direction case has a finite joint limit. [Frozen generated paths](../../../results/general_benchmarks_evidence_loss/ld-generated-projected-parameter-limit.json)

## Keep the same effective strengths and vary the sign of the direction

Add a penalty $\lambda y^2/2$ to the unobserved value $y$. The true optimum for positive $\lambda$ is still $(1,0)$. At every age keep the same $\alpha_t=0.25/(t+1)$, and compare positive $b_t$ with $b_t$ that alternates sign. The squared new-read access is identical. At $\lambda=0$, the new residuals match exactly, while the monotone nuisance value reaches **31.7828** and the alternating nuisance value reaches **0.24281**. At $\lambda=0.6$, final residuals are **0.78942** and **0.01315**, respectively. [Exact matching and all five penalties](../../../results/general_benchmarks_evidence_loss/ld-generated-projected-regularized-path.json)

For a positive direction, $e_t+(a_t/b_t)y_t$ is constant across each fixed-direction update. Between updates its slope decreases. Objective descent bounds $y_t$, and restarting the bound at a time when $a_t/b_t<\sqrt{\lambda}$ supplies a positive limiting residual for every fixed $0<\lambda\le0.6$. For alternating signs, the normalized error vector contracts over each pair of updates. The measured two-row determinant is invariant to the first update's row correction and its square is bounded below by a positive multiple of $1/(t+1)$. This gives a divergent sum of energy decreases measured relative to each current state, and both coordinates reach their unique optimum. [Full independently checked derivation](INDEPENDENT_AUDIT.md)

The independent normalized-coordinate recurrence checks **360** archived scalar samples and **524,288** two-step inequalities. Its maximum scalar discrepancy is **$1.83\times10^{-12}$**. Changing optimizer state, real learned read definitions, and stochastic target observations requires new evidence. [Independent replay receipt](independent-audit.json)

~~~sh
python3.11 -B scripts/replay_inputs/projected_value_dynamics/unregularized/run.py "$UNREG_OUT"
python3.11 -B scripts/replay_inputs/projected_value_dynamics/regularized/run.py "$REG_OUT"
python3.11 -B scripts/replay_inputs/projected_value_dynamics/audit.py "$AUDIT_OUT"
~~~
