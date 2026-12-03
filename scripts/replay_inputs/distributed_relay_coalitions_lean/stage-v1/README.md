# Distributed relay information with silent singleton swaps

Three coactive relay rows each carry a signed world label $s \in \{-1,1\}$. The same downstream map reads every intervention, including the natural one.

$$
F(x_1,x_2,x_3)=\frac{x_1+x_2+x_3-x_1x_2x_3}{2}.
$$

A patched row receives its opposite-world value $-s$. An unpatched row retains $s$. The map is the ordinary majority function on signed Boolean inputs. [O'Donnell, Analysis of Boolean Functions](https://assets.cambridge.org/97811070/38325/excerpt/9781107038325_excerpt.pdf)

| Simultaneous donor swaps | Output in either world |
| --- | --- |
| None | $s$ |
| Any one | $s$ |
| Any two | $-s$ |
| All three | $-s$ |

The same construction supports complementary queries when the final answer maps multiply by opposite signs. The Lean result also derives the exact crossing for an ordinary threshold of $2m+1$ relays. Every coalition of at most $m$ swaps is silent. The first reversal occurs at $m+1$ swaps.

## Coalition decomposition and sharp tolerance

For a fixed host and fixed values at other sites, the mixed difference of two donor swaps is $I_{12}=f_{11}-f_{10}-f_{01}+f_{00}$. Any additive sum of separate single-site functions has zero mixed difference. If the magnitudes of the two individual changes are at most $\epsilon_1$ and $\epsilon_2$ and the joint change has magnitude at least $\delta$, then $|I_{12}|\geq\delta-\epsilon_1-\epsilon_2$. Equality is attained at $(f_{00},f_{10},f_{01},f_{11})=(0,\epsilon_1,\epsilon_2,\delta)$ whenever $\delta\geq\epsilon_1+\epsilon_2$.

Lean expands every output into baseline-centered coalition terms. For the three-relay majority, all singleton coefficients are zero, each pair coefficient is $-2s$, and the three-way coefficient is $4s$. The expansion is classical Möbius inversion on the Boolean lattice. [Rota, Theory of Möbius Functions](https://link.springer.com/article/10.1007/BF00531932) · [Sundararajan, Dhamdhere and Agarwal, discrete coalition derivatives](https://proceedings.mlr.press/v119/sundararajan20a.html)

## Attention realization and direct-source control

An abstract two-stage causal circuit uses equal positive attention masses. In the first stage each relay reads the earlier source and a silent value. A fixed factor of two restores the source sign. In the second stage three typed relay values occupy separate coordinates. An equal-weight read followed by a factor of three recovers the coordinates before the majority polynomial. Row tags, silent values, and the polynomial are part of the construction. The two normalizations allow different positive common masses. Equal finite softmax logits in each stage provide such masses.

A separate fixed direct channel gives the combined readout $\alpha s+(1-\alpha)F$ with $\alpha\in[0,1]$. A singleton swap is still silent. After a reversing relay coalition, the host-aligned combined score is $2\alpha-1$. This reverses the output at $\alpha<1/2$ and ties at $\alpha=1/2$.

These identities complement the layerwise causal-support results in E557. They motivate a separate prospective diagnostic with a fixed relay group, constituent singleton swaps, and matched shams inside both direct-channel conditions. The mixed difference uses the same host, donor, interventions, and outcome scale. The causal construction and its interaction provide a counterexample to inferring absence of a distributed pathway from zero singleton effects. Their scope is a stipulated readout and exact intervention. The observed E585 single-site nomination stopped under its own gate.

## Replay

Use Lean 4.23.0, built Mathlib commit `37df177aaa770670452312393d4e84aaad56e7b6`, and Python 3.9 or newer. The verifier checks all hashes, compiles with warnings treated as errors, compares the standard-axiom audit, and regenerates the exact arithmetic checks.

```sh
sh check.sh /absolute/path/to/mathlib /absolute/path/to/lean/bin/lean python3
```

[Checked Lean source](DistributedRelay.lean) · [Independent rational fixture](exact-fixture.json)
