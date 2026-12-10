# A row-specific bound on local dot writes

A head can preserve the rank of every key and still move substantial probability in aggregate. To test whether a radial head write lies outside a local dot query ball, a generic diameter bound sees only the largest spread of the key vectors and the value range. This diagnostic also uses the starting score of each key, its distance from the mean key, and its value in a fixed direction.

Subtract the mean effective key from every effective key. This subtracts a common score both at the original query and after any displacement. For centered key $g_i$, query $q$, and displacement $\|h\|_2\le \epsilon$, the score lies between $\langle q,g_i\rangle\pm\epsilon\|g_i\|_2$. Exponentiate those intervals after subtracting one common peak. The unnormalized weights then belong to an independent box $[l_i,u_i]$.

For scalar projected values $x_i$, the maximum possible normalized write over that box is computed by sorting $x_i$ and scanning $n+1$ corners. Start with all weights at their lower bounds, then switch one weight at a time to its upper bound in descending payoff order. Skip any corner with zero total weight.

To see why the scan is exact for the box, let $r$ be the largest mean over the scanned corners. The largest signed excess $\sum_i w_i(x_i-r)$ over the box sets $w_i=u_i$ for $x_i>r$ and $w_i=l_i$ for $x_i<r$. This is a scanned corner, with arbitrary endpoint assignments for $x_i=r$. Its signed excess is at most zero, including if all its weights are zero. Hence no feasible weight vector with positive total can exceed $r$.

The real query ball couples score changes through the same $h$. The box relaxes that coupling and therefore gives a safe upper bound. The existing Taylor certificate retains first-order coupling. Taking the smaller of these separately valid upper bounds can improve the separation certificate. The tighter result depends on the row.

The implementation reuses exact rational outer enclosures for square roots and exponentials. It passes 2,000 exhaustive box-vertex comparisons, 23,040 sampled query-circle checks, and invariance to common key translation. It tightened the generic bound on all 64 synthetic rows tried. These checks exercise the implementation. The inequality itself follows from the argument above.


## Opened development replay

The frozen SmolLM2-1.7B-Instruct replay used the factual versions of five previously scored SQuAD development prompts. It sampled every eighth head of layer 11 (zero-indexed) at the final prompt token, restricted to output coordinate zero and a 1% relative query radius. Each row had 192–266 legal keys. Both endpoints below are compared above the same outward-rounded center write. The ratio summaries are descriptive.

| Rows | Tighter than generic diameter | Smallest ratio | Median ratio | Largest ratio |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 20 | 7.47% | 10.81% | 19.13% |

The score box cuts the available movement under this bound by about 89% at the median. This pilot measures the tightness of an upper bound on already-open prompts. No radial intervention, answer prediction comparison or fresh article was used. The row-specific comparison below uses the existing coupling-aware Taylor certificate as a stronger reference.

## Comparison with Taylor on the same rows

The score-box endpoint was tighter on all 20 rows. Its allowed movement above the common anchor was 28.64% to 69.62% of the Taylor allowance, with a median of 43.65%. The Taylor remainder accounted for a median 85.31% of that bound, so tightening the curvature allowance is a concrete way to improve the coupled certificate. All 20 score-box endpoints reproduced exactly in this replay. These results cover one direction and one radius on previously scored inputs. They leave the ordering of the bounds on other rows and the frequency of actual radial-write separation open.

Lean 4.23 verified the signed-excess inequality for finite boxes and the resulting normalized-write threshold certificate, with warnings treated as errors and only standard axioms. [Lean theorems](ScoreBoxSupport.lean) · [Compiler and axiom audit](ScoreBoxSupport.audit)
