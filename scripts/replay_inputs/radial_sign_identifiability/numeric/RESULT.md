# E705 Which ranking labels teach the write?

In 112 constructed worlds, the default high-margin comparisons always give
the same 114 strict signs. The neutral held event probability retains the
entire interval width \(7/8\). Crossing four pairings at fixed exposures
shrinks it. With a fixed static schedule, the mean width is \(157/896\)
and the worst width \(3/16\). With four sign-adaptive pairings, the mean
falls to \(25/448\) and the worst width to \(1/16\). These widths are exact
suprema of the sets consistent with the observed strict signs. The adaptive
version is narrower than the static version in all 280 grid-cell-by-transfer
comparisons.

| Fixed X:Y base-mass ratio | Default mean | Default worst | Static mean | Static worst | Adaptive mean | Adaptive worst |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1:4 | 0.773080 | 0.773080 | 0.154025 | 0.339932 | 0.049902 | 0.153110 |
| 1:2 | 0.850095 | 0.850095 | 0.169971 | 0.262100 | 0.054509 | 0.104575 |
| 1:1 | 0.875000 | 0.875000 | 0.175223 | 0.187500 | 0.055804 | 0.062500 |
| 2:1 | 0.850095 | 0.850095 | 0.169971 | 0.262100 | 0.053918 | 0.096150 |
| 4:1 | 0.773080 | 0.773080 | 0.154025 | 0.339932 | 0.048689 | 0.124196 |

The five fixed readout pools use the same unknown shift and the same
comparison record in each world. Their different base ratios change
sensitivity to an interval of shifts. The value shown is the probability
written by values one on X and zero on Y. The mean weights the 112 frozen
constructed worlds equally. The worst takes the widest certified interval
among those worlds. The lower-cut tie rule creates the asymmetry of the
adaptive results at reciprocal readout ratios. The exact rational values
are in the replay receipt.

## Matching and verification

Each schedule contains 57 gadgets, 114 comparisons and 228 physical key
appearances. Every key appears once. The static arm crosses exactly the
four distinct neutral-mass grid numerators 15, 26, 38 and 49, each divided
by 64. The adaptive arm crosses exactly four distinct gadgets in each
world, consulting only the sign from the preceding crossed comparison.
Its two physical comparisons on each crossed gadget give the same sign,
so that gadget spends two comparisons and supplies one distinct sign.
The remaining gadgets always retain their original default assignment.
The adaptive policy sees no exact shift, softmax probabilities or target
write labels. The runner verifies its choices against a complete
independently enumerated decision tree.

Correct signs imply strict lower or upper constraints on the odds. The
runner verifies the complete interval and the true world at every decision
leaf, closure at the untouched prior endpoints, and open internal
boundaries. It explicitly checks near-endpoint witness pairs against every
observed physical comparison and replays the adaptive path under each
alternative. Taking the witness offsets to zero shows that the transferred
endpoint difference is the supremum even at open boundaries. The two-key
held rank probe freezes X:Y base weights 1:32, a prospective choice for the
unspecified high-gap probe. Y outranks X throughout the prior odds range
[1/15, 15]. Its X write nonetheless spans \([1/481,15/47]\) under default
observations. This example isolates a write uncertainty that the held order
does not reveal.

The neutral worst-width and mean-width limits are attained within the
registered grid. Four static probes leave at most five intervals and four
adaptive binary-sign probes leave at most sixteen. Fifty-six equally weighted
grid cells fill those leaves. If one leaf contains \(n\) cells its width
is \(n/64\), and it occurs in \(2n\) worlds. Balancing integer leaf sizes
minimizes the largest count and the sum of squared counts. The realised
static leaves have sizes 11, 11, 12, 11 and 11. Adaptive leaves have eight
size-three and eight size-four intervals. This optimality concerns the
neutral grid objective, while the non-neutral pools are independent fixed
readout checks.

The experiment varies observations on one fixed parameter family. The
worlds are enumerated, so no sampling intervals apply. It measures feasible
write uncertainty after signs, with the observation rule and the prior
fixed. It does not train an encoder or identify the behavior of a general
learned score.
