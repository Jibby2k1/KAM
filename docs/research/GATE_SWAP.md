# The gate and the words it copies have to work together

**Exploratory follow-up to the [matched comparison](MATCHED_GATES.md).** On the 65 Public Domain Review essays, replacing just the memory distribution cost 39.72 millinats per target. Replacing just the gate cost 7.04. Replacing both **saved 4.75**. A recommendation to remove the learned conditional while retaining its gate would therefore reverse the observed benefit.

![On the essays each isolated swap hurt. Across four panels the direction of the vote swap depended on which gate was used.](../demo/gate-swap.png)

Let $p$ be the native decoder, $h$ the tilted conditional over remembered words, and $c$ the normalized copy votes after the original frozen edits. Call the gate trained with $h$ gate $A$ and the one trained with $c$ gate $B$. Every cell uses exactly the same prefixes and features, including descriptors computed from $h$. A cell predicts $Q(a,d)=(1-a)p+ad$. The fitted copy shares vary across prefixes. Their means are 28.65% for $A$ and 11.12% for $B$. These differ from the corresponding average probabilities of a remembered word, 71.13% and 67.33%.

| PDR token NLL, lower is better | Tilted conditional $h$ | Edited copy votes $c$ |
|---|---:|---:|
| Gate $A$ | 3.567142 | 3.606860 |
| Gate $B$ | 3.574187 | **3.562392** |

All gains below use natural log score times 1,000 per **total** target, with positive favoring the move from $A,h$ toward $B,c$. The unadjusted 95% intervals use 24,000 paired group resamples conditional on three seeds. Use the [six-pair adjustment](MATCHED_GATES.md#all-six-primary-comparisons) for the primary decision. [Protocol](GATE_SWAP_PROTOCOL.md) · [Scores](GATE_SWAP_RESULTS.json) · [Independent audit](GATE_SWAP_AUDIT.json)

| Order of replacement | First change | Second change | Sum |
|---|---:|---:|---:|
| Gate then distribution | −7.04 [−8.75, −5.42] | +11.79 [9.26, 14.47] | +4.75 |
| Distribution then gate | −39.72 [−43.07, −36.11] | +44.47 [41.93, 46.84] | +4.75 |

The equal-order allocation gives the gate +18.71 and the distribution −13.96. Both single-factor contrasts change sign across orders. Report the four cells first. At the original stock share, replacing $h$ by $c$ costs 7.81 [4.44, 11.00].

Of 95,047 targets, 65,348 are memory hits and 29,699 are misses. The paired model gains 39.88 from misses and sacrifices 35.13 on hits. A different decomposition gives +1.68 from predicting membership and +3.07 from the token conditional. These decompositions describe the same gain. The net gain is +4.75 [3.15, 6.39], with at least +1 on 48 of 65 dates. The byline and month intervals are [3.11, 6.44] and [3.32, 6.12]. Keeping only the first window of each essay gives +5.69 [1.23, 10.12] across 7,889 targets.

## Is the sign forced?

For the actual token, suppress the token index and take $p>0$, $h,c\ge0$, $0\le A,B<1$. The difference of gate effects is

$$
I=\log\frac{Q(B,c)Q(A,h)}{Q(B,h)Q(A,c)}
 =\log\left(1+\frac{p(B-A)(c-h)}{Q(B,h)Q(A,c)}\right).
$$

The identity follows by expanding the numerator product minus the denominator product. Hence the sign of $I$ is the sign of $(B-A)(c-h)$. Misses have $c=h=0$, so $I=0$ even when lowering the gate helps substantially. At a fixed gate the two component laws put identical total mass on memory. Thus all interaction comes from the **relative probabilities of words inside memory**.

Both signs are possible with the same two gates. With $p=(.25,.25,.50)$, $h=(.20,.80,0)$, $c=(.80,.20,0)$, $A=.40$, $B=.10$, the three tokens have interactions of −0.496, +0.496 and zero nats respectively. The sign on a corpus depends on the tokens observed, the component differences, and the gate changes at those prefixes. A positive average does not assert positive interaction for most individual tokens.

There is a fitting caveat. On one common fitting sample suppose each gate beats its swapped alternative under its own component, with the same gate penalty in both objectives. Adding the two inequalities cancels both penalties and forces a nonnegative aggregate interaction. Global optima would suffice. The actual fits used finite local solves, followed by deployment clipping and calibration. The training argument cannot guarantee a sign on a different host or publication date. The observed sign supports compatibility of the learned gate with its own component. It does not identify which features the gate learned to use, or prove that interaction caused the entire held gain.

| Opened panel | Paired gain | Interaction | Groups with positive interaction |
|---|---:|---:|---:|
| Cultural essays | +4.75 [3.15, 6.39] | +51.51 [50.20, 52.75] | 65/65 |
| Diagnostic web | +2.04 [−0.59, 4.68] | +59.19 [57.55, 60.92] | 64/64 |
| APNIC | +10.06 [7.78, 12.40] | +57.02 [55.75, 58.24] | 44/44 |
| DataCite | +14.00 [9.99, 18.90] | +55.19 [49.81, 58.71] | 31/31 |

Counts average seeds within group. All interactions here exceed one millinat in every group. An interaction measures the loss from mismatching the pieces. It cannot be added to the net prediction gain. Source effects vary, and the web net interval crosses zero.

## Does the tilted distribution still help?

Hold $B$ fixed and vary only the memory law along $(1-\lambda)h+\lambda c$. For each observed word the log score is concave in $\lambda$. On PDR its average derivative at zero is +0.04369 and at one is −0.00539, with a 95% interval [−0.00714, −0.00360] for the latter. A sufficiently small move from pure $c$ toward $h$ improves the empirical mean on this segment, even though the 50/50 midpoint loses 1.10 millinats versus pure $c$. The diagnostic web derivative at one is also negative. APNIC and DataCite instead have positive endpoint derivatives, making pure $c$ optimal on this particular empirical segment. No weight was selected from these panels. Any corrective blend needs separate training and new evaluation.

Expected log-score differences equal differences in forward KL from the true conditional law. We measured sample means. Copy shares are model parameters, never observed token provenance. The raw distribution still contains edits, and $h$ carries more than the six-weight tilt. The swap tests complete component laws with descriptors fixed. It provides no evidence that the extra features can be dropped, that a cheaper implementation would reproduce the result, or that pretraining improves.

The [formal derivation](MixtureInteraction.lean) and [compiler audit](MixtureInteraction.audit) cover the scalar algebra and the conditional common-objective argument. The numerical study separately verified the frozen inputs, twelve panel-by-seed outputs from three jobs, original endpoints and decompositions from grouped sums. The [CPU examples](gate_example/README.md) test the swap identities on generated inputs. The paired resampling used private grouped records.
