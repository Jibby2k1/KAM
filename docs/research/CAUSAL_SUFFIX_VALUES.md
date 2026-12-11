# Better addresses and more attention can still leave prediction worse

At the same two-key budget, retrieving older successors to exact
matching prefixes increases correct-token containment from **19.1%**
to **32.3%** of head-position reads. The frozen reader gives those
correct-token keys about the same total attention. Even a hindsight
reweighting that increases their attention leaves ordinary likelihood
worse than the local reader.

![The suffix route increases correct-token containment. Conserved-mass redistributions increase correct-key weight without improving ordinary prediction over local.](../demo/causal-suffix-values.png)

## Isolate selection from weighting

On three fixed checkpoints and 128 previously evaluated prose
development hosts, hold the recent window, tokenizer, last-layer
read path and selected older count fixed. The native route selects
the two highest-scoring older keys. The successor route gives
priority to keys whose preceding tokens match up to four tokens at
the end of the current visible context. It uses the native score to
break ties. The anchor control retrieves the older matching tokens
themselves. After selection, all three use the frozen attention
scores for weighting. A target whose token identity is present among
the older keys is counted as a hit. Token identity is a specific
diagnostic and does not certify that the value contains useful evidence.

| Route | Correct-token containment | Correct-token attention mass | Gain vs. local (millibits/byte) |
| --- | ---: | ---: | ---: |
| Native top two | 19.1% | 3.53% | −1.540 [−3.495, −0.097] |
| Matched anchor control | 12.7% | 2.54% | −1.303 [−2.885, −0.190] |
| Historical successor | 32.3% | 3.43% | −1.281 [−2.892, −0.155] |

Over native, the successor route adds **13.17 containment points
[11.92, 14.48]**. Its attention-mass change is **−0.09 points
[−0.39, 0.32]** and its loss gain is **+0.259 millibits per byte
[−0.216, 0.734]**. It beats the anchor control on containment
by **19.62 points [18.07, 21.22]**, with unresolved loss.
The registered joint recovery-and-likelihood gate misses.

## Fix the selected keys and redistribute their mass

For the successor route, keep each selected value and the sum of
the older keys' exponentiated scores fixed, which keeps the combined
older mass and every recent key's normalized weight fixed.
The target-free uniform replay divides this mass evenly across the
two keys. The target-aware replay directs all of it to the selected
correct-token keys whenever such keys are present, and returns the
original weights otherwise. This oracle changes no key identities.

| Weighting on the same successor keys | Correct-token mass | Change vs. original weights | Loss gain vs. local (millibits/byte) |
| --- | ---: | ---: | ---: |
| Original | 3.43% | 0 | −1.281 [−2.892, −0.155] |
| Uniform | 3.66% | +0.23 [0.08, 0.42] points | −1.491 [−3.349, −0.185] |
| Correct-token oracle | 4.40% | +0.97 [0.53, 1.43] points | −1.857 [−4.398, −0.166] |

The oracle's loss gain over the original successor weights is
**−0.576 [−1.595, 0.117]**. Favoring the correct token within the
existing older mass therefore gives no confirmed improvement.
This leaves the value representation, the total older mass and
the receiving decoder as distinct potential bottlenecks. The
intervention does not establish which of them dominates.

The development comparisons share 32,768 original target bytes per
checkpoint. Intervals pair whole hosts and seeds. The implementation
checks exact native endpoint parity, causal prefix matching, and
log-partition conservation. Lean verifies that the lexical match
does not consult the candidate token or any future token, and that
preserving the older partition preserves recent weights.
The checker applies to lexical priority and partition conservation.
Native scores used to break ties still depend on the older key.

HiPerGator 55208022 scored the routes after a local-control broadcasting
fix to the initial failed job 55207494. Job 55208440 scored
mass redistribution on the same inputs.
[Route aggregate](causal-suffix-routing.json) ·
[Weight replay aggregate](causal-suffix-weights.json) ·
[Lean proof](CausalSuffixKey.lean) · [Axiom audit](CausalSuffixKey.audit.txt)
