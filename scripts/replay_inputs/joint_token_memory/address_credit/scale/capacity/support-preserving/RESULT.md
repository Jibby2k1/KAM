# Preserving the receiver outside the shortlist

The support-preserving read protected the predictions of unselected tokens and lost to the original global read at nearly the same probability movement. The two reads use the same retrieved records, trained heads, frozen decoder and lexical receiver. The difference comes from redistributing probability.

## Frozen source and movement checks

The held web role contains 65,536 scored targets from 512 previously unused FineWeb-Edu hosts. The energy role contains 12,288 targets from 12 distinct UK energy research reports. The audited same-tokenizer tapes cover 7,054,272 historical offsets. No exact overlap was found among 844,631 candidate prefixes against those offsets.

The read assigns to selected tokens only the probability budget that the lexical receiver originally placed in that set. Duplicate occurrences contribute separate votes but count once toward the budget. Outside that set the probability stays exactly equal to the lexical original. The device audit verifies dense-versus-compact parity with real SmolLM2 states. The design was motivated by the [earlier missed-token analysis](../frozen-smollm2/RESULT.md#why-more-hits-were-worth-less-on-environment).

The rates match mean total variation from lexical on 49,152 archived validation targets, without target-dependent selection. The primary cosine and correct-label global/support pairs subsequently moved **0.010392/0.010306** on web and **0.010208/0.010196** on energy. The sharpening control moved **0.010528** and **0.010912** respectively. Matching applies to validation mean movement, so calibration does not force exact equality on the held cohorts.

## Held likelihood

Positive values favor the support-preserving read. Brackets are 95% intervals resampling whole hosts or reports and paired seeds. The preregistered criterion required at least +0.003 nats/token and a positive interval against matched global, matched sharpening, and unmodified lexical on both cohorts.

| Comparator | FineWeb-Edu gain | Energy gain |
|---|---:|---:|
| Matched global | −0.003170 [−0.003658, −0.002698] | −0.003830 [−0.005305, −0.002365] |
| Matched sharpening | +0.003527 [+0.002223, +0.004870] | +0.013455 [+0.009185, +0.017603] |
| Untouched lexical | +0.000368 [−0.000731, +0.001510] | +0.007350 [+0.003137, +0.011592] |
| Wide lexical | −0.003671 [−0.005624, −0.001901] | −0.008752 [−0.018630, +0.000311] |

| Read | FineWeb-Edu perplexity | Energy perplexity |
|---|---:|---:|
| Full context | 14.8984 | 18.1491 |
| Wide lexical | 16.7357 | 22.3264 |
| Matched global | 16.7441 | 22.4365 |
| Support-preserving | 16.7972 | 22.5226 |
| Untouched lexical | 16.8034 | 22.6888 |
| Matched sharpening | 16.8566 | 22.8277 |

For targets absent from the shortlist, the support-preserving read improves gain relative to global by **0.00691 nats/token** on web and **0.00679** on energy, when weighted over all scored targets. On targets present in the same shortlist, it loses **0.01008** and **0.01062**, respectively. The global comparison has the same direction for all four selectors on both sources. Those are comparisons between complete read rules. They do not attribute the within-support loss to vote calibration alone, because global and confined mixing differ in how much power they have to raise selected tokens.

## Mathematical boundary

Lean checks that the confined read preserves probability outside the support, conserves total probability, and increases an inside token's probability exactly when its proposal probability exceeds the lexical receiver's conditional probability within the support. A separate lemma shows that, at a fixed support budget, expected excess log loss is the KL divergence between the true conditional distribution and the proposal. This supports separating proposal quality from how much budget the receiver puts in the shortlist. It gives an oracle statement on positive finite-support distributions and does not imply that the learned proposal is calibrated or the shortlist contains the target.

[All arms and paired gains](summary.json) · [Decision protocol](SUPPORT_PROTOCOL.md) · [Source protocol](SUPPORT_SOURCE.md) · [Probability conservation proof](SupportPreservingRead.lean) · [Conditional optimality proof](ConditionalReceiverOptimality.lean)

## Separating the shortlist probability from the token ranking

Let the shortlist (S) contain a fixed set of distinct retrieved token IDs. For each model, first score the event that the target belongs to (S) or to its complement. Then score the target conditional on the observed event. Ordinary NLL is exactly the sum of these two losses. The conditional term includes the outside distribution on misses and the inside distribution on hits. Lean verifies the per-token identity and its weighted finite expectation.

An opened-cohort replay reproduces the original grouped support-versus-global losses. The shortlist, checkpoint, lexical receiver and previously calibrated rates are unchanged. Positive gain favors support-preserving reallocation.

| Source | Shortlist-event gain | Conditional token gain | Total gain |
|---|---:|---:|---:|
| FineWeb-Edu | −0.001134 [−0.001470, −0.000801] | −0.002036 [−0.002442, −0.001639] | −0.003170 |
| UK energy reports | −0.002956 [−0.003738, −0.002151] | −0.000874 [−0.002251, +0.000478] | −0.003830 |

On the web cohort, the conditional term accounts for about **64%** of the point-estimate penalty. On the energy cohort, the shortlist-event term accounts for about **77%**. The support-preserving and lexical rules assign mean shortlist probabilities of **0.445/0.454** on web/energy. The global read raises them to **0.453/0.461**, while the same shortlist contains the true token at frequencies **0.474/0.501**. These averages do not establish that raising mass on every individual query would help.

[Grouped decomposition estimates](receiver-factorization-summary.json) · [Formal scoring identity](ShortlistLogScore.lean) · [Compiler and axiom audit](ShortlistLogScore.audit)
