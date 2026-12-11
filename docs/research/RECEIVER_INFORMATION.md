# How the token receiver uses information

The [explicit token receiver](EXPLICIT_TOKEN_VALUE.md) combines a local language model with token votes from older context. A replay on three frozen checkpoints isolates the gain from deciding whether a proposed token is the target and the gain from ranking the tokens on that list. Most of the gain comes from the first decision. Learning to sharpen the votes adds a smaller gain. Giving the two decisions independent parameters hurts in the tested implementation.

![Candidate membership explains most of the gain. Responsibility updates improve fitting early, while learned vote temperature improves the final fit.](../demo/receiver-information.png)

## Two ways to improve the same prediction

Suppose the old keys propose two possible next tokens, and the local model gives them 5% probability in total. A copy weight of 0.1 increases the set's mass to 14.5%. Within the set, a different question remains. Which token should receive more of the 14.5%? The next-token log score adds the membership score to the conditional identity score. On a miss, the explicit mixture leaves the relative probabilities of tokens outside the set unchanged.

| Archived role | Groups | Share of gain from membership | Gain from membership | Gain from identity |
| --- | ---: | ---: | ---: | ---: |
| Development | 128 | 86% | 104.46 | 17.08 |
| December federal | 18 | 86% | 214.08 | 36.16 |
| December NASA | 20 | 76% | 87.24 | 27.29 |

Gains are millibits per byte relative to the local model. They sum to the archived uniform-vote receiver's total gain.

## What the loss teaches the gate

For the observed token, let its local and copy probabilities be p and q, respectively. The mixture assigns it (1 − a)p + aq, where a is the copy weight. The posterior probability that the copy component explains the observed token is aq divided by the mixture probability. The gate-logit gradient of negative log likelihood is the prior copy weight minus that posterior. The gate therefore learns from the two components' relative accuracy on actual tokens. Entropy by itself does not encode that comparison.

When the target is outside the candidate set, the copy component receives zero credit. Reweighting the existing votes cannot teach the receiver to recover an absent candidate. This motivates differentiable address training that marginalizes across all older occurrences compatible with the observed token. It also motivates comparing with a count cache that sees the same history.

The Fisher information of the gate logit under its own output distribution equals the variance of the copy posterior across possible outputs. It vanishes when local and copy predictions coincide. The gate also carries little information near saturation. These are concrete, distinct ways that otherwise similar-looking training curves can flatten. [Six Lean-checked identities](ReceiverInformation.lean)

## What improved in the replay

Positive values below indicate lower log loss than the named comparator. Intervals are paired 95% percentile bootstrap intervals over hosts or documents, with results averaged over three checkpoint seeds.

| Change and comparator | Development | Federal | NASA |
| --- | ---: | ---: | ---: |
| Learn how much to sharpen votes vs. archived uniform votes | +6.53 [4.64, 8.50] | +11.72 [6.14, 17.85] | +10.37 [7.31, 13.79] |
| Add local token preference vs. matched learned sharpening | +1.44 [0.90, 2.04] | +0.59 [−0.33, 1.59] | +0.34 [−0.28, 0.94] |
| Use responsibility updates vs. Adam at update 64 | +0.21 [−0.24, 0.65] | +1.84 [−0.20, 4.53] | +0.29 [−0.32, 0.87] |
| Learn membership and identity independently vs. matched learned sharpening | −9.16 [−11.34, −6.97] | −14.60 [−25.39, −6.13] | −11.11 [−14.85, −7.60] |

The eight-parameter value arms share a frozen model, candidate tokens, optimizer schedule, and training hosts. The local-prior exponent is positive in all seeds (0.10–0.20) but misses the 2 millibit/byte development rule against its temperature control. The factorized arm also misses its rule. That arm reduces candidate-set mass below the local prediction at 24–27% of scored positions. Preventing those reductions recovers some likelihood across all three roles, and the coupled temperature arm still leads. The factorized arm also fits worse at step 64 in all three seeds. The comparison scopes the finding to this parameterization and schedule.

Responsibility updates nearly reach their final fitting loss by update eight. Their Newton and backtracking steps cost more per iteration than Adam's steps. The gate-only held difference at step 64 is weak. The replay uses 128 fit hosts, 128 previously opened development hosts, and the previously opened December documents. The December arms use fit-only parameters, and their comparisons are retrospective. The trunk, tokenizer and shortlist are fixed. These scores address component learning. A strong variable-order count reference and matched end-to-end pretraining remain open comparisons.

HPG arrays 55210374 and 55210576 completed all six tasks on RTX GPUs, with zero Bala reservations. The archived Adam recipe replays within 0.000001 bits per byte in aggregate. [Aggregate learning traces](RECEIVER_INFORMATION_RESULTS.json) · [Aggregate factorization results](RECEIVER_FACTORIZED_RESULTS.json)

[Proper scoring rules](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf) · [Adaptive mixtures of local experts](https://people.eecs.berkeley.edu/~jordan/papers/mixtures-of-experts-bitmap.pdf)
