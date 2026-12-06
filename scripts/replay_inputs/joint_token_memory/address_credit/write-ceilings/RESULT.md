# Where the reader loses useful evidence

An earlier result showed that correct labels help a dot selector retrieve useful tokens. We asked two questions about the same pretraining architecture. How much could a perfect reader recover if it kept the current addresses? Would training against the exact shortlist boundary improve retrieval or end-to-end likelihood?

## A ceiling for each part of the read

We ran the original frozen models on 65,536 targets from eight books and another 65,536 from eight Federal Register issues, using three paired training seeds. Each intervention sees the true next token. The steps keep the original decoder and apply stronger choices in order.

1. **Vote inside the list.** At the original gate and dose, give all geometric vote to the correct value if one already appears in the shortlist.
2. **Use all causal addresses.** Keep the gate and dose and allow any valid earlier candidate to supply a correct value.
3. **Choose the gate endpoint.** With the preceding oracle vote, choose whichever mixture endpoint gives the higher true-token probability.

In the correct-label model, the first step saves **0.159 nats/token** on books and **0.117** on regulations. The second step adds **0.757** and **0.823**, about five to seven times as much. The third step adds **1.146** and **1.035**. Its size depends on applying it after the address and vote interventions. These figures are ceilings for the stated components, with the true token supplied to the intervention. They give no estimate of an achievable model gain. The [full results](ceiling-summary.json) include both source and source-and-seed intervals, the unknown-to-lexical subset, and three other fitted arms.

The first two steps follow from a simple fact. If weights are nonnegative and sum to one, a reader can place all its vote on a correct value only when one is present. Holding the gate and dose fixed makes the true-token probability increase with correct vote. [Lean checks the sharp bound, monotonicity, and endpoint rule](WriteCeilings.lean). A [second checked bound](GateTangent.lean) addresses a group whose members all share one gate. If the mean geometric-to-lexical true-token probability ratio in that group is at most one, a constant nonnegative gate cannot improve group log likelihood relative to the lexical endpoint. Both audits use standard axioms.

## Training directly at the rank boundary

The rank loss focuses on the best correct score and the last wrong score that can fill the shortlist. [Lean verifies that a miss at this boundary pays at least log 2 in the surrogate](RankSurrogate.lean). We fit the objective and its age-shifted sham with the same three seeds, 1,048,576 supervised targets per fit, and the original inference policy. Scores are on opened sources.

| Opened external panel | NLL-only dot PPL | Full-pool correct labels PPL | Rank loss PPL | Shifted rank loss PPL | Rank loss change in eligible recovery vs. full-pool labels |
| --- | ---: | ---: | ---: | ---: | ---: |
| Books, 98,304 targets | 874.06 | 845.15 | 874.89 | 869.26 | −3.48 pp |
| Regulations, 98,304 targets | 320.74 | 316.06 | 323.37 | 322.39 | −4.05 pp |

The rank loss raises NLL against full-pool labels by **0.03458** nats/token on books (95% source-and-seed interval **[0.02561, 0.04303]**) and **0.02288** on regulations (**[0.01401, 0.03347]**). The loss decomposition shows that the trained body worsened by more than the live read improved. The tested surrogate fails the prespecified continuation rule on both genres. This verdict covers this objective and matched training regime. The objective's formal miss bound still holds. [See the full paired outcomes](rank-loss-summary.json).

The two studies use different previously scored document cohorts. The ceiling result concerns a frozen reader at fixed probabilities, and the training result concerns the outcome of fitting the entire model. All GPU work ran outside Bala in HiPerGator jobs 54415706, 54415909, and 54416444. The [plot script](plot.py) redraws the course chart from the full ceiling summary.

## Adding actual candidates

In the frozen correct-label model, we added four near and four distant slots without changing the decoder, existing shortlist, or gate. Dot, widened lexical and reciprocal-rank union all fill the same extra capacity. The age-matched controls fill each new slot by sampling a different remaining position from the same age band. The test uses 24,576 previously scored web targets from 163 host groups and three paired seeds. Five folds select the reader's added vote using the other hosts, then score the excluded hosts.

The dot-plus-lexical union, with **35% of geometric vote** assigned to the added slots, was selected in every fold. It gains **0.00683 nats/token [0.00479, 0.00904]** versus the original read and adds **5.21 points [4.78, 5.65]** of eligible recovery. It gains **0.00231 [0.00027, 0.00434]** versus the strongest equal-slot alternative selected on the other folds. Its gain versus its own age-matched random control is **−0.00092 [−0.00441, 0.00225]**. All intervals resample hosts and seeds while conditioning on the fold selections. The prespecified continuation rule requires beating the age-matched control, so this policy stops at the opened diagnostic. The gain over the unchanged read establishes room for added candidates here. The matched control leaves the contribution of the union's ranking unresolved. [Procedure](EXPANSION_PROTOCOL.md) · [Out-of-fold results and full vote grid](expansion-summary.json)
