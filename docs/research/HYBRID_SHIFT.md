# How much shift can the hybrid tolerate?

[Lean proof](HybridShift.lean) · [Compiler and axiom audit](HybridShift.audit)

The frozen hybrid (010) keeps normalized stock membership mass and outside probabilities. On the shared support it uses the learned token distribution. Write $S,F,H$ for stock, full and hybrid. For one context and target, let $A$ be the inside gain and $B$ the sum of the membership and outside gains, both measured from stock to full. Then

$$
\log H-\log S=A,\qquad \log H-\log F=-B.
$$

The hybrid improves on both parents by at least $m$ nats per target **exactly when** $\mathbb E[A]\ge m$ and $\mathbb E[B]\le -m$. A large gain of full over stock alone cannot settle this question.

## A deterministic bound

Fix the forecasts and the support assignment on a common finite set of context–target pairs. Require positive probabilities for active events and observed conditionals throughout the domain of both probability laws. Let $p$ be the reference law, $q$ the shifted law, $D=\tfrac12\sum_i|p_i-q_i|$ and $R_f=\max_i f_i-\min_i f_i$. Both gains stay at least $m$ under $q$ if

$$
\mathbb E_p[A]-m \ge R_A D,\qquad
-\mathbb E_p[B]-m \ge R_B D.
$$

Center each gain halfway between its extrema. The constant drops out because both laws have total mass one. Moving mass $D$ can then reduce its expectation by at most $D$ times the range. Moving mass directly from a maximum to a minimum attains the bound on two outcomes. The range coefficient is sharp for either gain individually. A particular pair of gains may have different worst shifts.

When the context distribution stays fixed, replace each global budget with the weighted mean of its context-specific range times the conditional label-law distance. If the two outside conditionals agree exactly, the hybrid gain over full changes at one context by

$$
(r'-r)\,[\operatorname{logit}(M_S)-\operatorname{logit}(M_F)],
$$

where $r,r'$ are true hit probabilities and $M_S,M_F$ are the two predicted membership masses strictly between zero and one. Empty support requires the direct event calculation.

## What the opened data say

At the study margin $m=0.005$, the smallest empirical gains **above the margin** across three seeds on each opened panel were as follows. Values are nats per total target, rounded down to six decimals.

| Panel | Against normalized stock | Against original full |
| --- | ---: | ---: |
| APNIC | 0.051497 | 0.030699 |
| DataCite | 0.059458 | 0.043922 |

These figures measure how much adverse change in **mean gain** the recorded point estimates could withstand. A claim about a particular new publisher also requires bounds covering its gain ranges and its distribution shift. The experiment does not supply those from the opened means. The theorem gives no sampling confidence guarantee and leaves the paired date-bootstrap criteria separate.

## A change we can calculate directly

[Move the hit-rate slider](https://www.raulv.dev/KAM/memory-mix.html) · [Independent SRON results](SPLIT_CONFIRM.md)

Keep the observed distribution of SRON examples **within** hits and within misses fixed, and change their relative weight. This is a change to the overall mix of examples. It differs from the earlier calculation at one fixed context. Let $r$ denote the hypothetical fraction of hits. Relative to the constrained reader, the combined reader gained 122.865 millinats per hit and lost 190.009 per miss on average. Relative to stock, it gained 80.335 per hit and zero per miss. The reweighted gains in millinats per target are

$$
G_F(r) = 122.865r - 190.009(1-r),\qquad G_S(r) = 80.335r .
$$

The first expression vanishes at $190.009/(122.865+190.009)$, about **60.73%**. The measured hit rate was **71.44%**. Solving both five-millinat inequalities in each seed gives a point threshold of **62.65%** across the three seeds. These numbers describe the fixed empirical mixture. Different kinds of hits or misses change both slopes. The intervals from the main analysis apply only at the observed mix.
