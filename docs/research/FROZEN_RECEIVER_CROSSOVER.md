# Better addresses did not give the model more useful probabilities

The previous experiment improved which records reach the shortlist.
This replay freezes those records and asks whether a new receiver
can use them. On **23,680 development tokens from 160 hosts**,
splitting the decision into shortlist membership and token choice
gives **0.000029 nats/token** over the untouched short-context
model. It trails the parameter-matched coupled rule by **0.000028**
and the rotated-value control by **0.000057**. All three
simultaneous intervals cross zero, and the receiver misses the
development gate for fresh evaluation. [Address training experiment](ADDRESS_LEARNING_RANK.md)

![Learning traces and diagnostic loss contributions for each receiver](../demo/frozen-receiver-crossover.png)

The left panel shows calibration gain at full strength across
training. The right shows diagnostic scores at strength selected on
calibration. Both panels use the true-address donor. The shaded
areas span the three seeds.

| Receiver with the true-address donor | Gain over untouched (nats/token) | Membership contribution | Token-choice contribution |
| --- | ---: | ---: | ---: |
| Coupled | +0.000057 | +0.000058 | −0.000001 |
| Factorized | +0.000029 | +0.000024 | +0.000005 |
| Conditional only | −0.000006 | 0 | −0.000006 |
| Membership only | +0.000072 | +0.000072 | 0 |

Factorized gain over untouched has simultaneous interval
**[−0.000393, +0.000515]**. Gain over coupled has
**[−0.000159, +0.000089]**. Gain over rotated values has
**[−0.000526, +0.000484]**. The practical gate required
**0.001 nats/token** against both untouched and coupled,
with a positive value-rotation contrast. The membership-only
receiver has the highest point gain on both the true-address donor
and the ordinary next-token donor. The latter gains **0.000167**
descriptively over untouched. These point estimates leave the usefulness
of the recovered token identities unresolved. For the true-address
factorized arm, the membership correction adds **0.00628 nats/token**
on targets outside the shortlist, offsetting its gains on hits.

## What the receiver changes

The model assigns (m) probability to the distinct tokens in the
shortlist. It can move the odds of belonging to that shortlist and
separately rerank the tokens inside it. Both receivers learn two
scalar shifts from eight inference-visible features, with 18 parameters
each. Both start at the original probabilities. The nine-parameter
ablations learn only one shift. The three frozen address donors come
from ordinary, true-address, and shifted-address training.

In the coupled rule, a token reranking is normalized with the rest
of the vocabulary. If the conditional mean multiplier on shortlist
tokens is (Z), that reranking multiplies shortlist odds by (Z)
even with the explicit membership shift at zero. In the factorized
rule the token tilt is normalized within the shortlist, which
cancels that multiplier. This leaves every off-shortlist token at
its original probability when the membership shift is zero.
The membership/choice loss split follows by factoring each target
probability into set probability and within-set probability.
[Lean proofs](ReceiverOdds.lean) · [Axiom audit](ReceiverOdds.audit)

## What went into the comparison

Each fit sees 262,144 training targets. The receiver checkpoints and
strengths selected on the calibration hosts were frozen before
the diagnostic replay. Both value views use identical logits and
scores from one native forward pass. The original separate scoring
pass changed the last batch shape and therefore some native
probabilities. The paired replay reproduced the intact outputs and
corrected that mismatch without refitting or changing any choices.
The replay keeps selected record addresses and weights fixed while
rotating values across the bank. It recomputes the receiver's
features from the resulting values.

HiPerGator arrays **55128691** and **55129315** completed all
three fits and replay tasks on RTX 6000 GPUs. The uncertainty
analysis resamples sources and paired seeds across five registered
contrasts. [Aggregate scores, trajectories, and coefficients](frozen-receiver-crossover-aggregate.json)
