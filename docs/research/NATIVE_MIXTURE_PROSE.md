# Probability and logit mixtures of complete older reads

Two complete frozen read predictions can be mixed at the probability
level or at the logit level. These operations share endpoints and have
different worst-case behavior. On the ordinary-prose development
panel, their average likelihood is effectively tied.

![Probability mixing bounds the added token loss in a binary example. The ordinary-prose confidence intervals are close to zero for the matched controls.](../demo/native-mixture-loss-bound.png)

## An exact per-token difference

Let $p_y$ be the recent reader's probability of the next token $y$ and
$r_y$ the older-enabled reader's probability. A probability mixture with
older-read weight $a$ assigns $(1-a)p_y+ar_y$. This is at least
$(1-a)p_y$, even if the evidence reader assigns zero probability.
For $a<1$, any increase in token log loss relative to the recent
prediction is therefore at most $-\log(1-a)$.

Linear interpolation of logits yields a normalized geometric
mixture of probabilities. Consider a uniform local binary predictor,
half weight, and evidence probabilities with odds $\epsilon^2:1$.
The geometric mixture assigns the first outcome
$\epsilon/(1+\epsilon)$. Its loss can grow without bound as
$\epsilon$ tends to zero. The probability mixture retains at least
one quarter on that outcome, so its excess loss is at most $\log 2$.
Lean verifies the probability bound and the normalized binary
calculation.
[Lean proof](NativeMixtureSafety.lean) · [Compiler and axiom audit](NativeMixtureSafety.audit.txt)

## Ordinary next-token test

Reuse the three warm recent-model seeds, the same 128 fit-only hosts and
the same 128 previously evaluated development hosts, with **32,768
target bytes** per role and per seed. Keep both native predictor
outputs, the tokenizer, and the two-key older routing fixed.
Each arm learns a six-parameter gate from the local and older-enabled
prediction entropies, both KL directions and the local top-two margin.
The gates start at half weight and use the same 64 full-batch Adam updates.
The fixed-strength control is chosen using the fitting hosts.
The sham rotates the older-enabled logit displacement across hosts and
matches its centered L2 length. It also supplies the gate features
computed from the sham prediction.

| Probability mixture vs. | Gain (millibits per byte) | Joint paired 95% |
| --- | ---: | ---: |
| Matched learned logit mixture | −0.014 | [−0.033, 0.004] |
| Local reader | −0.026 | [−0.204, 0.214] |
| Unmodified older-enabled reader | +1.514 | [0.246, 3.320] |
| Fit-selected constant probability mixture | −0.013 | [−0.177, 0.110] |
| Its own different-host sham | +0.109 | [−0.265, 0.549] |

Both learned mixtures improve ordinary loss over using the older-enabled
read at full strength. Neither improves over the local reader or
establishes a gain from authentic evidence over the sham.
The probability gate misses its joint advancement rule. Its formal
per-token bound remains useful as a design property, while this test
does not establish an average likelihood or pretraining advantage.
The fits change the read mixture while leaving the pretrained
backbone frozen.

HiPerGator jobs 55206079_0 through _2 completed the three paired fits.
[Three-seed aggregate and learning trajectories](native-mixture-prose.json) ·
[QMSum native direction diagnostic](QMSUM_NATIVE_DIRECTION_BYPASS.md)
