# What does the student learn from a memory teacher?

**The student learned to predict whether a token appeared in distant memory. It paid a larger price in predicting which token came next.** Isolating the teacher’s advice about memory membership made this tradeoff stronger. The pattern held on all three previously examined panels after 32 updates. The experiment passed the test for keeping the membership signal and failed both tests for better overall predictions.

![The web gain from predicting the group improved by 3.4032 millinats, while within-group prediction worsened by 4.5056. All three edits to the teacher lost to self-distillation on web and APNIC. On DataCite the token-only edit had a small mean advantage.](teacher-parts.png)

## How we separated the two predictions

Suppose the text mentions “inflation” earlier in a report. We can ask how much probability the decoder assigns to **all tokens mentioned earlier**, then how much of that share it gives to “inflation.” A decoder can improve the first probability and worsen the second. Every candidate token belongs either to the visible distant memory or to its complement.

Write C for the group of the actual next token y. For any positive prediction u,

$$
-\log u(y) = -\log u(C) - \log u(y\mid C).
$$

The first term scores the group. The second scores the token given its group. The same partition lets us change either part of the teaching signal. We use the frozen short-context decoder as the self-distillation control and an equal probability mixture of two memory readers as the full teacher. The readers use either peak vote features or learned distribution features.

| Teacher | Group probability | Token probabilities within each group | Teacher perplexity on the training text |
|---|---|---|---:|
| Self | Decoder | Decoder | 44.03 |
| Group only | Memory | Decoder | 42.73 |
| Token only | Decoder | Memory | 35.85 |
| Both | Memory | Memory | 34.79 |

Each student received 75% of its loss from predicting the actual next token and 25% from predicting its frozen teacher’s probability distribution. The teacher saw the prefix, with target label values hidden. At evaluation the student saw only its ordinary short context. We used the memory partition afterward to score its probabilities.

## What happened to the students?

Perplexity is the exponential of token-weighted log loss averaged over three paired seeds. Lower is better. **All four continuations worsened average log loss from the starting checkpoint on all three panels.** A relative gain at this short budget can mean less deterioration.

| Student | Web | APNIC | DataCite |
|---|---:|---:|---:|
| Before continuation | 35.576 | 40.067 | 48.125 |
| Self | **35.799** | **40.441** | 48.302 |
| Group only | 35.839 | 40.520 | 48.429 |
| Token only | 35.829 | 40.475 | **48.275** |
| Both | 35.861 | 40.550 | 48.372 |

The following table measures gains over self-distillation in millinats per target. Positive means lower loss. The group and within-group columns add to the total before rounding. Brackets show paired 95% intervals for total loss.

| Panel | Teacher edit | Group gain | Within-group gain | Total gain |
|---|---|---:|---:|---:|
| Web | Group only | +3.403 | −4.506 | −1.102 [−1.397, −0.801] |
| Web | Token only | −2.516 | +1.668 | −0.848 [−1.076, −0.608] |
| Web | Both | +0.118 | −1.845 | −1.726 [−1.961, −1.489] |
| APNIC | Group only | +3.465 | −5.427 | −1.962 [−2.237, −1.673] |
| APNIC | Token only | −2.343 | +1.510 | −0.832 [−1.038, −0.640] |
| APNIC | Both | +0.282 | −2.986 | −2.704 [−2.901, −2.502] |
| DataCite | Group only | +4.449 | −7.058 | −2.609 [−3.074, −1.951] |
| DataCite | Token only | −3.145 | +3.721 | +0.577 [+0.112, +1.226] |
| DataCite | Both | +0.140 | −1.583 | −1.443 [−2.183, −0.158] |

The token-only edit reversed the component pattern on every panel. Its mean DataCite advantage over self appeared in two seeds. Its three seed gains were +1.217, +0.907 and −0.394. The intervals hold the fitted seeds fixed.

### Three decisions at the locked endpoint

1. **Keeping the group signal passed.** On web the full teacher’s group gain B was +0.118 [0.047, 0.188]. The group-only gain M was +3.403 [3.118, 3.696]. The paired difference M − 0.5 B was +3.344 [3.069, 3.623], above the chosen half-retention margin. M was positive in every web seed and in the mean on each publisher.
2. **Improving over self failed.** Group-only needed a web gain of at least 0.1 in every seed, a positive lower endpoint, positive publisher means and at most one millinat of additional loss per web miss. It failed each check. On the 38,205 web targets present in memory it gained 5.081 per hit. On the 15,794 other targets it lost 16.059 per miss. These are total next-token losses divided by the respective stratum counts.
3. **A consistent benefit from removing the within-group edit failed.** Compared with using both edits, group-only gained +0.624 [0.318, 0.920] on web with all three seeds positive. It gained +0.742 on APNIC and lost 1.166 on DataCite. Both publisher means had to favor the change.

### Why two clean teacher edits can interfere

The changes to the teacher probabilities are orthogonal in the Fisher metric of the original decoder. Their gains in teacher log probability add exactly for each token. Yet the student receives a probability distribution as its training target. Assigning more mass to the memory group also increases the weight of the changes within that group. The two changes can therefore interact in the student gradient even before an optimizer step.

For the web students, the gain from both edits minus the two separate gains was +0.223 [0.145, 0.303]. This is a descriptive interaction. The result does not identify how much comes from the teacher’s probabilities, shared student parameters or optimization. The [worked derivation and formal checks](FACTORS.md) separate the probability identities from the empirical training result.

## Scope and checks

* This follow-up uses previously opened panels. The earlier teacher study exposed the web endpoints for self and both and motivated this question. The new two edits and decision rules were fixed before running the follow-up. The web diagnostic covers 64 hosts outside the gate fit and calibration groups. Earlier model development had monitored these hosts. APNIC and DataCite had prior outcomes too.
* Three paired seeds began at decoder step 8,832 with independent copies of the same model and AdamW state within each seed. Each student had 2,188,680 trainable parameters. The first 32 article batches of the earlier schedule were all from The Public Domain Review, totaling 256 windows and 31,081 target positions. Each article was consumed before its one update. The preceding training history included substantial reuse. The comparison describes one short continuation.
* The learning rate was 0.00003, with clipping at one on every update. Both endpoint students reproduced the earlier decoder and Adam fingerprints at 0, 8 and 32 updates. All archived web scores matched exactly. The full parameter gradient agreed with backpropagation of the analytic per-logit derivative within 2.8 × 10⁻¹² relative error. The four sampled challenges to future inputs produced zero difference. These checks establish numerical agreement under the tested setup.
* The central 95% intervals use 24,000 paired resamples of 64 web hosts (53,999 targets), 44 APNIC dates (68,510) or 31 DataCite dates (36,896), with PCG64 seed 731952. Each draw keeps all arms and seeds together and weights by target count. Intervals are conditional on the three fits and unadjusted. This exploratory study cannot establish a general advantage in pretraining, transfer to new publishers, or superiority over a competing attention architecture.

[Aggregate scores](PARTS.safe.json) · [Arithmetic and decision checks](teacher_parts_analysis.py) · [Plot source](plot_teacher_parts.py)

Run `python teacher_parts_analysis.py` to check the aggregate identities and decisions. Run `python plot_teacher_parts.py` with Matplotlib installed to redraw the figure. Rebuilding bootstrap intervals requires private group-level records. The aggregate keys self, membership, within and half correspond to Self, Group only, Token only and Both.
