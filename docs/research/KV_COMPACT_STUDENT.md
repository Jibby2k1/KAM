# What can a compact memory selector learn from a longer-context teacher?

A frozen long-context prediction previously helped choose between two exact K/V records on web text and independent New Zealand audit reports. We now fit a 1,601-parameter selector from the shorter prediction and the compact reader's visible query and record features. The student uses one pre-branch observation per target and a separate short-context prediction. The teacher sees the two counterfactual branch distributions and the full causal context during training. [Earlier teacher comparison](KV_STRONG_REFERENCE.md)

## What the reader sees

The shared scorer computes `f(A,B) − f(B,A)`, so reversing the record order reverses the decision margin. The inputs are attention and record/group statistics, short-model confidence, and an optional successor pointer. The pointer can name only an already-observed token from older history. We compare four equal-size arms with long, short or shuffled-long teacher labels, and long labels with the pointer features zeroed. All arms share 768 updates per fit, paired initialization and a calibration-only choice of how much existing pair attention to add to the learned score. Three sizes vary the number of distinct training hosts at the same update count.

Lean verifies antisymmetry, cancellation of shared symmetric terms and zero self-score. An unrestricted underlying scorer can represent every antisymmetric comparison through this construction. A particular finite-width neural scorer can represent only the comparisons its inputs and network support. [Swap proof](SwapScore.lean) · [Axiom audit](SwapScore.audit)

## What two visible coordinates tell us

![Calibration heat maps for memory choices, grouped by the pair-attention difference and the difference in attention-weighted value distance](../demo/kv-student-geometry.png)

Calibration pairs with nearly the same attention-share and value-distance coordinates often received opposite teacher choices. All 43 plotted groups contain at least a quarter of each teacher direction. Together they account for 97.5% of calibration pairs. Even a hindsight choice within each of the 100 decile cells recovers only **5.4%** of the per-pair hindsight gain on these data. That ceiling describes this two-coordinate grouping. The full student observes additional features.

For weighted positive and negative advantages `P` and `N` in a cell, the best common choice realizes `|P − N|`. A decision with access to each case can realize `P + N`, leaving a gap of `2 min(P,N)` when the cell contains conflicting cases. Lean verifies the attainable bound and that refining the observation cannot lower it. This explains why widening a scorer alone cannot recover a distinction absent from its inputs. [Observation ceiling proof](ObservationCeiling.lean) · [Axiom audit](ObservationCeiling.audit) · [Calibration aggregate](kv-student-geometry.json)

## What learned on held web hosts

The 36 matched fits completed on HiPerGator. On 23,040 held targets from 171 web hosts, the audit exactly reproduced all 46,080 prior FP32 pair utilities and reference decisions. These hosts were excluded from student fitting and calibration. The long teacher's result on this panel was already known when we chose the experiment.

| Full-budget comparison | Gain (millionths of a nat/token) | 95% paired interval |
| --- | ---: | ---: |
| Long-teacher student vs pair attention | 14.49 | [2.03, 28.13] |
| Long-teacher student vs short-teacher student | 9.65 | [−1.30, 21.11] |
| Long-teacher student vs shuffled-long student | 14.47 | [0.30, 29.40] |
| Long-teacher student vs long-teacher student without pointer | 7.18 | [−3.78, 18.26] |

The two primary intervals account for their joint comparison and resample whole web hosts. The last two rows are secondary. The student captures **2.2%** of the long teacher's improvement over pair attention. The experiment misses its advance criterion because the long and short students have unresolved separation. The successor pointer contains the actual target on **0.34%** of short-top-eight misses, before enforcing an equal-size combined shortlist.

![Teacher agreement by training epoch and held gain by number of training hosts for four matched selectors](../demo/kv-student-learning.png)

Teacher agreement stays near 50% across training checkpoints. The long student's held gain has no monotonic increase across the three training-host budgets at equal updates. Shading shows the range over three seeds. The calibration agreement is measured before adding the attention prior, and held utility uses the calibration-selected prior. The reader still needs a separate short-context forward pass under this protocol.

HiPerGator capture **55160372**, fit **55160373**, audit **55160374**, and evaluation **55160375** completed with no Bala GPUs. The first launch stopped before model scoring due to a stale fixture import. [Aggregate held scores and learning traces](kv-student-web.json)
