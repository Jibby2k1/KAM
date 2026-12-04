# Why a positive two-cue score can still miss an answer

For two binary cues $a,b\in\{-1,+1\}$, let the right answer have sign $-ab$. The model's score difference between the two candidates has four values. These values uniquely determine an offset $c$, a first-cue term $r$, a second-cue term $s$, and a mixed term $t$ through $m(a,b)=c+ra+sb-tab$. Here a positive $t$ favors the correct answer on average. It equals the average of the four margins after their signs are flipped when the first candidate is correct.

The exact weakest correct-answer margin is

$$t-\max\big(c+|r+s|,-c+|r-s|\big).$$

All four predictions are strictly correct when this number is positive. If $c=0$, $r=s=0.75$ and $t=1$, the correct-answer margins are $-0.5$, $1$, $1$, and $2.5$. The average is positive and the first corner still fails. Direct calculation exposes which condition matters. For same-sign cues, the weaker margin is $t-c-|r+s|$. For opposite-sign cues, it is $t+c-|r-s|$.

This identity applies to any four scores. It separates a two-cue score response from competence on every view. Applying it to margins from a frozen language model measures the excess of the interaction over the other score terms on that exact panel. It gives a direct interpretation of the outcome without changing the original accuracy decision. [Invented-language result](../../scripts/replay_inputs/quartz_interaction_canary/RESULTS.md) · [Frozen score decomposition](../../scripts/replay_inputs/quartz_interaction_canary/MARGIN_DIAGNOSTIC_PROSPECT.md)

Five theorems compiled with warnings treated as errors in Lean 4.23.0. The audit uses the cached Mathlib build and reports only the standard axioms. [Checked source](QuartetMargin.lean) · [Compiler audit](quartet-margin-lean-audit.txt)

On balanced quartets, standard convex pointwise loss already favors equal margins at fixed interaction strength. A separate proof gives the exact squared-deviation decomposition and motivates testing how a joint objective weights the weakest corner during learning. [Worked objective comparison](QUARTET_OBJECTIVE.md)
