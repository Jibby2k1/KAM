# When the starting point matters

A change of names can preserve the rules of a game. It can also erase information. In a toy process where all 16 names were interchangeable, cyclic training helped our small decoder. On measured phone motion, the same augmentation made it worse.

![Observed transition structure, pooled displacements and held-out learning curves](motion.png)

Each row in A shows what followed a particular change in acceleration. The bright corners show how strongly some extreme bins repeat. In B we pool transitions with the same jump modulo 16, weighting by observed training mass. This spreads the same pattern along each diagonal. C shows how effectively a decoder trained under different rules predicted motion for held-out people.

## A failed transfer led to a useful control

We first generated 64-step sequences from 16-state transition matrices with stronger or weaker repetition. A hidden change after 16–48 transitions could redraw the matrix while retaining or switching its strength. We learned prior probabilities for no change, redraw with retained strength and redraw with switched strength by maximizing sequence likelihood without event labels. The shared control assigns both redraw types equal weight. Both methods update posterior probabilities causally on observed transitions.

Over three training sets of 4,096 paths and six independent test cells of 2,048 paths each, separate priors saved 0.000169 nats per transition [0.000131, 0.000206] under the training event mix (70%, 24%, 6%). Reversing the two redraw frequencies cost 0.000450 [0.000407, 0.000492]. Both unchanged strata met the 0.002 noninferiority margin versus shared. Against never resetting, separate priors cost 0.00382 on unchanged strong repeats. Intervals use paired path resampling within cells, conditional on the three fits. The reversed mix is a descriptive stress test. [Synthetic results](synthetic.csv) and [mixture comparisons](eval.log).

On phone motion, frozen separate and shared priors gave perplexities 13.64 and 13.63. Refitting the priors gave 13.61 for both. A simple transition table trained on the same participants reached 9.01. All four direct transfer criteria failed. [Sensor scores](motion.csv) and [paired comparisons](motion-delta.csv).

## What does an imposed symmetry cost?

Let X be the current bin, Y the next bin, and D = (Y − X) mod 16. A one-step predictor invariant to shifting both bins by the same amount can only use their difference. Its best possible log loss is H(D). An unrestricted one-step predictor can attain H(Y | X) = H(D | X). The cost of the constraint is therefore

    H(D) − H(D | X) = I(X ; D).

For example, staying in bin 0 and staying in bin 8 both have zero displacement. A cyclic table must give them equal probability. The observed data can favor one over the other.

Plugging in participant-balanced frequencies gives 0.23577 nats on train and 0.23585 on test. A displacement table fitted on train lost 0.23335 nats on test versus a full table fitted with the same weighting and no smoothing. These empirical estimates can be biased by sample size. The main 9.01 baseline instead pools training transitions and adds 0.5 per cell.

[Lean](Displacement.lean) checks the algebraic reduction and the per-displacement log-loss identity, including zero joint mass, under the stated positivity and factorization assumptions. [Lean 4.23 audit](proof.log). The entropy optimum argument here concerns one-step tables. A decoder can infer additional information from its history. The proof does not predict its loss penalty.

## Neural follow-up on the same opened participants

| Training rule | NLL | Perplexity | Change under cyclic relabeling | Change under reversal |
|---|---:|---:|---:|---:|
| Original | 2.03646 | 7.66 | .569 | .174 |
| Random reversal | 2.05784 | 7.83 | .556 | .062 |
| Random cyclic shift | 2.21636 | 9.17 | .066 | .073 |

Change is mean total variation after undoing the transformation on output probabilities. The cyclic test shifts by five. Augmentation uses an independent uniform shift per window or a fair coin for reversing bin ranks. Reversal approximates changing the sign of a difference. All 65 symbols move together. The original decoder saved 0.16236 [0.15143, 0.17290] nats per target versus the smoothed table and 0.17989 [0.16670, 0.19287] versus cyclic training. Reversal saved 0.15852 [0.14545, 0.17104] versus cyclic training. All three paired comparisons exceeded 0.01 and were positive in each start. Intervals use 40,000 paired participant resamples with Bonferroni correction across three comparisons, conditional on these starts.

The decoder uses two causal blocks, width 48 and three heads. Each fit sees the same 128 AdamW updates at learning rate .002, with 256 windows sampled with replacement per update within paired starts. We ran nine fits on an Apple M5 using float32 scaled dot product attention. Explicit CPU attention agreed within 0.000003 maximum absolute logit error on the replay sample. Suffix edits left earlier predictions unchanged within tolerance. [Trajectories](geometry.csv) and [audit](audit.log).

## Data and limits

We used the [UCI Human Activity Recognition Using Smartphones dataset](https://doi.org/10.24432/C54S4K) by Anguita and colleagues under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected total x acceleration, took alternate windows per participant to avoid adjacent overlap, and differenced the first 66 readings. Training quantiles define 16 bins. Each sequence gives 64 next-bin targets. No activity labels enter the models. The official split yielded 3,680 training windows from 21 people and 1,475 test windows from nine others (94,400 test predictions per fit). No exact 32-reading span crossed the split. NLL weights each test participant equally, then averages starts. Perplexity is its exponential.

The recording pipeline includes preprocessing. This study evaluates recorded sequences and makes no live forecasting claim. The neural follow-up reused participants examined in the failed transfer. This establishes a small controlled example of a symmetry assumption changing predictive performance. It gives no general KAM win.

[Training probabilities](transition.csv) · [Displacement projection](displacement.csv) · [Information audit](info.log) · [Reproduction](REPLAY.md)
