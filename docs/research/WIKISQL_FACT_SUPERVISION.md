# Does supervision teach a frozen reader to follow a fact edit?

**Correctly labeled fact edits did not improve the frozen reader over the matched controls.** The learned correction got all four presentations right in 36 of 48 family-by-seed cases, the same count as the shuffled-label control. It missed both average and weakest-answer margin criteria. The experiment covers a four-parameter attention correction on reused development data.

![Correctly labeled fact edits do not improve the average or weakest answer margin over the matched controls.](../demo/wikisql-fact-supervision.png)

## What changed

Each of 48 compact WikiSQL families contains the original table, one fact edit that reverses the correct answer, and one equally long edit that leaves the answer unchanged. Both option orders are present, and the question and options stay fixed within each order. A family passes the strict test only if factual and changed answers are both correct in both orders. The experiment reused three frozen Llama checkpoints and split the existing families into 32 fit and 16 monitor groups by hash before fitting.

The read correction interpolates between protected and full attention on the question tokens before the options, using only the current hidden states. Four coefficients cover consecutive layer pairs within blocks 9–16. Stock Flash and protected logits reproduce the archived margin values exactly. Fit a local linear response with symmetric finite changes to those coefficients. Train each arm with the same 64 Adam steps and radius constraint. Match coefficient norm before scoring the three learned readers through the original nonlinear model. Flash remains an unchanged reference.

The directed arm sees both the factual and correctly labeled changed tables. The same-answer control uses the factual and irrelevant-edit tables. The shuffled control sees the same prompts as the directed arm but permutes changed-answer orientation between fitting families. This permutation preserves answer-letter counts and changes the correct orientation for 14 of 32 fitting families. Every arm uses both option orders. [Prior causal localization](WIKISQL_LAYER_BAND_DEVELOPMENT.md) · [Optimizer motivation](QMSUM_PAIRED_FISHER.md)

| Reader | All four correct | Average gold margin | Weakest gold margin |
| --- | ---: | ---: | ---: |
| Protected | 34/48 | 1.788 | 0.559 |
| Same-answer labels | 35/48 | 1.817 | 0.581 |
| Shuffled edit labels | 36/48 | 1.805 | 0.567 |
| Correct edit labels | 36/48 | 1.801 | 0.574 |
| Full Flash | 37/48 | 2.097 | 0.811 |

On the primary control comparison, correctly labeled edits lower the average gold margin by **0.016 logits** versus same-answer supervision, with a paired 95% interval of **[−0.032, −0.003]** for the signed gain. The weakest-answer gain versus shuffled is **+0.007 [−0.007, +0.020]**. The prespecified sham-shift check passes. Intervals resample complete monitor families with all three seeds paired. The 48 cases in the table are family-by-seed cases, drawn from 16 distinct monitor families. [Numerical decision](wikisql-fact-supervision.json)

Correct answer labels alone did not produce a better correction in this trainable subspace. Full Flash retains a larger positive margin, leaving open whether the chosen pre-option rows, shared coefficients or local approximation prevent the restricted reader from using the signal. This screen leaves source transfer and ordinary next-token improvement untested. HPG jobs **55251900**, **55252337**, **55252918** and **55252954** completed without Bala GPU reservations.

## An oracle test of headroom

Allow a separate label-informed correction for each opened family. Keep the four coefficients, radius and row count fixed, and move the edit from the question rows to the region after options begin. The exact gain on the weakest answer is **+0.005 [−0.025, +0.042] logits** over the question-only placement. The split placement has the largest point gain over protected, **+0.067 [0.029, 0.112]**, versus **+0.139 logits** predicted by its linear surrogate. The local optimizer achieves its certified objective to less than \(6\times10^{-13}\) logits. The exact reader recovers only part of that predicted improvement. HPG jobs **55254111** and **55254656** completed without Bala GPU reservations. [Headroom report](WIKISQL_CORRECTION_HEADROOM.md)
