# Separating the learning rule from the lookup

[Parent study and data construction](../votes/METHODS.md) · [Population experiment](population/) · [Pretraining means](training/means.csv) · [Pretraining decisions](training/decisions.csv) · [Prefix interventions](swap/means.csv) · [Intervention decisions](swap/decisions.csv)

## A controlled experiment in probability space

The [population protocol](population/PLAN.md) gives both outcomes of each binary context their exact probabilities. For a memory forecast v and a standalone forecast p, the combined prediction is r = .85p + .15v. If the true frequency is q, define

    CE(q,p) = −q log p − (1−q) log(1−p)
    L(t)    = t CE(q,p) + (1−t) CE(q,r).

Here t is the fraction of loss assigned to the standalone prediction. The halfway rule uses t = ½ and keeps the mixture share fixed at 15%. A decrease in mixture share would change the prediction itself. The [optimum](optimum/) and [partial restoration](partial/) results distinguish those operations. The [replay script](population/reproduce.sh) regenerates six tables from the known laws and checks all 38 decisions. These are deterministic calculations, with 17 initial conditions for each trajectory.

## A controlled experiment during text pretraining

The model sees a prefix. The bank looks up its last two tokens and supplies three continuations, one per distinct reference host. On an eligible training token let p be the model probability assigned to the observed token and v the fraction of the three votes it received. For fixed mixing, differentiating the new loss gives the ordinary per-token gradient times

    w = .85p / (.85p + .15v).

The lookup uses the prefix only. The observed token enters the training loss. At prediction time, the complete vote distribution is available. Inactive positions have weight one and use the reader alone. Among 1,161,289 training targets, 317,265 were eligible and 65,698 received a correct vote.

The first letter in each row names the reader, D for dot or P for projected hinge. The second letter names the training rule.

| Code | Rule | What it controls |
|---|---|---|
| N | Ordinary log loss | Independent training |
| M | Log loss of the fixed mixture | The effect of training with the bank |
| U | Ordinary gradients times the mean eligible weight within each M batch | Total assigned weight per update |
| B | Reassign M weights among similar eligible targets in each batch | Distribution of weights and coarse difficulty |
| H | Mean of the ordinary and mixed losses | Partial restoration using the current model’s own probabilities |

The third letter N or M gives the prediction rule, alone or mixed. Tables include both at steps 64 and 216. We retained 12 archived ordinary models and ran 48 additional fits, including 12 replays of M. Models share the same start within each architecture, tokenization, batch order, AdamW schedule, normalization by bytes and 216 updates. See the [parent study](../votes/) for the original two-token and one-token controls. Before each replay could supply a weight sequence, its maximum discrepancies had to stay below .00001 for the loss trajectory and .0001 for checkpoint entries. The first attempt at the last projected replay reached .000100613 for a checkpoint entry and stopped before supplying weights. One retry with unchanged code, seed and threshold reached .000067833 and passed. All twelve accepted replays met both tolerances. This is tolerance-based numerical agreement.

U and B are diagnostic interventions. They use the paired M trajectory and require extra offline work. B partitions eligible positions using the integer parts of log base four of the target training count and negative log base four of M's target probability. In each batch, visit bins in lexicographic order, randomly permute row-major indices in each bin and take the previous member cyclically. Leave singletons unchanged. NumPy uses default_rng(850000 + start) for each trajectory. No gradient flows through the reassigned weights. This preserves their histogram, including multiplicities, within every bin. U and B preserve the sum of the weights. Individual gradients point in different directions, so neither intervention fixes the length of their sum.

**Decision rule.** Compare B, U and H separately with M and N without the bank, then H with M and N with the bank, for each architecture and each family. Also compare P with D under H, both alone and with the bank. This gives 36 tests at step 216. Improvement over M is mitigation. A stronger pretraining result requires H to beat N both alone and with memory. The projected hinge needs to beat dot in both comparisons. We treat step 64 and the loss split as descriptive. The [first-step analysis](adam/) is a separate exploratory calculation. Its coordinate geometry uses the actual parameterization. Recomputing the AdamW formula at other stabilizers holds the gradients fixed and is not a training sweep.

## Can the standalone reader distinguish a change in address?

This second experiment uses the original readers trained with the two-token memory (M), with the weaker one-token memory (S) or without memory (N). S looks up only the final token on exactly the same eligible rows. No memory is added at inference. We measure the response of the reader’s own scores to changing a prefix. No answer labels enter the contrast.

For a prefix ending s,b,c after its initial byte, choose an alternative token d so that b,c and d,c both have bank entries but their vote multisets differ. Require s, b and d to be distinct. Minimize the absolute difference in reference counts, breaking ties by token ID. Let u be the vector of vote shares for b,c minus that for d,c. Write z for the bare logits.

    Key edit     R = ½ uᵀ [z(s,b,c) − z(s,d,c)]
    Control      R = ½ uᵀ [z(b,s,c) − z(d,s,c)]

Earlier tokens remain identical in each comparison. The control moves the edit back one position and fixes the last two tokens. It preserves the token multiset in each corresponding prefix. The control's common key may lack evidence. Both comparisons cancel every fixed output bias. R is also unchanged by adding a constant to all logits for any input, since the components of u sum to zero. An edited prefix can be unnatural. This comparison does not identify a unique internal circuit.

Define suppression as R under ordinary training minus R under training with memory. Positive means the reader is less aligned with the corresponding votes than the ordinary model. The four tests per reader and panel are M suppression at the key, its difference from the control, that difference minus its S counterpart, and the M difference after projecting away pure rescaling. For the latter, center each logit difference over the vocabulary. Remove the component of the training-induced difference parallel to the ordinary one separately for every pair. The first three tests must pass for a key-specific result. The fourth asks how much survives beyond scale.

For a descriptive breakdown write A for the vocabulary projection and h for the hidden-state difference. The exact identity

    A₀ h₀ − A₁ h₁ = ½(A₀+A₁)(h₀−h₁) + ½(A₀−A₁)(h₀+h₁)

splits the change equally over both orders of replacing the two factors. Apply ½uᵀ to obtain the two contributions. This is a decomposition in the matched coordinates. Reparameterizing one model can move attribution between factors. [Coverage](swap/support.csv) counts qualifiers and groups.

## Uncertainty and reproducibility

Each study uses the same six starts 7311–7316. Web uses 128 evaluation hosts and 10,920 targets. Technical uses 34,863 targets from Godot, OpenTelemetry, Electron and CCOS, with 428 site-days and equal site weight. Use token-level negative log likelihood averaged before exponentiation for perplexity. Tests use bits per byte for pretraining and nats per qualifying contrast for the prefix experiment. Positive savings favor the first arm.

Resample complete hosts and publication days within each technical site, pairing arms, averaging the starts inside each source and recomputing each ratio. The pretraining study uses 50,000 draws with seed 859917 and 36 tests. The intervention study uses 40,000 draws with seed 869917 and 16 tests. Apply Bonferroni correction to each study's 95% percentile intervals. Require a mean of at least .001 in the reported base unit, an adjusted lower bound above zero, at least five favorable starts and all one-group deletions favorable. Use a symmetric negative rule. Require both panels for transfer within the experiment and both readers for a common mechanism.

These are conditional results on previously examined sources with fixed supplied token boundaries, a common bank and recurring addresses. Dates can coincide across technical sites. The aggregate release allows verification of reported arithmetic. Recomputing source resamples and retraining text readers requires the private text, model and group records. For the population study, use Python 3.12 and NumPy 2.3.5. The formal checks use Lean 4.23.0 and matching Mathlib.

For a local check run `python3 verify.py` and `node test.cjs ../../../demo/compensation.html` from this folder in a checkout. Each proof folder contains its own check script and compiler output. Regenerate the plots from the included aggregate tables in a clean copy. The pretraining weight writer initially rejected string digests before saving the first fit. Its numeric and string checks were separated. A prefix-study checksum initially used the wrong relative directory. We confirmed the same digest under both path conventions before continuing. Neither change touched model computations or statistical decisions.

## Can the edited-prefix test detect a known preference?

This is a follow-up designed after seeing the preceding null comparison. Reuse the same 9,398 qualifying histories. Each model has its own training history. In one first-block head, multiply the unnormalized attention weight of a chosen position by 32 starting at input index two. D1 favors the immediately preceding position, D0 the current position and D2 the next earlier position. DN has no preference. P uses the projected hinge. A final N after the digit means removing the trained preference throughout the frozen model at evaluation. No model sees a vote or outcome to compute its response.

Define selectivity J as R at the key minus R at the earlier edit. Use the same paired resampling rules with 40,000 draws, seed 879917 and adjustment for 22 comparisons. To pass the positive control for dot on each panel, J for D1 must pass both against zero and against DN, D0, D2 and D1N. To demonstrate reversal, −J for D2 must pass and D2 must fall below DN. Compare P1 against zero, PN, P1N and D1 as well. These are response measures on edited histories. The model may become more sensitive to the selected position even when that harms natural predictions.

The additional technical sensitivity analysis for the gradient experiment resampled 405 calendar dates jointly instead of treating days from different sites as independent. It changed none of the 36 original decisions. Independent reconstruction also recovered every top-one count, with maximum perplexity discrepancy below 1.7 × 10⁻¹² across 240 summaries.

The calendar check concerns the 18 technical comparisons. The Web host comparisons are unchanged by construction. The independent replay of the new runs matched every top-one count. Comparing these repeat mixed fits with the earlier study instead, 6 of 26,688 group-level top-one counts drifted by one. The maximum site loss change was below .00000038 bits per byte. See [calendar sensitivity](training/calendar.csv).
