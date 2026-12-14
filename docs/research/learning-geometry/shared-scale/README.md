# Can confidence change which model wins?

**Yes, even with every within-group ranking fixed.** On previously scored books, prefix-history training helped distinguish the right token from others in the same group at the shared scale fitted on abstracts. Letting each model use its own fitted scale erased that advantage within uncertainty. Once each decoder also had to choose the group itself, even the shared-scale comparison was unresolved.

![History compared with baseline as confidence changes](shared.png)

[Try the measured curves](https://www.raulv.dev/KAM/results.html#shared-scale) · [All curves](curves.csv) · [Paired comparisons](contrasts.csv)

### Which question does each comparison answer?

We split tokens into those seen in the current prefix and those still absent. A model has to put probability on the right group, then choose the token within it. Fix the first choice to be the same between models and measure the second. Negative differences favor history training. Units are millinats per target.

| Paired comparison | History minus baseline or change in gap | Simultaneous interval |
|---|---:|---:|
| Original scores, equal group probabilities | −21.95 | [−24.09, −19.82] |
| Common scale fitted on abstracts, equal group probabilities | −8.78 | [−10.55, −7.03] |
| Change from common to individual scaling | +10.16 | [+9.56, +10.76] |

The specified reversal test at the common fitted scale **failed**. All 16 starts favored history at both shared settings. With individual scaling the gap became +1.38 [−0.22, +2.95]. At the common scale, restoring each model's original group probabilities added 9.83, giving +1.05 [−0.91, +2.99]. These two intervals are descriptive with the same tails. At the exploratory shared scale 0.55, history cost 3.71–5.17 across the four settings. Scale can reverse the comparison, even though the development-selected common scale did not.

### How a small scale difference moves the comparison

The average common inverse temperature was 0.8071. The baseline's individual fit averaged 0.8024 and history's averaged 0.8119. On books, conditional loss increased with inverse temperature at both individual settings in all 64 start-by-setting combinations per model. The abstract calibration optimized full-vocabulary loss, whereas these slopes measure conditional loss on books. Both the source and the objective differ.

For each model and fit multiply the conditional loss slope at the common scale by its actual change in inverse temperature. The baseline's linear change averaged −5.174 and history's averaged +4.982. Their difference was +10.156 against +10.157 measured. The two positive curvature remainders nearly canceled. We checked that every observed change lay between the two endpoint tangent estimates. This is a local explanation of the measured shift, not a rule for selecting a scale on a new corpus. [Slope accounting](slope-summary.csv)

### Putting the group choice back

![Full-prediction comparison](contrast.png)

Raw perplexity fell from 726.57 to 717.81. Fitting both group odds and individual temperatures on separate abstracts gave 498.99 and 499.59 respectively. The latter gap was inconclusive. The two calibration adjustments improved absolute results for both models. The comparison with the largest relative advantage for history was a worse absolute predictor than using both adjustments.

We replayed training and checked the saved training traces, model and optimizer signatures, calibration coefficients, raw and individually scaled losses per work. Frozen model state hashes agreed before and after scoring. The new scale replay used 25 L4 allocations totaling 2,102 GPU seconds. The earlier rank replay used 25 totaling 2,684. Both evaluated the same books. Positive slopes concern the held book evaluation at the chosen scale. They do not establish a general advantage of one attention mechanism.

## Why a model can lose rank yet improve probability

Give three tokens probabilities of 34%, 33% and 33%. The correct token is first. Change those numbers to 36%, 37% and 27%. The correct token now ranks second even though its probability rose.

For correct-token mass p in a group of mass G, a rank r means at least r tokens in that group have probability at least p. Hence rp ≤ G. If u = rp/G, the fraction of that ceiling reached by the target, we get

    −log p = −log G + log r − log u.

On 30,319 previously unseen-in-prefix targets, the history model's three changes contributed −9.40, +7.87 and −19.01 millinats per original prediction. That sums to −20.54. Seen targets added +8.42, leaving −12.13 overall. The ceiling term contains rank by construction. This is accounting and cannot identify a causal path.

When the correct token fell in rank, it lost probability 73.48% of the time for new tokens and 87.86% for repeated tokens under history training. For the constant control the figures were 75.00% and 88.63%. All eight simultaneous bounds for majority and mean damage cleared the thresholds. These subsets depend on model outcomes. [Tests](tests.csv) · [Log-rank contributions](budget.csv)

## Why temperature changes the gap

At each position keep the correct token's group fixed and subtract the correct score from every eligible logit to get differences dᵢ. Put β = 1/T. The correct token now has score zero, so its conditional loss is

    L(β) = log Σᵢ exp(β dᵢ).
    L′(β) = Σᵢ pᵢ dᵢ
    L″(β) = Σᵢ pᵢ (dᵢ − L′(β))².

The first derivative compares the model-weighted score with the true score. The second measures spread under that model's own probabilities. Every loss curve is convex. The difference of two such curves can bend in either direction because its second derivative is the difference between two variances. For β positive, within-group order never changes.

[Rank bounds](RankBudget.lean) · [Loss derivatives and order](Scale.lean) · [Rank axioms](RankBudget.log) · [Scale axioms](Scale.log). Run `sh verify.sh` with Lean and Mathlib 4.23.0 available. These proofs concern finite real-valued scores. The GPU runs used floating point and checked slopes and curvature numerically on the first 16 windows at unit and common fitted scale.

## Design and scope

Each fit used 512 updates × 32 sequences × 150 targets, or 2,457,600 training-target exposures. A history helper applied a training-time adjustment to tokens absent from the prefix. In the baseline the adjusted loss saw detached decoder scores and the decoder learned from ordinary loss. We evaluated bare decoder scores, without adding the online helper. Both treatments used identical data order within pairs. The comparison averages dot and radial attention, hard and transition-smoothed labels and 16 paired starts. A work contributes one 150-target window. These 256 book windows were previously inspected. The same works recur across settings. Replicates are not additional works.

For each pair the common inverse temperature minimizes the sum of both models' full-vocabulary losses on the same 128 abstract windows, over [0.0001, 4]. Each individual fit minimizes its own loss there. For the comparison fix the group probabilities to the baseline's raw values for both models, then vary the confidence inside each group. Thus differences in total loss equal differences in conditional loss. With each model's own raw group probabilities, add the separate group gap. The earlier fitted group odds in [the crossed comparison](crossed.csv) are a different choice again. Pooled perplexity means the exponential of the pooled log loss.

All reported effects are paired. The primary family uses 50,000 crossed resamples of 16 starts and 256 works, PCG64 seed 81521, percentile tails 0.025/3. It covers unit and common fitted inverse temperatures at equal group mass, and the shift from common to individual scaling. Other rows and curves are descriptive. The [prior crossed comparison](crossed.csv) used pointwise intervals with 20,000 draws. The [rank tests](tests.csv) used 50,000 draws with tails 0.025/8. All figures describe this training recipe and opened panel. Attention superiority and transfer to a new source remain unestablished.
## Two perfect rankings, opposite winners

Consider two questions with two possible answers each. Let x be the odds of the wrong answer relative to the correct answer. If x is less than one, the right answer ranks first. The right answer has probability 1/(1+x), so the two losses add to log((1+x₁)(1+x₂)). Doubling every logit squares each odds ratio.

| Wrong-to-right odds on the two questions | Product at β = 1 | Product at β = 2 |
|---|---:|---:|
| A has 0.90 and 0.10 | **2.0900** | 1.8281 |
| B has 0.55 and 0.55 | 2.4025 | **1.69650625** |

The smaller product wins because log is increasing. Both models always get both questions right. A wins at one shared scale and B at the other. No separate temperature fitting is required for this possibility. [Formal comparison](Reversal.lean) · [Axioms](Reversal.log)
