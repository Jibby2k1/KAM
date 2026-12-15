# A change in the model can be hard to imitate and still add little predictive value

Restoring the starting lengths of the model’s learned directions changed which words it favored. A single confidence multiplier could reproduce less than 0.2% of that change on two external samples. **Whether the edit improved prediction depended on where we fitted the multiplier.** Our test for a consistent advantage failed.

![Unexplained distribution change and paired predictive gains with training and book calibration](temperature.png)

## What changed when we used a different calibration sample?

The underlying models, evaluation windows, raw and edited predictions, rank changes and descriptive KL fits matched exactly across the two replays. We fitted separate positive score multipliers for the original and edited models. These are inverse temperatures. A number above one sharpens the prediction, while a number below one flattens it.

| Source used to fit the multiplier | Europe PMC | Kubernetes | Reuters | BillSum |
|---|---:|---:|---:|---:|
| None | +0.1262 | +0.2297 | +0.0016 | −0.0149 |
| Training labels | +0.0084 | +0.0734 | +0.0215 | −0.0070 |
| Separate book labels | +0.1284 | +0.1922 | −0.1466 | −0.0803 |

Entries are mean log-loss savings from the edit in millinats per token across four variants. Positive favors reset. The original uncalibrated Kubernetes gain corresponds to about 0.023% lower perplexity.

- **Training labels** gave multipliers near 1.05. No external variant cleared the adjusted test against its separately calibrated control. Neither of two training-fitted attempts to mimic the edit directly yielded a reliable additional gain for reset.
- **Book labels** gave multipliers near 0.63. Reset won all eight external comparisons when the two predictors each had their own fit. With the same fitted multiplier on both, only six of eight passed. The two inconclusive cells were centered variants on Europe PMC. In the random centered case the saving was 0.0745 [−0.0032, 0.1493]. Two of four Reuters variants suffered reliable losses with separate fits.
- **Feature specificity** also missed the decision rule. In the first study reset beat a uniform change in eight of eight external comparisons and shuffled changes in six. With book calibration it beat those controls in eight and seven respectively. We required both controls in all eight.

Neither fitting procedure established that confidence alone explains the gain. Nor did the edit meet the stronger requirement of beating all the calibration controls. These are opened samples. We would not deploy a global reset on this evidence.

## The choice of calibration text mattered far more

Compare the unchanged model to itself after fitting on book labels. The following numbers are descriptive averages across variants in millinats per token.

| Evaluation text | Saving from book calibration alone | Extra saving from resetting lengths with separate fits |
|---|---:|---:|
| Europe PMC | −35.35 | +0.128 |
| Kubernetes | +102.48 | +0.192 |
| Reuters | −404.86 | −0.147 |
| BillSum | −589.14 | −0.080 |

Book calibration reliably helped Kubernetes and hurt Reuters and BillSum. The negative Europe PMC mean did not clear the adjusted test. Training-label calibration increased mean loss on both external samples. Beating a poorly transferred calibration baseline is a weak basis for choosing an architecture.

## A visible change can have little effect on accuracy

A confidence multiplier cannot swap the order of two words. Restoring the original projection lengths did change the winner, but most changes had little net effect on the number of correct predictions.

| Opened sample | Strict winner changes | Net correct | Model-token evaluations | Change in accuracy, percentage points |
|---|---:|---:|---:|---:|
| Europe PMC | 5,326 | +36 | 2,457,600 | +0.00146 |
| Kubernetes | 2,128 | −7 | 960,000 | −0.00073 |
| Reuters | 13,843 | −120 | 4,915,200 | −0.00244 |
| BillSum | 8,757 | −74 | 4,915,200 | −0.00151 |

Each token is evaluated under four variants and 16 starts. These are repeated evaluations, not independent examples. Strict changes exclude ties in either prediction. Net correct includes all positions and cannot distinguish swaps between wrong guesses from offsetting gains and losses. [Winner counts](winner.csv)

### Why the two measurements can disagree

The best single score multiplier left 99.92% of the edit’s forward KL unexplained on Europe PMC and 99.90% on Kubernetes. The total changes were only 3.884 and 3.958 millionths of a nat per position. On Reuters and BillSum the residual fractions were 99.20% and 98.45%.

Yet on Europe PMC the training-fitted mimic saved 0.0921 millinats per target compared with 0.1262 for the reset. On Kubernetes the figures were 0.1273 and 0.2297. These are averages across four variants, so a tiny global confidence change produced about 73% and 55% of the mean raw prediction gain. The descriptive KL calculation and the prediction comparison use different fits and samples. These percentages are ratios of average gains, not a causal partition of the improvement.

There is an exact reason to keep the two questions separate. Write r for the original probabilities, p for the edited probabilities, d for the change in logits and y for the target distribution. Then

    log-loss saving = ∑ᵢ (yᵢ − rᵢ)dᵢ − KL(r ‖ p).

A change helps when it moves scores toward the target enough to pay for the distribution shift. The alignment term depends on which token is correct. Distribution distance alone cannot measure that. Notice the reversed KL direction here compared with the descriptive temperature fit. [Lean gain identity and criterion](Payoff.lean) · [Axioms](Payoff.log)

### Why the count changed from seven to eight

The original study found a reliable uncalibrated benefit in seven of eight external comparisons. Here all eight cleared the new study’s threshold using the same observations. The centered random Europe PMC estimate was 0.0970 millinats in both. We repeated the calculation across both bootstrap seeds and both scoring precisions. In each case the lower bound became positive when adjusting for 128 comparisons instead of 256. The original conclusion stands. This is a sensitivity check, not fresh evidence. [All eight calculations](threshold.csv)

## A worked example

Suppose the top two words A and B have probabilities 0.50 and 0.30. An internal edit changes them to 0.35 and 0.45. Everything else still has total mass 0.20. A positive score multiplier preserves A’s lead, so there is no temperature that matches this edit.

How close can **any** distribution get if we insist only that A stays at least as probable as B? Average the edited pair to 0.40 and 0.40, leaving every other probability as edited. The cost in forward KL is

    0.35 log(0.35/0.40) + 0.45 log(0.45/0.40) ≈ 0.00627 nats.

This is a lower bound even if all other words may be adjusted. Call the edited distribution p, the tie q, and an alternative preserving the old order r. For strictly positive normalized distributions,

    KL(p ‖ r) = KL(p ‖ q) + KL(q ‖ r)
                + (p_B − p_A) log(r_A / r_B) / 2.

The final two terms are nonnegative, and q attains the bound. This solves a relaxed problem for one pair. One temperature for an entire corpus may fit much worse. [Proof of nonnegativity and tie bound](Reversal.lean) · [Axioms](Reversal.log)

## What can one temperature reproduce?

Let x be the original logits, r their softmax, p the edited distribution and t the softmax of βx. For β positive, the order of all logits is preserved. Taking logs of t/r gives (β−1)x plus a constant for each position. Substitution yields

    KL(p ‖ r) = KL(p ‖ t) + KL(t ‖ r) + (β−1) ∑ᵢ (pᵢ − tᵢ)xᵢ.

The first term on the right is what the multiplier misses. To fit β to p, differentiate the mean KL over positions. The derivative is the mean of the expected original score under t minus that under p. Its derivative is the mean variance of x under t, which is nonnegative. At an interior optimum the last term in the displayed identity averages to zero. It can be nonzero on a single token. [Lean identities and rank invariance](Temperature.lean) · [Axioms](Temperature.log) · [Numerical solver](moment.py). The differentiation argument is by hand.

The fitted multiplier here only describes the distributions. We gave it the edited probabilities at all positions of 16 fixed windows per sample and model, without using the true next tokens as fitting targets. This is a hindsight calculation. It never supplies a prediction for scoring. A high residual KL fraction need not imply a large change, or even a helpful one.

## How we measured prediction

We replayed the 512-update fits of the [projection experiment](../rotation/README.md). Each decoder had two blocks, three heads per block, and 2,046 possible next tokens. The edit restored the original length of each input direction while retaining its learned orientation. A uniform control applied the geometric mean multiplier per head. A shuffle control moved each multiplier to the next pair of features within its head. All three conserve the same mean log change. The rest of the model stayed fixed.

For each of 16 starts and four variants, the first study used 256 training windows to fit the following positive multipliers.

- **Mimic** fits original logits to the edited probabilities. A second fit repeats this with the next 256 training windows.
- **Label calibration** fits each model to the correct next tokens by minimizing log loss on the first 256 training windows. These examples were seen in training.

The second study instead used 256 previously examined book passages for all calibration. We found no shared contiguous 16-token sequence between these passages and any of the 4,096 training or 1,380 evaluation windows. This checks exact overlap at one length. It cannot rule out all related material. We fitted each model separately and also compared both at the original model’s fitted multiplier. No evaluation labels were used for fitting.

We measured all 150 next tokens per window. We resampled 16 paired starts and sample groups independently, keeping methods paired. The units were six journals for 256 Europe PMC windows, 82 groups for 100 Kubernetes windows, and 512 windows each for Reuters and BillSum. Six journals give limited precision. Each study used 100,000 bootstrap replicates with two-sided 95% intervals adjusted by Bonferroni for 128 contrasts. A direction required an interval excluding zero and at least 13 agreeing starts. The two studies reuse the same models and outcomes. The second is a calibration sensitivity check, not independent replication.

[First study scores](means.csv) · [Contrasts](gates.csv) · [Geometry](geometry.csv) · [Book calibration scores](book-means.csv) · [Contrasts](book-gates.csv) · [Geometry](book-geometry.csv) · [Plot script](plot.py). Differences A−B are positive when B predicts better. Geometry records rates over all scored positions for top ties in either prediction, strict winner changes and reversals of the original top two. KL values use the smaller descriptive samples. The two types of rates answer different questions.

Across both runs, 50 single-L4 allocations on Joel Harley and SPS used 1,331 allocated GPU seconds. Independent aggregation recomputed each study’s 128 paired contrasts, 128 score rows and 16 geometry rows. The estimates are conditional on these small decoders and text sources.
